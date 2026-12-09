"""The stage — the node's control plane and its presentation queue.

Two clocks, coupled at the turn boundary:

- the **game** runs free *inside* a turn: agents think, the engine resolves, events are
  pushed — a slow spoken line never blocks a model turn;
- the **presentation** drains those events at a human pace — voice streams, the page
  updates, pause/step act here;
- **between turns** the game waits until the show has reached that turn, so the buffer
  stays near one turn and pause/step act on a table that is still playing.

Every change calls ``notify``; a subscriber gets the whole displayed state, never a delta.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
from pathlib import Path

from .engine import Role, role_cn
from .game import GameSession, GameStopped, Gate
from .personas import PERSONAS
from .voices import VoiceDirector

__all__ = ["Stage"]

logger = logging.getLogger("werewolf.stage")

_PACE = {
    "speech": 1.4,
    "night.death": 1.4,
    "vote.result": 1.2,
    "hunter.shot": 1.4,
    "game.start": 1.0,
    "game.end": 1.4,
}
_DEFAULT_PACE = 0.45
_SECRET_PACE = 0.25
_END_KINDS = ("game.end", "game.error", "game.stopped")


class Stage:
    def __init__(self, matrix, node_dir: Path) -> None:
        self.matrix = matrix
        self.node_dir = node_dir
        self.url = ""
        self.reveal = False
        self._session: GameSession | None = None
        self._game_task: asyncio.Task | None = None
        self._present_task: asyncio.Task | None = None
        self._queue: asyncio.Queue | None = None
        self._presented: list[dict] = []
        self._world: dict = {}
        self._shown = asyncio.Condition()
        self._present_done = False
        self._gate = Gate()
        self._subscribers: list = []
        self.voices = VoiceDirector(
            matrix,
            node_dir / "configs" / "voices.json",
            on_error=lambda text: logger.warning("werewolf: %s", text),
            on_change=self._voice_changed,
        )

    # -- lifecycle ------------------------------------------------------- #

    async def start(self) -> None:
        await self.voices.start()

    async def close(self) -> None:
        await self.stop(quiet=True)
        await self.voices.close()

    async def _voice_changed(self) -> None:
        with contextlib.suppress(Exception):
            await self.notify()

    # -- subscription ---------------------------------------------------- #

    def subscribe(self, callback) -> None:
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    async def notify(self) -> None:
        if not self._subscribers:
            return
        state = self.state()
        for callback in list(self._subscribers):
            with contextlib.suppress(Exception):
                await callback(state)

    # -- state ----------------------------------------------------------- #

    def state(self) -> dict:
        session = self._session
        game = None
        if session is not None:
            world = self._world or session.world()
            alive = set(world.get("alive", []))
            players = []
            for seat, persona in PERSONAS.items():
                entry = persona.public()
                entry["alive"] = seat in alive
                entry["turns"] = session.players[seat].turns
                if self.reveal:
                    player = session.game.players[seat]
                    entry["role"] = role_cn(player.role)
                    entry["checks"] = [
                        {"seat": target, "wolf": is_wolf} for target, is_wolf in player.checks
                    ]
                    if player.role is Role.WITCH:
                        entry["potions"] = {
                            "antidote": player.antidote,
                            "poison": player.poison,
                        }
                players.append(entry)
            events = self._presented if self.reveal else [
                event for event in self._presented if not event.get("secret")
            ]
            truth = session.state(False)
            game = {
                "status": world.get("status", "running"),
                "seed": session.seed,
                "demo": session.demo,
                "day": world.get("day", 0),
                "phase": world.get("phase", "idle"),
                "speaker": world.get("speaker"),
                "paused": self._gate.paused,
                "winner": world.get("winner"),
                "players": players,
                "events": events,
                "stats": truth["stats"],
                "behind": max(0, len(session.events) - len(self._presented)),
            }
        return {
            "type": "state",
            "url": self.url,
            "reveal": self.reveal,
            "personas": [persona.public() for persona in PERSONAS.values()],
            "game": game,
            "voice": self.voices.state(),
        }

    def active(self) -> bool:
        tasks = (self._game_task, self._present_task)
        return any(task is not None and not task.done() for task in tasks)

    # -- controls -------------------------------------------------------- #

    async def start_game(self, seed: int = 0, *, demo: bool = False, effort: str = "low") -> str:
        if self.active():
            return "已有一局在进行中；先停止或等它播完。"
        if seed <= 0:
            seed = random.randint(1, 999_999)
        workspace = self.node_dir / "runtime" / "agents"
        workspace.mkdir(parents=True, exist_ok=True)
        session = GameSession(self, seed, demo=demo, effort=effort, workspace=workspace)
        self._session = session
        self.reveal = False
        self._presented = []
        self._world = session.world()
        self._gate = Gate()
        self._queue = asyncio.Queue()
        self._present_task = asyncio.create_task(self._present_loop(), name=f"werewolf-show-{seed}")
        self._game_task = asyncio.create_task(self._run_game(session), name=f"werewolf-game-{seed}")
        await self.notify()
        mode = "演练" if demo else "对局"
        return (
            f"{mode}已开始：seed={seed}，9 人局（3 狼 / 1 预言家 / 1 女巫 / 1 猎人 / 3 村民）。"
        )

    def enqueue(self, event: dict) -> None:
        """Called by the session; never blocks the game."""
        if self._queue is not None:
            self._queue.put_nowait(event)

    async def wait_shown(self, seq: int) -> None:
        """Hold the game at a turn boundary until the display has presented ``seq``.

        The session awaits this after each player action (speech, vote, night target,
        shot), so the game is never more than one turn ahead of the show. A paused
        presentation therefore pauses the table at the next boundary instead of letting
        the game run to its end behind a still page.
        """
        async with self._shown:
            await self._shown.wait_for(
                lambda: self._gate.stopped
                or self._present_done
                or (bool(self._presented) and int(self._presented[-1]["seq"]) >= seq)
            )

    async def _run_game(self, session: GameSession) -> None:
        try:
            await session.run()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("werewolf: session crashed")
        finally:
            self._persist(session)
            with contextlib.suppress(Exception):
                await self.notify()

    async def _present_loop(self) -> None:
        try:
            while True:
                assert self._queue is not None
                event = await self._queue.get()
                if event is None:
                    return
                try:
                    await self._gate.checkpoint(consume_step=True)
                except GameStopped:
                    return
                self._presented.append(event)
                self._world = event.get("world") or self._world
                async with self._shown:
                    self._shown.notify_all()
                await self.notify()
                await self._present_line(event)
                if event.get("kind") in _END_KINDS:
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("werewolf: presenter crashed")
        finally:
            self._present_done = True
            async with self._shown:
                self._shown.notify_all()

    def _voice_line(self, event: dict) -> tuple[str, str, int | None] | None:
        kind = event.get("kind")
        text = str(event.get("text") or "")
        if kind == "speech":
            return "speech", text, event.get("seat")
        if kind == "night.death":
            return "night", text, None
        if kind == "vote.result":
            return "vote", text, None
        if kind == "hunter.shot":
            return "vote", text, None
        if kind in ("game.start", "game.end"):
            return "system", text, None
        return None

    async def _present_line(self, event: dict) -> None:
        line = self._voice_line(event)
        if line is not None:
            kind, text, seat = line
            if await self.voices.speak(kind, text, seat):
                return
        pace = _SECRET_PACE if event.get("secret") else _PACE.get(event.get("kind"), _DEFAULT_PACE)
        if pace > 0:
            await asyncio.sleep(pace)

    async def stop(self, *, quiet: bool = False) -> str:
        tasks = [task for task in (self._present_task, self._game_task) if task is not None]
        if not tasks and self._session is None:
            return "没有正在进行的对局。"
        self._gate.stop()
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._game_task = None
        self._present_task = None
        self._queue = None
        if self._session is not None:
            self._world = {**self._world, "status": "stopped"}
        if not quiet:
            await self.notify()
        return "对局已停止。"

    async def pause(self) -> str:
        if self._session is None or not self.active():
            return "没有正在进行的对局。"
        self._gate.pause()
        await self.notify()
        return "已暂停；按「继续」或「单步」推进。"

    async def resume(self) -> str:
        if self._session is None or not self.active():
            return "没有正在进行的对局。"
        self._gate.resume()
        await self.notify()
        return "继续。"

    async def step(self) -> str:
        if self._session is None or not self.active():
            return "没有正在进行的对局。"
        self._gate.step()
        await self.notify()
        return "单步：展示一条事件。"

    def set_reveal(self, on: bool | None = None) -> str:
        self.reveal = bool(on) if on is not None else not self.reveal
        return "上帝视角已开。" if self.reveal else "上帝视角已关。"

    def set_voice_enabled(self, enabled: bool | None = None) -> str:
        self.voices.set_enabled(self.voices.enabled if enabled is None else enabled)
        return "语音已开。" if self.voices.enabled else "语音已关。"

    def update_voice_config(self, patch: dict) -> str:
        self.voices.update(patch)
        return "音色配置已保存。"

    def audition(self, seat: int | None = None) -> str:
        if not self.voices.state()["available"]:
            return f"语音服务不可用：{self.voices.state()['reason'] or '未知原因'}"
        asyncio.create_task(self.voices.audition(seat), name="werewolf-audition")
        name = "旁白" if seat is None else f"{seat} 号"
        return f"试听：{name}。"

    # -- text views ------------------------------------------------------ #

    def _persist(self, session: GameSession) -> None:
        """Write the finished game under runtime/games — the observer's copy."""
        try:
            games = self.node_dir / "runtime" / "games"
            games.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(session.started_at))
            path = games / f"{stamp}-seed{session.seed}.json"
            path.write_text(
                json.dumps(session.export(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[game] saved {path}", flush=True)
        except Exception:
            logger.exception("werewolf: failed to persist the game")

    def status_text(self) -> str:
        session = self._session
        if session is None:
            return "未开局。"
        truth = session.state(False)
        world = self._world or session.world()
        if self._gate.paused:
            state = "已暂停"
        else:
            state = {"running": "进行中", "done": "已结束", "stopped": "已停止", "error": "出错"}.get(
                truth["status"], truth["status"]
            )
        display = world.get("status", "?")
        winner = world.get("winner") or "—"
        return (
            f"game {truth['status']} · display {display} · "
            f"{len(self._presented)}/{len(session.events)} events · "
            f"day {world.get('day', 0)} · winner {winner} · {state} · "
            f"turns {truth['stats']['turns']} · fallbacks {truth['stats']['fallbacks']} · "
            f"buffer {max(0, len(session.events) - len(self._presented))}"
        )

    def events_text(self, since: int = 0, limit: int = 50) -> str:
        session = self._session
        if session is None:
            return "未开局。"
        events = [event for event in session.events if int(event["seq"]) >= since][-limit:]
        if not events:
            return "没有新事件。"
        lines = []
        for event in events:
            mark = " [secret]" if event.get("secret") else ""
            lines.append(f"#{event['seq']} {event['kind']}{mark}: {event.get('text', '')}")
        return "\n".join(lines)

    def notice_text(self) -> str:
        session = self._session
        if session is None:
            return "idle — no game yet"
        world = self._world or session.world()
        winner = world.get("winner") or "—"
        return (
            f"game {session.status} · display {world.get('status', '?')} · "
            f"day {world.get('day', 0)} · winner {winner} · voice "
            f"{'on' if self.voices.enabled else 'off'}"
        )

    # -- page commands --------------------------------------------------- #

    async def handle_command(self, frame: dict) -> str:
        kind = str(frame.get("type") or "")
        if kind == "start":
            return await self.start_game(int(frame.get("seed") or 0), demo=bool(frame.get("demo")))
        if kind == "pause":
            return await self.pause()
        if kind == "resume":
            return await self.resume()
        if kind == "step":
            return await self.step()
        if kind == "stop":
            return await self.stop()
        if kind == "reveal":
            text = self.set_reveal(bool(frame.get("on")))
            await self.notify()
            return text
        if kind == "voice":
            text = self.set_voice_enabled(bool(frame.get("enabled")))
            await self.notify()
            return text
        if kind == "voice_config":
            text = self.update_voice_config(dict(frame.get("config") or {}))
            await self.notify()
            return text
        if kind == "audition":
            text = self.audition(int(frame["seat"]) if frame.get("seat") else None)
            await self.notify()
            return text
        return f"未知指令：{kind}"
