"""One nine-player game session — players, night/day loop, events.

The loop is ordinary Python: no harness, no workflow graph. Each player is a dsh agent
driven by ``inject`` (context, no turn) and ``steer`` (one turn); the engine owns every
rule; the session owns sequencing and emits what happened.

**The game does not wait for the audience.** Events go into the stage's presentation
queue and the session moves on; the stage paces the display (voice, delays) separately.
That is why a slow voice line never blocks a model turn, and why the page can be paused
while the agents keep thinking. Stopping the game cancels this task; the players' sessions
are cancelled and closed in ``finally``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import re
import time
from pathlib import Path
from typing import Protocol

from ghoshell_moss.ghosts.dolores.caps import DoloresAgent

from .engine import Game, Role, role_cn
from .personas import PERSONAS, Persona, intro_prompt, public_roster
from .prompts import (
    View,
    hunter_ask,
    hunter_retry,
    speak_ask,
    state_text,
    target_ask,
    target_retry,
    vote_ask,
    vote_retry,
    witch_ask,
    witch_retry,
)

__all__ = ["AgentPlayer", "GameSession", "GameStopped", "Gate", "ScriptedPlayer", "parse_seat"]

logger = logging.getLogger("werewolf.game")

_EXPLICIT = re.compile(r"(?:VOTE|TARGET|投票|目标)\s*[:：]\s*(\d+)", re.IGNORECASE)
_SAVE = re.compile(r"SAVE\s*[:：]\s*(yes|no|true|false|是|否)", re.IGNORECASE)
_POISON = re.compile(r"POISON\s*[:：]\s*([^\s,，。；;]+)", re.IGNORECASE)
_SHOOT = re.compile(r"SHOOT\s*[:：]\s*([^\s,，。；;]+)", re.IGNORECASE)
_NONE_WORDS = {"none", "无", "不毒", "不开枪", "放弃", "no"}


def parse_seat(text: str, candidates: list[int], names: dict[int, str]) -> int | None:
    """Find a legal seat in an answer: explicit marker first, then a name, then a number."""
    for match in _EXPLICIT.finditer(text):
        seat = int(match.group(1))
        if seat in candidates:
            return seat
    for seat, name in names.items():
        if seat in candidates and name and name in text:
            return seat
    for match in re.finditer(r"\d+", text):
        seat = int(match.group(0))
        if seat in candidates:
            return seat
    return None


def parse_save(text: str) -> bool | None:
    match = _SAVE.search(text)
    if match is None:
        return None
    return match.group(1).lower() in ("yes", "true", "是")


def _token_seat(token: str, by_name: dict[str, int]) -> int | None:
    token = token.strip().strip("「」『』\"'。.,，")
    if not token:
        return None
    if token.isdigit():
        return int(token)
    if token in by_name:
        return by_name[token]
    for name, seat in by_name.items():
        if name and name in token:
            return seat
    return None


def parse_poison(text: str, by_name: dict[str, int]) -> tuple[bool, int | None]:
    """(gave a valid answer, target or None for none)."""
    match = _POISON.search(text)
    if match is None:
        return False, None
    token = match.group(1).strip().lower()
    if token in _NONE_WORDS:
        return True, None
    seat = _token_seat(match.group(1), by_name)
    return (True, seat) if seat is not None else (False, None)


def parse_shoot(text: str, by_name: dict[str, int]) -> tuple[bool, int | None]:
    match = _SHOOT.search(text)
    if match is None:
        return False, None
    token = match.group(1).strip().lower()
    if token in _NONE_WORDS:
        return True, None
    seat = _token_seat(match.group(1), by_name)
    return (True, seat) if seat is not None else (False, None)


class _PlayerAgent(DoloresAgent):
    """A pure-language player: no tools, no writes, one turn at a time."""

    preset = "minimal"
    readonly = True


class GameStopped(Exception):
    """Raised at a presentation checkpoint after a stop request."""


class Gate:
    """Pause / resume / step / stop for the **presentation** queue."""

    def __init__(self) -> None:
        self.paused = False
        self.stopped = False
        self._permits = 0
        self._changed = asyncio.Event()

    async def checkpoint(self, *, consume_step: bool) -> None:
        while True:
            if self.stopped:
                raise GameStopped()
            if not self.paused:
                return
            if consume_step and self._permits > 0:
                self._permits -= 1
                return
            self._changed.clear()
            await self._changed.wait()

    def pause(self) -> None:
        self.paused = True
        self._changed.set()

    def resume(self) -> None:
        self.paused = False
        self._changed.set()

    def step(self) -> None:
        self.paused = True
        self._permits += 1
        self._changed.set()

    def stop(self) -> None:
        self.stopped = True
        self._changed.set()


class Player(Protocol):
    seat: int
    name: str
    turns: int
    fallbacks: int

    async def speak(self, view: View) -> str: ...

    async def vote(self, view: View) -> int: ...

    async def night_target(self, view: View, kind: str) -> int: ...

    async def witch_action(self, view: View, victim: int | None) -> tuple[bool, int | None]: ...

    async def hunter_shot(self, view: View, cause: str) -> int | None: ...

    async def close(self) -> None: ...


class AgentPlayer:
    """One person at the table, played by one dsh agent."""

    def __init__(
        self,
        persona: Persona,
        role: Role,
        *,
        partners: list[int],
        workspace: Path,
        effort: str = "low",
        timeout: float = 300.0,
    ) -> None:
        self.seat = persona.seat
        self.name = persona.name
        self.persona = persona
        self.role = role
        self.partners = partners
        self.turns = 0
        self.fallbacks = 0
        self._introduced = False
        self._agent = _PlayerAgent(
            workspace=workspace,
            readonly=True,
            effort=effort,
            timeout=timeout,
        )

    async def _ensure_intro(self) -> None:
        if self._introduced:
            return
        await self._agent.inject(intro_prompt(self.persona, self.role, self.partners))
        self._introduced = True

    async def _ask(self, view: View, prompt: str) -> str:
        await self._ensure_intro()
        await self._agent.inject(state_text(view))
        self.turns += 1
        return (await self._agent.steer(prompt)).strip()

    def _names(self, view: View) -> dict[int, str]:
        return dict(view.alive + view.dead)

    def _by_name(self, view: View) -> dict[str, int]:
        return {row["name"]: row["seat"] for row in view.roster}

    async def speak(self, view: View) -> str:
        return await self._ask(view, speak_ask(view))

    async def vote(self, view: View) -> int:
        names = self._names(view)
        text = await self._ask(view, vote_ask(view))
        seat = parse_seat(text, view.candidates, names)
        if seat is None:
            seat = parse_seat(await self._ask(view, vote_retry(view)), view.candidates, names)
        if seat is None:
            self.fallbacks += 1
            seat = random.choice(view.candidates)
        return seat

    async def night_target(self, view: View, kind: str) -> int:
        names = self._names(view)
        text = await self._ask(view, target_ask(view, kind))
        seat = parse_seat(text, view.candidates, names)
        if seat is None:
            seat = parse_seat(await self._ask(view, target_retry(view)), view.candidates, names)
        if seat is None:
            self.fallbacks += 1
            seat = random.choice(view.candidates)
        return seat

    async def witch_action(
        self, view: View, victim: int | None
    ) -> tuple[bool, int | None]:
        antidote, poison = self._potions(view)
        by_name = self._by_name(view)
        text = await self._ask(view, witch_ask(view, victim, antidote, poison))
        save = parse_save(text)
        ok, target = parse_poison(text, by_name)
        if save is None or not ok:
            text = await self._ask(view, witch_retry(view, victim))
            save = parse_save(text)
            ok, target = parse_poison(text, by_name)
        if save is None or not ok:
            self.fallbacks += 1
            return False, None
        if target is not None and target not in view.candidates:
            target = None
        return save, target

    async def hunter_shot(self, view: View, cause: str) -> int | None:
        by_name = self._by_name(view)
        text = await self._ask(view, hunter_ask(view, cause))
        ok, target = parse_shoot(text, by_name)
        if not ok:
            text = await self._ask(view, hunter_retry(view))
            ok, target = parse_shoot(text, by_name)
        if not ok:
            self.fallbacks += 1
            return None
        if target is not None and target not in view.candidates:
            return None
        return target

    def _potions(self, view: View) -> tuple[bool, bool]:
        """Read the potion flags the session put in this view's private lines."""
        antidote = any("解药未用" in line for line in view.private)
        poison = any("毒药未用" in line for line in view.private)
        return antidote, poison

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await self._agent.close()


class ScriptedPlayer:
    """A deterministic player for the demo — same table, no model, no dsh."""

    _delay = 0.5

    _LINES = {
        1: [
            "首夜平安，信息少。我先听一轮，谁急着把话钉死，我记谁。",
            "我盘一下公开记录：现在只有刀口和发言顺序，别把猜测说成结论。",
            "信息还是太少。今天先听，票留到最后。",
        ],
        2: [
            "我先说：别急着站队，今天谁把话说满，谁先解释。",
            "我这人说话直：刚才那几句都太顺了，顺得像提前想好的。",
            "行，那就先听，票我不散。",
        ],
        3: [
            "我理解大家想找信息，不过首夜真没什么可盘的，先让每个人把话说完。",
            "大家先别武断，今天先听，别把没开口的人先架上火。",
            "我这一票会留给前后最对不上的那位。",
        ],
        4: [
            "没信息。听。",
            "我只看投票记录。",
            "别绕。票说话。",
        ],
        5: [
            "刚才那几句我听着都有点急……我先记一下语气。",
            "我说不好，但有人一直在附和，没有自己的判断。",
            "我这一票会给最让我不舒服的那位。",
        ],
        6: [
            "规矩先摆明：被点到就正面解释，别拉人垫背。",
            "别绕。今天必须有人出。",
            "我认死理：谁前后不一，我投谁。",
        ],
        7: [
            "先确认时间线：昨夜平安，能确认的只有刀口和用药的推断，别把推断说成结论。",
            "我不急着定罪，先看谁的信息来自亲眼所见。",
            "我这一票给最会替别人下结论的那位。",
        ],
        8: [
            "种花先看根。今天我先听，不急着投。",
            "我听着大家都想照顾局面，可有人只顾自己。",
            "我投最不像在听别人说话的那位。",
        ],
        9: [
            "你们说得都挺顺。我先看看谁最顺。",
            "你这么说，你自己信吗？——我先不点名，听第二轮。",
            "我这一杯，敬最会讲故事的那位。",
        ],
    }

    def __init__(self, persona: Persona, role: Role, *, partners: list[int]) -> None:
        self.seat = persona.seat
        self.name = persona.name
        self.persona = persona
        self.role = role
        self.partners = partners
        self.turns = 0
        self.fallbacks = 0
        self._said = 0

    def _suspect(self, view: View) -> int:
        others = [seat for seat in view.candidates if seat != self.seat]
        if not others:
            others = [seat for seat, _ in view.alive if seat != self.seat]
        return others[0] if others else self.seat

    async def speak(self, view: View) -> str:
        await asyncio.sleep(self._delay)
        self.turns += 1
        lines = self._LINES[self.seat]
        line = lines[self._said % len(lines)]
        self._said += 1
        return line.format(suspect=view.name_of(self._suspect(view)))

    async def vote(self, view: View) -> int:
        await asyncio.sleep(self._delay)
        self.turns += 1
        return self._suspect(view)

    async def night_target(self, view: View, kind: str) -> int:
        await asyncio.sleep(self._delay)
        self.turns += 1
        return view.candidates[0]

    async def witch_action(self, view: View, victim: int | None) -> tuple[bool, int | None]:
        await asyncio.sleep(self._delay)
        self.turns += 1
        if victim is None or victim == self.seat:
            return False, None
        return True, None

    async def hunter_shot(self, view: View, cause: str) -> int | None:
        await asyncio.sleep(self._delay)
        self.turns += 1
        return view.candidates[0] if view.candidates else None

    async def close(self) -> None:
        return None


class GameSession:
    """One game, from the first night to the winner — free-running, audienced later."""

    def __init__(
        self,
        stage,
        seed: int,
        *,
        demo: bool = False,
        effort: str = "low",
        workspace: Path,
    ) -> None:
        self.stage = stage
        self.seed = seed
        self.demo = demo
        self.effort = effort
        self.workspace = workspace
        self.game = Game([PERSONAS[seat].name for seat in range(1, 10)], random.Random(seed))
        self.players: dict[int, Player] = {}
        for seat, persona in PERSONAS.items():
            role = self.game.players[seat].role
            partners = self.game.partner_of(seat) if role is Role.WOLF else []
            if demo:
                self.players[seat] = ScriptedPlayer(persona, role, partners=partners)
            else:
                self.players[seat] = AgentPlayer(
                    persona,
                    role,
                    partners=partners,
                    workspace=workspace,
                    effort=effort,
                )
        self.status = "running"
        self.phase = "idle"
        self.speaker: int | None = None
        self.events: list[dict] = []
        self.started_at = time.time()
        self.ended_at: float | None = None
        self._seq = 0

    # -- state ----------------------------------------------------------- #

    def world(self) -> dict:
        return {
            "day": self.game.day,
            "phase": self.phase,
            "speaker": self.speaker,
            "alive": [p.seat for p in self.game.alive()],
            "dead": [p.seat for p in self.game.players.values() if not p.alive],
            "winner": self.game.winner(),
            "status": self.status,
        }

    def state(self, reveal: bool) -> dict:
        turns = sum(player.turns for player in self.players.values())
        fallbacks = sum(player.fallbacks for player in self.players.values())
        players = []
        for seat, persona in PERSONAS.items():
            player = self.game.players[seat]
            entry = persona.public()
            entry["alive"] = player.alive
            entry["turns"] = self.players[seat].turns
            if reveal:
                entry["role"] = role_cn(player.role)
                entry["checks"] = [
                    {"seat": target, "wolf": is_wolf} for target, is_wolf in player.checks
                ]
                if player.role is Role.WITCH:
                    entry["potions"] = {"antidote": player.antidote, "poison": player.poison}
            players.append(entry)
        ended = self.ended_at or time.time()
        return {
            "status": self.status,
            "seed": self.seed,
            "demo": self.demo,
            "day": self.game.day,
            "phase": self.phase,
            "speaker": self.speaker,
            "paused": False,
            "winner": self.game.winner(),
            "players": players,
            "events": self.events if reveal else [e for e in self.events if not e.get("secret")],
            "stats": {
                "turns": turns,
                "fallbacks": fallbacks,
                "elapsed": round(ended - self.started_at, 1),
            },
        }

    def export(self) -> dict:
        """The whole game as data — roles, events (secrets included), outcome."""
        return {
            "seed": self.seed,
            "demo": self.demo,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "status": self.status,
            "winner": self.game.winner(),
            "players": [
                {
                    "seat": player.seat,
                    "name": player.name,
                    "role": player.role.value,
                    "alive": player.alive,
                    "checks": player.checks,
                }
                for player in self.game.players.values()
            ],
            "events": self.events,
        }

    # -- running --------------------------------------------------------- #

    async def run(self) -> None:
        try:
            await self._emit_awaited({"kind": "game.start", "text": "本局开始。今晚，谁在说谎？"})
            while self.game.winner() is None:
                await self._night()
                if self.game.winner() is not None:
                    break
                self.game.start_day()
                await self._day()
            await self._finish()
        except asyncio.CancelledError:
            self.status = "stopped"
            with contextlib.suppress(Exception):
                self._emit({"kind": "game.stopped", "text": "对局已停止。"}, force=True)
            raise
        except Exception as exc:
            logger.exception("werewolf: game failed")
            self.status = "error"
            self._emit(
                {"kind": "game.error", "text": f"对局出错：{type(exc).__name__}: {exc}"},
                force=True,
            )
        finally:
            self.ended_at = time.time()
            self.speaker = None
            self.phase = "done"
            for player in self.players.values():
                await player.close()

    async def _finish(self) -> None:
        winner = self.game.winner() or "draw"
        line = {
            "villagers": "好人胜利。",
            "wolves": "狼人胜利。",
            "draw": "天数耗尽，平局。",
        }[winner]
        self.status = "done"
        self._emit({"kind": "game.end", "text": f"游戏结束：{line}", "winner": winner})

    async def _night(self) -> None:
        night_no = self.game.day + 1
        self.phase = "night"
        await self._emit_awaited({"kind": "night.start", "text": f"第 {night_no} 夜，天黑请闭眼。"})
        targets: dict[int, int] = {}
        for wolf in self.game.wolves():
            candidates = [p.seat for p in self.game.alive() if p.role is not Role.WOLF]
            if not candidates:
                break
            self.speaker = wolf.seat
            view = self._view(wolf.seat, phase="night", candidates=candidates)
            target = await self.players[wolf.seat].night_target(view, "kill")
            targets[wolf.seat] = target
            await self._emit_awaited(
                {
                    "kind": "night.action",
                    "secret": True,
                    "seat": wolf.seat,
                    "target": target,
                    "text": f"{self._name(wolf.seat)} 选择了目标 {self._name(target)}。",
                }
            )
        victim = self.game.wolf_victim(targets)
        witch = self.game.witch()
        witch_save = False
        witch_poison: int | None = None
        if witch is not None and witch.alive:
            self.speaker = witch.seat
            view = self._witch_view(witch.seat, victim)
            witch_save, witch_poison = await self.players[witch.seat].witch_action(view, victim)
            await self._emit_awaited(
                {
                    "kind": "night.action",
                    "secret": True,
                    "seat": witch.seat,
                    "text": f"女巫 {self._name(witch.seat)}："
                    f"{'用解药' if witch_save else '不用解药'}，"
                    f"{f'毒 {self._name(witch_poison)}' if witch_poison else '不用毒药'}。",
                }
            )
        seer = self.game.seer()
        seer_target: int | None = None
        if seer is not None and seer.alive:
            candidates = [p.seat for p in self.game.alive() if p.seat != seer.seat]
            if candidates:
                self.speaker = seer.seat
                view = self._view(seer.seat, phase="night", candidates=candidates)
                seer_target = await self.players[seer.seat].night_target(view, "check")
                await self._emit_awaited(
                    {
                        "kind": "night.action",
                        "secret": True,
                        "seat": seer.seat,
                        "target": seer_target,
                        "text": f"{self._name(seer.seat)} 查验了 {self._name(seer_target)}。",
                    }
                )
        result = self.game.night(
            targets,
            seer_target,
            witch_save=witch_save,
            witch_poison=witch_poison,
            wolf_victim=victim,
        )
        self.speaker = None
        if result.killed:
            names = "、".join(self._name(seat) for seat in result.killed)
            text = f"天亮了。{names} 倒下了。"
        else:
            text = "天亮了。昨夜是平安夜。"
        await self._emit_awaited({"kind": "night.death", "deaths": list(result.killed), "text": text})

        hunter = self.game.hunter()
        if hunter is not None and not hunter.alive and hunter.seat in result.killed:
            if result.poisoned != hunter.seat:
                await self._hunter_shot(hunter.seat, "wolf")

    async def _day(self) -> None:
        self.phase = "day"
        await self._emit_awaited({"kind": "day.start", "text": f"第 {self.game.day} 天，开始发言。"})
        for player in list(self.game.alive()):
            self.speaker = player.seat
            view = self._view(player.seat)
            speech = await self.players[player.seat].speak(view)
            await self._emit_awaited({"kind": "speech", "seat": player.seat, "text": speech})
        self.phase = "vote"
        living = self.game.alive()
        votes: dict[int, int] = {}
        for player in living:
            candidates = [p.seat for p in living if p.seat != player.seat]
            if not candidates:
                continue
            self.speaker = player.seat
            view = self._view(player.seat, candidates=candidates)
            votes[player.seat] = await self.players[player.seat].vote(view)
            await self._emit_awaited(
                {
                    "kind": "vote",
                    "seat": player.seat,
                    "target": votes[player.seat],
                    "text": f"{self._name(player.seat)} 投给 {self._name(votes[player.seat])}。",
                }
            )
        result = self.game.vote(votes)
        self.speaker = None
        tally: dict[int, int] = {}
        for target in result.votes.values():
            tally[target] = tally.get(target, 0) + 1
        tally_text = "、".join(
            f"{self._name(seat)} {count} 票" for seat, count in sorted(tally.items())
        ) or "无人得票"
        if result.exiled is not None:
            text = f"投票：{tally_text}。{self._name(result.exiled)} 被放逐。"
        elif result.tie:
            text = f"投票：{tally_text}。平票，无人出局。"
        else:
            text = f"投票：{tally_text}。无人出局。"
        await self._emit_awaited({"kind": "vote.result", "text": text})
        self.phase = "day"

        hunter = self.game.hunter()
        if result.exiled is not None and hunter is not None and hunter.seat == result.exiled:
            await self._hunter_shot(hunter.seat, "exile")

    async def _hunter_shot(self, seat: int, cause: str) -> None:
        candidates = list(self.game.alive_seats())
        if not candidates:
            return
        self.speaker = seat
        view = self._death_view(seat, candidates, cause)
        target = await self.players[seat].hunter_shot(view, cause)
        if target is None or target not in candidates:
            await self._emit_awaited(
                {"kind": "hunter.shot", "seat": seat, "text": f"{self._name(seat)} 放弃开枪。"}
            )
            self.speaker = None
            return
        self.game.kill(target)
        await self._emit_awaited(
            {
                "kind": "hunter.shot",
                "seat": seat,
                "target": target,
                "text": f"猎人 {self._name(seat)} 开枪带走了 {self._name(target)}。",
            }
        )
        self.speaker = None

    # -- views ----------------------------------------------------------- #

    def _name(self, seat: int | None) -> str:
        if seat is None:
            return "无人"
        return PERSONAS[seat].name if seat in PERSONAS else f"{seat} 号"

    def _roster(self) -> list[dict]:
        alive = {player.seat: player.alive for player in self.game.players.values()}
        return public_roster(alive)

    def _view(
        self,
        seat: int,
        *,
        phase: str = "day",
        candidates: list[int] | None = None,
    ) -> View:
        player = self.game.players[seat]
        persona = PERSONAS[seat]
        private: list[str] = []
        if player.role is Role.WOLF:
            partners = self.game.partner_of(seat)
            if partners:
                private.append("你的狼同伴是 " + "、".join(self._name(p) for p in partners) + "。")
            else:
                private.append("你的狼同伴都已经不在了。")
        elif player.role is Role.SEER:
            if player.checks:
                for target, is_wolf in player.checks:
                    private.append(
                        f"你验过 {self._name(target)}：{'狼人' if is_wolf else '好人'}。"
                    )
            else:
                private.append("你还没有验过人。")
        elif player.role is Role.WITCH:
            private.append(
                f"你的药：解药{'未用' if player.antidote else '已用'}，"
                f"毒药{'未用' if player.poison else '已用'}。"
            )
        elif player.role is Role.HUNTER:
            private.append("你是猎人：被狼人杀死或被放逐时可以开枪，被毒死时不能。")
        else:
            private.append("你没有特殊能力。")
        day = self.game.day + 1 if phase == "night" else self.game.day
        return View(
            seat=seat,
            name=persona.name,
            role=player.role,
            day=day,
            phase=phase,
            alive=[(p.seat, p.name) for p in self.game.alive()],
            dead=[(p.seat, p.name) for p in self.game.players.values() if not p.alive],
            public_log=list(self.game.log),
            private=private,
            candidates=list(candidates or []),
            roster=self._roster(),
        )

    def _witch_view(self, seat: int, victim: int | None) -> View:
        view = self._view(
            seat,
            phase="night",
            candidates=[p.seat for p in self.game.alive() if p.seat != seat],
        )
        if victim is None:
            note = "今晚没有人被狼人袭击。"
        elif victim == seat:
            note = "今晚狼人袭击了你——女巫不能自救。"
        else:
            note = f"今晚狼人袭击了「{self._name(victim)}」。"
        return View(**{**view.__dict__, "private": [*view.private, note]})

    def _death_view(self, seat: int, candidates: list[int], cause: str) -> View:
        view = self._view(seat, phase="death", candidates=candidates)
        reason = "狼人的刀" if cause == "wolf" else "投票放逐"
        return View(
            **{**view.__dict__, "private": [*view.private, f"你被{reason}出局，可以开枪。"]}
        )

    # -- helpers --------------------------------------------------------- #

    def _emit(self, event: dict, *, force: bool = False) -> int:
        event = {"seq": self._seq, "ts": time.time(), "world": self.world(), **event}
        self._seq += 1
        self.events.append(event)
        if not event.get("secret") and event["kind"] in (
            "night.death",
            "speech",
            "vote",
            "vote.result",
            "hunter.shot",
            "game.start",
            "game.end",
        ):
            self.game.log.append(event["text"])
        self.stage.enqueue(event)
        return int(event["seq"])

    async def _emit_awaited(self, event: dict, *, force: bool = False) -> int:
        """Emit one event, then hold the game until the display has shown it.

        The wait is per turn, not per line: inside a turn the voice queue may lag,
        between turns it must not — otherwise the game overtakes the show and the
        page's pause/step act on a table that has already finished.
        """
        seq = self._emit(event, force=force)
        await self.stage.wait_shown(seq)
        return seq

    def request_stop(self) -> None:
        """The stage cancels the task; this is a hook for a cooperative stop."""
        return None
