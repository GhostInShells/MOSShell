"""Six-seat werewolf table — a message-box script practice.

The table sets up the room, opens one ``DoloresAgent`` session per seat, and relays
the host's requests; it contains no game logic. Everything the seats know arrives as
message-box messages filtered by role tags: public messages carry an empty audience,
role cards carry ``seat:N``, and faction cards carry the role tag. The host is the
ghost (``ghost/moss``, the room owner), and it may read every message.

The protocol between the host and the table:

- the host posts a message whose audience contains ``ask``: the seats whose roles
  intersect the audience are asked;
- the table injects the seat's unseen visible messages, steers its agent, and posts
  the answer as the seat's account with audience = the ask's audience minus ``ask``
  and ``seat:*`` (empty means public);
- a host message whose audience contains ``end`` closes the table.

The script never parses the answers; the host does. A host message meant for one
living seat should be addressed by both seat and role (``seat:6,werewolf,ask``):
a dead seat keeps its roles unless the host strips them through the room admin.

Host side, in the ghost's CTML::

    <ghost.messagebox:send room="ghost/moss:..." roles="werewolf,ask">夜间行动…</ghost.messagebox:send>
    <ghost.messagebox:read room="ghost/moss:..." limit="50"/>

The host does not sit in a wait loop; it answers when the message-box notice wakes it.

Run: `.venv/bin/moss codex run <this file> -- --seed 2026`
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time
from pathlib import Path

from ghoshell_moss.caps.message_box import MessageBoxScript
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.message_bus import MessageBox
from ghoshell_moss.ghosts.dolores.agent.session import DoloresAgent

SEATS = 6
DECK = ["werewolf", "werewolf", "seer", "witch", "villager", "villager"]
ROLE_CN = {"werewolf": "狼人", "seer": "预言家", "witch": "女巫", "villager": "平民"}


class SeatAgent(DoloresAgent):
    """One werewolf seat — a bare session, no tools needed."""

    preset = "minimal"


RULES = """6 人狼人杀规则：
- 身份：2 狼人、1 预言家、1 女巫、2 平民（共 6 个座位 seat-1 到 seat-6）。
- 夜晚：狼人一起刀一名存活玩家；预言家查验一名存活玩家是狼人还是好人；女巫有一瓶解药和一瓶毒药（各一次），可以救当晚被刀的人（被刀当晚不能自救）或毒一名玩家。
- 白天：主持人公布死讯；存活玩家依次发言，然后投票放逐一名玩家（平票则无人出局）。
- 胜负：狼人杀光所有平民或所有神职（屠边）则狼人胜；所有狼人被放逐则好人胜。
- 你只需在主持人向你发出行动请求时，用一句自然语言直接回答你的行动或发言。不要复述规则。
"""


def _display_name(sender: str) -> str:
    if sender == "ghost/moss":
        return "主持人"
    if sender == "agent/werewolf6-lib/table":
        return "牌桌"
    if sender.startswith("agent/werewolf6-lib/seat-"):
        return "seat-" + sender.rsplit("-", 1)[-1]
    return sender


class WerewolfTable(MessageBoxScript):
    identity = "agent/werewolf6-lib/table"

    def __init__(self, seed: int = 2026, root: Path | None = None) -> None:
        self.seed = seed
        self.root = root or (Path.cwd() / ".playground" / "messagebox-werewolf6-lib")

    async def run(self, matrix: Matrix, box: MessageBox) -> None:
        rng = random.Random(self.seed)
        deck = list(DECK)
        rng.shuffle(deck)
        run_root = self.root / f"run-{int(time.time())}"
        run_root.mkdir(parents=True, exist_ok=True)
        log = open(run_root / "table.log", "a", encoding="utf-8")

        def emit(line: str) -> None:
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        host_box = matrix.message_box("ghost/moss")
        room = host_box.room(f"werewolf6-lib-{int(time.time())}")
        room_addr = room.address
        emit(f"room={room_addr}")
        emit(f"roles={ {f'seat-{i+1}': deck[i] for i in range(SEATS)} }")

        seats: list[tuple[int, str, str]] = []
        for i in range(1, SEATS + 1):
            addr = self.agent_identity("werewolf6-lib", f"seat-{i}")
            role = deck[i - 1]
            room.add(addr, roles=("player", f"seat:{i}", role), alias=f"seat-{i}")
            seats.append((i, addr, role))
        room.add(box.address, roles=("table",), alias="table")

        box.send(room_addr, RULES)
        for i, addr, role in seats:
            box.send(room_addr, f"你的座位是 seat-{i}，你的身份是：{ROLE_CN[role]}。", audience=(f"seat:{i}",))
        wolf_seats = [f"seat-{i}" for i, _, r in seats if r == "werewolf"]
        box.send(room_addr, f"狼队成员：{'、'.join(wolf_seats)}。你们彼此认识。", audience=("werewolf",))

        box.send("ghost/moss", f"werewolf6-lib table ready. room={room_addr}")

        stop = asyncio.Event()
        tasks = [
            asyncio.create_task(self._seat(seats[i - 1], room_addr, matrix, stop, run_root, emit))
            for i in range(1, SEATS + 1)
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            stop.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            emit("table closed")
            log.close()

    async def _seat(
        self,
        seat: tuple[int, str, str],
        room_addr: str,
        matrix: Matrix,
        stop: asyncio.Event,
        run_root: Path,
        emit,
    ) -> None:
        idx, addr, role = seat
        box = matrix.message_box(addr)
        workspace = run_root / f"seat-{idx}"
        workspace.mkdir(parents=True, exist_ok=True)
        seen = 0
        buffer: list[str] = []
        emit(f"seat-{idx} ({role}) online")

        async with SeatAgent(workspace=workspace, effort="low", title=f"werewolf6 seat-{idx}") as agent:
            while not stop.is_set():
                msgs = await asyncio.to_thread(box.read, room_addr, 200, seen)
                if not msgs:
                    await asyncio.sleep(0.4)
                    continue
                for m in msgs:
                    seen = m.seq
                    if m.sender == "ghost/moss" and "end" in m.audience:
                        emit(f"seat-{idx} saw end at {m.seq}")
                        stop.set()
                        return
                    if m.sender == addr:
                        continue
                    buffer.append(f"[{m.seq}] {_display_name(m.sender)}: {m.body}")
                    if m.sender == "ghost/moss" and "ask" in m.audience:
                        context = "\n".join(buffer)
                        buffer.clear()
                        emit(f"seat-{idx} ask at {m.seq}: {m.body!r}")
                        await agent.inject(context)
                        try:
                            reply = (await agent.steer(
                                "请直接回复主持人的最后一条请求（只输出你的回复内容）。"
                            )).strip()
                        except Exception as exc:
                            emit(f"seat-{idx} steer failed at {m.seq}: {exc!r}")
                            reply = ""
                        reply = reply or "（无回应）"
                        roles = tuple(
                            r for r in m.audience if r != "ask" and not r.startswith("seat:")
                        )
                        sent = box.send(room_addr, reply, audience=roles)
                        emit(f"seat-{idx} reply seq={sent.seq} audience={roles}: {reply!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    WerewolfTable(seed=args.seed, root=args.root).main("werewolf6-lib", "six-seat werewolf table on message box")


if __name__ == "__main__":
    main()
