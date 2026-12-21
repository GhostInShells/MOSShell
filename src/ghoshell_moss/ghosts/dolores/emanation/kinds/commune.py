"""Commune — the large tier: a directory-governing emanation driven by one goal at a time.

A commune is the long-lived subject of a **directory**: created on an existing directory (never
auto-created), it holds that directory under a long-lived workspace claim, attaches its dsh
workspace, and keeps its own memento line in the ``commune`` owner (branch = commune name). Its
job is to maintain the directory's environment grounded in facts — the directory's own files
(``GROUND.md`` and what they cite) and its line are the truth.

It exists to offload the ego's attention for **large planned and parallel work**; linear work
stays with the ego. A commune does not run by itself: every run is one goal, assigned through
the ego's ``goal(name, text__)`` verb (or by a parent commune through its own commune
channel). The goal rides the body's ``commune`` channel as a named notice, and the run ends
only when the commune sets the goal to a terminal status through that channel's
``goal(status=..., text__=...)`` op
(``done`` / ``failed``). Turn end is not a run end.

Waiting on children is the second pillar: the main-channel ``wait(targets, mode, timeout)``
returns a receipt immediately, flips the goal notice to ``pending``, and lets the idle park
perform a group-wait poll — waking the loop **once** when the targets settle (or the timeout
fires) with one compressed message. Room messages never knock the commune; it reads its room
when it wakes. This is the answer to messagebox shock.

A commune's children are **works** and **sub-communes**, both instances of this same kind:

- ``work(path, text__=task, name="")`` — a leaf work on a subdirectory. Its emanation name is
  ``commune/<commune>-work-<name>``; it forks the commune's session, reads the whole project and
  writes only its path, and its commits land on the commune branch with op ``work(<name>)``.
  A work cannot create a work or a commune.
- ``commune(name, path, description, text__=goal, works=k)`` — a sub-commune on a
  subdirectory; its branch forks from the parent's branch, and its session forks from the
  parent commune's session. Names are unique within the owner.

Claims are hierarchical (same-level protection): a commune holds its whole directory, and its
works/sub-communes hold disjoint subdirectories inside it; conflicts are refused only among
siblings. The ``works`` budget is shared down the tree (a work consumes one slot, retiring frees
it, and a sub-commune is allocated its own quota out of the parent's remaining) — the hard stop
against unbounded spawning.

Visibility: the ego sees only top-level communes it created (goal state + child-commune count)
and no commune room view; a goal becoming terminal returns one compressed ``commune_goal``
output (status / summary / coord), and details stay readable through memento / messagebox.
Child outputs route upward along the creating relation (a sub-commune's goal result to its
parent, a work's report to its commune), never to the ego.

## State and lifecycle

- **goal status** — ``running`` while a loop drives the goal; ``pending`` is written by
  ``wait``; ``done`` / ``failed`` are written by the ``goal`` op (or the loop's failure guard:
  session setup failure, exceed continue cap, external stop). The record (``Commune.md``) is
  saved on every transition; a loop stops when the goal is terminal, and only then.
- **wait** — ``register_wait`` records the condition and flips the goal to pending; when the
  turn ends the loop parks in its own group-wait poll (no messagebox wake), and wakes once on
  satisfaction/timeout. A sub-commune target is settled only when its goal is terminal *and*
  its loop has exited; a work target is settled while its loop is parked (idle) or ended.
- **works** — spawned by ``work``: a claim (same-level, under the commune's claim), one
  budget slot, one room view, one forked session loop. ``_forget`` (loop end, matched by loop
  id) or ``_stop_work`` (retire/stop, waived for an abandoned task) releases the slot, the
  claim and the view; the ``goal`` done/failed op refuses while a work loop is still live.
- **tree** — sub-communes hold a claim under the parent's, reserve one node slot plus their
  quota, and are retired recursively (children, works, claim, branch archive, quota returned).
- **restart** — nothing live survives: work slots are recomputed from ``works_total`` minus
  active children's ``works_total + 1``, non-terminal goals become ``failed`` (not resumed),
  stale work views are pruned from rooms, and active directories are re-claimed parent-first.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    DshConnection,
    DshRunResult,
    DshSessionAnchor,
    DshSessionRef,
    event_from_dict,
    render_transcript,
)
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.blueprint import (
    EmanationInfo,
    EmanationLoop,
    EmanationLoopState,
    EmanationMeta,
    EmanationModule,
    EmanationOutput,
    EmanationSession,
    catalog_brief,
    settle_session,
    _Inbox,
)
from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule
from ghoshell_moss.ghosts.dolores.emanation.scope import (
    home_write_guard,
    normalize_scope,
    scope_metadata,
    slug,
)
from ghoshell_moss.ghosts.dolores.emanation.task import PROMPT_CACHE_TTL_SECONDS
from ghoshell_moss.ghosts.dolores.emanation.workspace import (
    WorkspaceArbiter,
    WorkspaceClaim,
    WorkspaceOccupiedError,
)
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager, MementoControl
from ghoshell_moss.ghosts.dolores.mementos.anchor import CommitAnchor
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_moss.memento.aio import AioBranch

__all__ = [
    "COMMUNE_FILE",
    "COMMUNE_OWNER",
    "CommuneConfig",
    "CommuneEmanation",
    "CommuneLoop",
    "CommuneModule",
    "CommuneRecord",
    "CommuneWorkLoop",
    "commune",
]

COMMUNE_OWNER = "commune"
"""Memento owner of every commune line. The commune's name is the branch name."""

COMMUNE_FILE = "Commune.md"
"""The commune's durable record — YAML frontmatter (name/description/path/room/owner/...)"""

_READ_ROUTE = "/moss-api/ghost/dolores/read"
_NAME_LIMIT = 48
_WORK_NAME_LIMIT = 24
_TITLE_LIMIT = 120
_TERMINAL_STATUSES = ("done", "failed")

_SYSTEM_COMMUNE = "system/commune"
_SYSTEM_WORK = "system/work"


def _one_line(text: str, limit: int = 120) -> str:
    return " ".join((text or "").split())[:limit]


def _commune_name(name: str) -> str:
    """The commune's address half — a slug safe as a branch name and an emanation name."""
    text = (name or "").strip()
    if not text:
        raise ValueError("commune name must not be empty")
    if "/" in text:
        raise ValueError("commune name must not contain '/'")
    if "-work-" in text.lower():
        raise ValueError("commune name must not contain `-work-` (reserved for work instances)")
    if not any(character.isalnum() for character in text):
        raise ValueError(f"commune name {name!r} does not yield a usable name")
    cleaned = slug(text, _NAME_LIMIT).lower()
    if not cleaned or cleaned.startswith(".") or cleaned in {".", ".."}:
        raise ValueError(f"commune name {name!r} does not yield a usable name")
    return cleaned


def _output_text(output: EmanationOutput) -> str:
    parts: list[str] = []
    for message in output.messages:
        try:
            text = message.to_content_string()
        except Exception:
            text = str(message)
        text = (text or "").strip()
        if text:
            parts.append(text)
    return _one_line(" ".join(parts), 400)


# ── the durable record ───────────────────────────────────────────────────────


@dataclass
class CommuneRecord:
    """``Commune.md`` — the single durable truth about one commune (and its tree links).

    Fields: ``path`` is the absolute directory it governs; ``room`` its message-box room
    address (incarnation-suffixed, so a retired name's new incarnation never reads the old
    ledger); ``owner`` is the creator (``ego`` or the parent commune's name) and ``parent``
    the parent commune name (empty for a top-level commune); ``children`` is a CSV of active
    sub-commune names; ``works_total`` is the commune's whole budget and ``works_remaining``
    its free slots (a work consumes one; a sub-commune reserves one node slot plus its own
    quota); ``goal*`` is the last/current goal's text, status, summary and commit coord.
    """

    name: str
    description: str = ""
    path: str = ""
    room: str = ""
    owner: str = "ego"
    parent: str = ""
    children: str = ""
    works_remaining: int = 0
    works_total: int = 0
    goal: str = ""
    goal_status: str = ""
    goal_summary: str = ""
    goal_coord: str = ""
    created: str = ""

    def children_list(self) -> list[str]:
        return [child.strip() for child in (self.children or "").split(",") if child.strip()]

    def to_frontmatter(self) -> dict[str, str]:
        return {
            "name": self.name,
            "description": self.description,
            "path": self.path,
            "room": self.room,
            "owner": self.owner,
            "parent": self.parent,
            "children": self.children,
            "works_remaining": str(self.works_remaining),
            "works_total": str(self.works_total),
            "goal": self.goal,
            "goal_status": self.goal_status,
            "goal_summary": self.goal_summary,
            "goal_coord": self.goal_coord,
            "created": self.created,
        }

    @classmethod
    def from_file(cls, path: str | Path, *, default_name: str = "") -> "CommuneRecord | None":
        file = Path(path)
        if not file.is_file():
            return None
        try:
            import frontmatter

            post = frontmatter.load(str(file))
        except Exception:
            return None
        meta = {str(key): ("" if value is None else str(value)) for key, value in post.metadata.items()}
        try:
            remaining = int(str(meta.get("works_remaining") or "0"))
        except ValueError:
            remaining = 0
        try:
            total = int(str(meta.get("works_total") or "0"))
        except ValueError:
            total = 0
        return cls(
            name=meta.get("name") or default_name,
            description=meta.get("description", ""),
            path=meta.get("path", ""),
            room=meta.get("room", ""),
            owner=meta.get("owner", "ego") or "ego",
            parent=meta.get("parent", ""),
            children=meta.get("children", ""),
            works_remaining=remaining,
            works_total=total,
            goal=meta.get("goal", ""),
            goal_status=meta.get("goal_status", ""),
            goal_summary=meta.get("goal_summary", ""),
            goal_coord=meta.get("goal_coord", ""),
            created=meta.get("created", ""),
        )

    def save(self, path: str | Path) -> None:
        """Write atomically: the record is the single durable truth, never a torn file."""
        import os
        import tempfile

        import frontmatter

        post = frontmatter.Post("", **self.to_frontmatter())
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".Commune-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(frontmatter.dumps(post))
            os.replace(tmp_name, target)
        except BaseException:
            with contextlib.suppress(Exception):
                os.unlink(tmp_name)
            raise


# ── config ───────────────────────────────────────────────────────────────────


class CommuneConfig(ConfigType):
    """The commune kind's defaults."""

    default_works: int = Field(
        default=4,
        description="Default number of work slots a commune is created with when `works` is omitted.",
    )
    idle_timeout: float = Field(
        default=270.0,
        description=(
            "A work's park TTL (seconds) — the wait ceiling before its run ends; 270s is the "
            "provider's prefix-cache window (4.5 minutes)."
        ),
    )
    wait_poll_interval: float = Field(
        default=0.5,
        description="How often the idle group-wait poll checks its targets while parked.",
    )
    turn_timeout: float | None = Field(
        default=None,
        description="Safety bound for one dsh turn; None = the transport's own default.",
    )
    compact_after_turns: int | None = Field(
        default=40,
        description="Turn-budget fallback for a body's automatic compaction; None disables it.",
    )
    compact_notice: str = Field(
        default="",
        description="The text that replaces a compacted surface; empty uses the session's own.",
    )
    max_continue_turns: int = Field(
        default=25,
        description=(
            "How many consecutive turns may end without a terminal goal or a wait before the "
            "loop stops the goal as failed. <= 0 disables the cap."
        ),
    )

    @classmethod
    def conf_name(cls) -> str:
        return "commune"


# ── wait / work bookkeeping ──────────────────────────────────────────────────


@dataclass
class _WaitCondition:
    """One registered wait — canonical target emanation names plus the quantifier."""

    targets: list[str]
    mode: str = "all"
    timeout: float | None = None


@dataclass
class WorkEntry:
    """One work of one commune — its live state and the last report it produced."""

    commune: str
    short: str
    emanation: str
    path: str
    task: str
    state: str = "queued"
    report: str = ""
    coord: str = ""
    loop_id: str = ""
    live: bool = True
    recovered: bool = False
    slot_released: bool = False
    finish_posted: bool = False
    retired: bool = False


# ── the commune loop ─────────────────────────────────────────────────────────


class CommuneLoop(EmanationLoop):
    """One goal run of one commune: a goal, a session, a wait, and a terminal op."""

    def __init__(
            self,
            *,
            info: EmanationInfo,
            description: str,
            path: Path,
            goal: str,
            project_home: Path,
            ghost_home: Path | None = None,
            config: CommuneConfig | None = None,
            fork_anchor: DshSessionAnchor | None = None,
            depend_next_ego_step: bool = True,
            ttl: float | None = None,
            warm_interval: float = PROMPT_CACHE_TTL_SECONDS,
    ) -> None:
        self._info = info
        self._description = description
        self._path = Path(path)
        self._goal_text = (goal or "").strip()
        self._project_home = Path(project_home)
        self._ghost_home = Path(ghost_home) if ghost_home is not None else None
        self._config = config or CommuneConfig()
        self._logger = logging.getLogger("moss.emanation.commune")
        super().__init__(
            ttl=self._config.idle_timeout if ttl is None else ttl,
            warm_interval=warm_interval,
        )
        self._fork_anchor = fork_anchor
        self._depend_next = depend_next_ego_step
        self._run_id = f"{info.unique_name}#{uuid.uuid4().hex[:8]}"
        self._session: EmanationSession | None = None
        self._closed = False
        self._parked = False
        self._goal_status = "running"
        self._goal_summary = ""
        self._wait: _WaitCondition | None = None
        self._replan_note: str | None = None
        self._turn_number: int | None = None
        self._committed_turn = 0
        self._record: CommuneRecord | None = None
        self._last_coord = ""

    # ── identity ─────────────────────────────────────────────────────────────

    @property
    def id(self) -> str:
        return self._run_id

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def path(self) -> Path:
        return self._path

    @property
    def goal_status(self) -> str:
        return self._goal_status

    @property
    def goal_text(self) -> str:
        return self._goal_text

    @property
    def depend_next_ego_step(self) -> bool:
        return self._depend_next

    @property
    def parked(self) -> bool:
        return self._parked

    @property
    def session(self) -> EmanationSession:
        if self._session is None:
            raise AttributeError(f"{self.unique_name} has no open session")
        return self._session

    def state_notice(self) -> str:
        if self._closed:
            return ""
        if self._parked:
            return "waiting"
        return "running"

    def validate_against(self, module: EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")
        if not isinstance(module, CommuneModule):
            raise TypeError("a commune loop runs only in a commune module")

    # ── the run ──────────────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, CommuneModule):
            raise TypeError("a commune loop runs only in a commune module")
        from ghoshell_moss.ghosts.dolores.emanation.session import EmanationForeignTurnError

        record = module.require_record(self._info.name)
        if record is None:
            raise RuntimeError(f"commune `{self._info.name}` has no record — create it first")
        self._record = record
        record.goal = self._goal_text
        record.goal_status = "running"
        record.goal_summary = ""
        record.goal_coord = ""
        module.save_record(record)
        module._send_system(
            record, f"goal started: {_one_line(self._goal_text, 160)}", _SYSTEM_COMMUNE,
        )

        session: EmanationSession | None = None
        try:
            control = module.control_for(self._info.name)
            # A goal session opens from facts by default (fresh conversation, memory kept);
            # only an explicit anchor forks a conversation — never the ego's current edge.
            fork_anchor = self._fork_anchor
            channels = self._channels(module, control)
            memento_face: list[Message] = []

            async def _refresh_memento_face() -> None:
                face = await control.aview()
                memento_face[:] = [face] if face is not None else []

            await _refresh_memento_face()
            session = await module.new_emanation_session(
                name=self._info.name,
                description=f"commune/{self._info.name} — {record.description}",
                position_paragraphs=self._position_paragraphs(record),
                anchor=fork_anchor,
                workspace=self._path,
                writable=self._path,
                main_commands=self.main_commands(module, control),
                channels=channels,
                epoch_context={
                    "commune_motive": lambda: self._motive_messages(module, record),
                    "memento": lambda: list(memento_face),
                },
                epoch_refreshers=[_refresh_memento_face],
                turn_timeout=self._config.turn_timeout,
                compact_after_turns=self._config.compact_after_turns,
                compact_notice=self._config.compact_notice,
            )
            self._session = session
            self._bind_tasks(getattr(module, "connection", None), logger=self._logger)
            try:
                async with session:
                    try:
                        await session.inject([self._goal_message(record)])
                        prompt = self._wake_prompt("start")
                        continues = 0
                        while True:
                            try:
                                result = await session.steer([prompt])
                            except EmanationForeignTurnError:
                                self._logger.info(
                                    "commune %s: a foreign turn ended; retrying", self._info.name,
                                )
                                await asyncio.sleep(0.2)
                                continues = await self._count_continue(
                                    module, record, continues,
                                )
                                if continues is None:
                                    break
                                prompt = self._wake_prompt("continue")
                                continue
                            self._turn_number = result.turn
                            if self._replan_note is not None:
                                note = self._replan_note
                                self._replan_note = None
                                try:
                                    await session.fold(cut_turn=result.turn, notice=note)
                                except Exception:
                                    self._logger.warning(
                                        "commune %s: fold failed", self._info.name, exc_info=True,
                                    )
                            if self._goal_terminal():
                                break
                            if self._wait is not None:
                                continues = 0
                                wake = await self._park_wait(module, session)
                                self._wait = None
                                if self._goal_terminal():
                                    break
                                self._goal_status = "running"
                                record.goal_status = "running"
                                module.save_record(record)
                                await session.inject([wake])
                                wake_kind = wake.meta.attributes.get("kind", "wait_satisfied")
                                prompt = self._wake_prompt("wait", wake_kind)
                                continue
                            continues = await self._count_continue(module, record, continues)
                            if continues is None:
                                break
                            prompt = self._wake_prompt("continue")
                        coord = await self._final_commit(module, control)
                        record.goal_coord = coord
                        module.save_record(record)
                        module._send_system(
                            record,
                            f"goal {self._goal_status}: "
                            f"{_one_line(self._goal_summary or self._goal_text, 160)}",
                            _SYSTEM_COMMUNE,
                        )
                        output(self.new_output(
                            EmanationLoopState.progress,
                            Message.new(
                                tag="commune_goal",
                                attributes={
                                    "commune": self._info.name,
                                    "status": self._goal_status,
                                    "coord": coord,
                                    "path": str(self._path),
                                },
                            ).with_content(
                                f"goal {self._goal_status}: "
                                f"{_one_line(self._goal_summary or self._goal_text, 300)}"
                            ),
                        ))
                    finally:
                        with contextlib.suppress(Exception):
                            await self._final_commit(module, control)
                        await settle_session(session, label=f"commune {self._info.name}")
            finally:
                self._session = None
        finally:
            self._closed = True
            if not self._goal_terminal():
                record.goal_status = "failed"
                record.goal_summary = (
                    record.goal_summary
                    or "run ended before the goal reached a terminal status"
                )
                with contextlib.suppress(Exception):
                    module.save_record(record)

    async def _count_continue(
            self, module: "CommuneModule", record: CommuneRecord, continues: int,
    ) -> int | None:
        """Count one continued turn; return None when the cap is hit (goal marked failed)."""
        continues += 1
        limit = self._config.max_continue_turns
        if limit <= 0 or continues <= limit:
            return continues
        self._goal_status = "failed"
        self._goal_summary = (
            f"no terminal status after {continues - 1} continued turns — stopping the run"
        )
        record.goal_status = "failed"
        record.goal_summary = self._goal_summary
        module.save_record(record)
        self._logger.warning(
            "commune %s: %s", self._info.name, self._goal_summary,
        )
        return None

    def _goal_terminal(self) -> bool:
        return self._goal_status in _TERMINAL_STATUSES

    # ── waiting ──────────────────────────────────────────────────────────────

    async def _park_wait(self, module: "CommuneModule", session: EmanationSession) -> Message:
        """Idle group-wait: poll the registered targets until settled or timed out.

        No messagebox wake is involved — the wait condition is the only wake source, and the
        loop wakes the session exactly once with the compressed state of every target.
        """
        cond = self._wait
        assert cond is not None
        start = time.monotonic()
        deadline = start + cond.timeout if cond.timeout else None
        next_warm = start + self._warm_interval if self._warm_interval > 0 else float("inf")
        self._parked = True
        try:
            while True:
                lines, satisfied = module.wait_status(self._info.name, cond.targets, cond.mode)
                if satisfied:
                    return Message.new(
                        tag="commune_wake",
                        attributes={"kind": "wait_satisfied", "commune": self._info.name},
                    ).with_content(
                        "The wait is satisfied — settled means the target finished its current "
                        "turn (idle/waiting) or ended. Target states:\n" + "\n".join(lines)
                    )
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    return Message.new(
                        tag="commune_wake",
                        attributes={"kind": "wait_timeout", "commune": self._info.name},
                    ).with_content(
                        f"The wait timed out after {cond.timeout:g}s; still waiting on:\n"
                        + "\n".join(lines)
                    )
                if self._warm_interval > 0 and now >= next_warm:
                    await self._warm(session)
                    next_warm = time.monotonic() + self._warm_interval
                    continue
                delay = self._config.wait_poll_interval
                if deadline is not None:
                    delay = min(delay, max(0.0, deadline - now))
                if next_warm != float("inf"):
                    delay = min(delay, max(0.0, next_warm - now))
                await asyncio.sleep(max(0.01, delay))
        finally:
            self._parked = False

    def _wake_prompt(self, reason: str, wait_kind: str = "wait_satisfied") -> Message:
        if reason == "start":
            text = (
                "The goal is in the inputs above. Work toward it: set `goal` to `done` or "
                "`failed` when it is reached (the run ends there), or call `wait` while waiting "
                "on your works / sub-communes — the loop parks and wakes you once when they "
                "settle."
            )
        elif reason == "wait":
            if wait_kind == "wait_timeout":
                text = (
                    "Your wait timed out — the target states are in the inputs above and may "
                    "not be settled yet. Continue toward the goal: wait again, or set the goal "
                    "done/failed."
                )
            else:
                text = (
                    "Your wait is satisfied — the target states are in the inputs above. "
                    "Continue toward the goal: merge their findings, retire the works you are "
                    "done with (a goal cannot finish while works remain live), or set the goal "
                    "done/failed."
                )
        else:
            text = (
                "Your previous turn ended while the goal is still running. Continue toward the "
                "goal; use `wait` if you are waiting on works or sub-communes, or set the goal "
                "done/failed when it is done or failed."
            )
        return Message.new(
            tag="commune_wake", attributes={"reason": reason, "wait": wait_kind},
        ).with_content(text)

    def _goal_message(self, record: CommuneRecord) -> Message:
        return Message.new(
            tag="commune_goal",
            attributes={
                "commune": self._info.name,
                "path": str(self._path),
                "works_remaining": str(record.works_remaining),
            },
        ).with_content(self._goal_text)

    # ── the main-channel verbs ───────────────────────────────────────────────

    async def _capture_anchor(self) -> DshSessionAnchor | None:
        if self._session is None:
            return None
        try:
            return await self._session.to_anchor()
        except Exception:
            return None

    async def set_goal_status(
            self, module: "CommuneModule", status: str, summary: str,
    ) -> str:
        value = (status or "").strip().lower()
        if value == "pending":
            return "[commune] `pending` is set by `wait(targets, ...)` — call wait to suspend the run"
        if value not in _TERMINAL_STATUSES:
            return "[commune] goal status must be `done` or `failed` (`pending` comes from `wait`)"
        live = module.live_children(self._info.name)
        if live:
            return (
                "[commune] cannot finish the goal while live children remain: "
                f"{', '.join(live)} — wait for them or retire them first"
            )
        self._goal_status = value
        self._goal_summary = (summary or "").strip()
        self._wait = None
        record = module.require_record(self._info.name)
        if record is not None:
            record.goal_status = value
            record.goal_summary = self._goal_summary
            module.save_record(record)
        tail = f": {_one_line(self._goal_summary, 200)}" if self._goal_summary else ""
        return f"[commune] goal {value}{tail} — the run ends after this turn"

    async def register_wait(
            self, module: "CommuneModule", targets: str, mode: str, timeout: float | None,
    ) -> str:
        mode_value = (mode or "all").strip().lower()
        if mode_value not in ("all", "any"):
            return "[commune] wait mode must be `all` or `any`"
        timeout_value: float | None = None
        if timeout is not None:
            timeout_value = float(timeout)
            if timeout_value <= 0:
                return "[commune] timeout must be positive"
        if self._wait is not None:
            return (
                "[commune] a wait is already registered — it clears when satisfied, when it "
                "times out, or when the goal ends"
            )
        canonical, error = module.resolve_targets(self._info.name, targets)
        if error:
            return f"[commune] {error}"
        cond = _WaitCondition(targets=canonical, mode=mode_value, timeout=timeout_value)
        lines, satisfied = module.wait_status(self._info.name, cond.targets, cond.mode)
        if satisfied:
            return "[commune] wait already satisfied: " + "; ".join(lines)
        self._wait = cond
        self._goal_status = "pending"
        record = module.require_record(self._info.name)
        if record is not None:
            record.goal_status = "pending"
            module.save_record(record)
        return (
            f"[commune] pending: waiting for {len(canonical)} target(s) ({mode_value}) — "
            + ", ".join(canonical)
        )

    def _goal_notices(self, module: "CommuneModule") -> dict[str, str]:
        lines = [f"status: {self._goal_status}"]
        if self._goal_text:
            lines.append(f"goal: {_one_line(self._goal_text, 300)}")
        if self._wait is not None:
            waiting = f"waiting: {len(self._wait.targets)} target(s), mode {self._wait.mode}"
            if self._wait.timeout is not None:
                waiting += f", timeout {self._wait.timeout:g}s"
            lines.append(waiting)
        record = self._record or module.require_record(self._info.name)
        if record is not None:
            lines.append(f"works: {record.works_remaining} slot(s) left")
        if self._goal_summary:
            lines.append(f"summary: {_one_line(self._goal_summary, 200)}")
        return {"goal": "\n".join(lines)}

    def control_channel(
            self,
            module: "CommuneModule",
            control: MementoControl,
    ) -> Any:
        """The commune's own stateful channel — the goal notice and the commune verbs.

        Imported as a normal child of the body's main channel: the shell's main channel keeps
        its system primitives and the `model` notice, while this channel owns the commune's
        goal notice and verbs — a stateful channel object carries both without competing for
        the main channel's single named-notice producer.
        """
        channel = new_channel(
            name="commune",
            description="the commune's own control surface — goal, wait, works, sub-communes, commits",
        )
        channel.build.instruction(
            "This channel is the commune's own control surface. The `goal` notice carries the "
            "current goal's status, text and the remaining works slots. Verbs: `goal` sets the "
            "terminal status; `wait` parks the run until works/sub-communes settle; `work` "
            "starts a leaf work; `commune` / `sub_goal` create and task sub-communes; `retire` "
            "reclaims works/sub-communes; `commit` records a span on the line (`op=\"replan\"` "
            "folds the context behind the note). The commune reads its messagebox room when it "
            "wakes — room messages never knock it."
        )

        @channel.build.command()
        async def goal(status: str, text__: str = "") -> str:
            """Set this commune's goal status — `done` or `failed` (terminal).

            The run ends after the turn in which the status becomes terminal. `pending` is
            not set here — call `wait(targets, ...)` to suspend the run on dependencies.
            The op is refused while any of this commune's works or sub-communes are still
            live: wait for them or `retire(...)` them first.

            :param status: `done` or `failed`.
            :param text__: the summary carried back to the creator (and into the final commit).
            """
            return await self.set_goal_status(module, status, text__)

        @channel.build.command()
        async def wait(targets: str, mode: str = "all", timeout: float | None = None) -> str:
            """Suspend the run until your works / sub-communes settle — then wake once.

            Returns a receipt immediately (non-blocking): it registers the condition and
            flips the goal notice to `pending`. When your turn ends, the loop parks and
            group-waits by polling the targets; when the condition is met (or the timeout
            fires) it wakes you once with one message listing each target's state (and its
            last report / coord). Room messages never knock this commune — read the room
            when you wake. An already-satisfied condition returns at once with no park.

            :param targets: comma-separated targets — a work's short name, a work's emanation
                name, or a sub-commune's name (`work:<x>` / `commune:<name>` disambiguate).
            :param mode: `all` (every target settled) or `any` (the first one).
            :param timeout: optional seconds; on expiry you are woken with a reminder.
            """
            return await self.register_wait(module, targets, mode, timeout)

        @channel.build.command()
        async def work(path: str, text__: str = "", name: str = "") -> str:
            """Start one leaf work on a subdirectory — a fork of this commune's session.

            It claims `path` (a subdirectory of this commune's directory, already existing;
            never auto-created), consumes one works slot, forks a session from your current
            session anchor, and hands it the task. The work reads the whole project and
            writes only its path; its commits land on this commune's branch as
            `work(<name>): <title>`; its reports arrive in this commune's room and on your
            next wait wake. Use `retire(name)` to reclaim it when done.

            :param path: the work's directory — a subdirectory of this commune's directory.
            :param text__: the task — the brief this work must carry out.
            :param name: optional short name; empty auto-names `w1`, `w2`, …
            """
            fork = await self._capture_anchor()
            return await module.spawn_work(
                self._info.name, path, text__, name, fork_anchor=fork,
            )

        @channel.build.command()
        async def commune(
                name: str,
                path: str,
                description: str,
                text__: str = "",
                works: int = 0,
        ) -> str:
            """Create a sub-commune on a subdirectory of this commune's directory.

            Its memento branch forks from this commune's branch and its session forks from
            this commune's session. `works` is a quota carved out of this commune's
            remaining budget (0 = the kind default, capped by what remains). A non-empty
            `text__` assigns its first goal and starts it immediately; otherwise the
            sub-commune is created idle.

            :param name: the sub-commune's name — unique within the `commune` owner.
            :param path: the subdirectory (existing) it governs.
            :param description: one line on what this sub-commune is for.
            :param text__: optional first goal.
            :param works: work slots allocated to the sub-commune (0 = default).
            """
            fork = await self._capture_anchor()
            return await module.create_commune(
                name, path, description, works=works, parent=self._info.name,
                goal_text=text__, fork_anchor=fork,
            )

        @channel.build.command()
        async def sub_goal(name: str, text__: str) -> str:
            """Assign a new goal to one of your sub-communes (starts its run).

            :param name: the sub-commune's name.
            :param text__: the goal.
            """
            fork = await self._capture_anchor()
            return await module.assign_goal(
                name, text__, fork_anchor=fork, depend_next_ego_step=False,
                parent_commune=self._info.name,
            )

        @channel.build.command()
        async def retire(name: str) -> str:
            """Retire one of your works or sub-communes (`*` sweeps all your works).

            Retiring a work stops its run, removes its room view and frees its works slot.
            Retiring a sub-commune recurses (children, works, claim, branch archive) and
            returns its unused slots to you. Use distinct tokens or a comma-separated list.

            :param name: a work's short name, a sub-commune's name, a comma-separated list,
                or `*` for all works of this commune.
            """
            return await module.retire_from_commune(self._info.name, name)

        @channel.build.command()
        async def commit(title: str, text__: str = "", op: str = "") -> str:
            """Record one span on this commune's line — your memento deliverable.

            `op="replan"` also folds the context behind this note after the turn: the
            inherited prefix is released and a fresh epoch opens from the note (establish).

            :param title: one line naming the record.
            :param text__: the record — facts, decisions, what holds and what is open.
            :param op: optional operation word (`replan` folds afterwards).
            """
            return await self.record_commit(module, control, title, text__, op)


        channel.build.named_notices(lambda: self._goal_notices(module))
        return channel

    def main_commands(
            self,
            module: "CommuneModule",
            control: MementoControl,
    ) -> Callable[[Any], None]:
        """Mount the commune control channel as a normal child of the body's main channel."""
        def _install(main: Any) -> None:
            main.import_channels(self.control_channel(module, control))

        return _install

    # ── the line ─────────────────────────────────────────────────────────────

    def _channels(self, module: "CommuneModule", control: MementoControl) -> list[Channel]:
        channels: list[Channel] = []
        channels.append(module.ground_channel(self._path))
        channels.append(control.as_channel(
            cross_owner=True,
            commit=False,
            chat=False,
            branch_admin=False,
            latest_title=True,
            description=(
                f"History of this commune — branch `{self._info.name}` of owner "
                f"`{COMMUNE_OWNER}`. Read any owner or branch here; writing this line is the "
                "commune's `commit` act alone."
            ),
        ))
        return channels

    async def _cut_ref(self) -> DshSessionRef | None:
        session = self._session
        if session is None:
            return None
        try:
            anchor = await session.to_anchor()
        except Exception:
            return None
        end_turn = anchor.turn if anchor.turn is not None else self._turn_number
        if end_turn is None or end_turn <= self._committed_turn:
            return None
        return DshSessionRef(
            session_id=anchor.session_id,
            start_turn=self._committed_turn,
            end_turn=end_turn,
            end_seq=anchor.seq,
        )

    async def _coord(self, control: MementoControl, ref) -> str:
        index = await control.branch_index()
        return f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"

    def _trace_metadata(self) -> dict[str, Any]:
        return {
            "commune": {
                "name": self._info.name,
                "path": str(self._path),
                "goal": _one_line(self._goal_text, _TITLE_LIMIT),
            },
        }

    async def record_commit(
            self,
            module: "CommuneModule",
            control: MementoControl,
            title: str,
            body: str,
            op: str = "",
    ) -> str:
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return "[commune] commit needs a title"
        ref = await self._cut_ref()
        if ref is None:
            return "[commune] commit skipped: no new span since the last record"
        op_value = (op or "").strip().lower()
        if op_value not in ("", "replan"):
            return f"[commune] commit op must be empty or `replan` (got {op!r})"
        note = f"{title}\n\n{body.strip()}" if body.strip() else title
        written = await control.commit(
            note, op=op_value, anchor=ref, metadata=self._trace_metadata(),
        )
        if written is None:
            return "[commune] commit skipped: the line refused the write"
        self._committed_turn = ref.end_turn
        coord = await self._coord(control, written)
        self._last_coord = coord
        if op_value == "replan":
            self._replan_note = note
            return f"[commune] committed at `{coord}`; the context folds behind this note after this turn"
        return f"[commune] committed at `{coord}`"

    async def _final_commit(
            self, module: "CommuneModule", control: MementoControl,
    ) -> str:
        ref = await self._cut_ref()
        if ref is None:
            return self._last_coord
        title = f"goal {self._goal_status}: {_one_line(self._goal_text, _TITLE_LIMIT - 24)}"
        body = self._goal_summary.strip()
        note = f"{title}\n\n{body}" if body else title
        try:
            written = await control.commit(
                note, op="", anchor=ref, metadata=self._trace_metadata(),
            )
        except Exception:
            self._logger.warning("commune %s: final commit failed", self._info.name, exc_info=True)
            return ""
        if written is None:
            return self._last_coord
        self._committed_turn = ref.end_turn
        coord = await self._coord(control, written)
        self._last_coord = coord
        return coord

    # ── the words ────────────────────────────────────────────────────────────

    def _motive_messages(self, module: "CommuneModule", record: CommuneRecord) -> list[Message]:
        text = (
            f"commune: `{self._info.name}` (owner `{COMMUNE_OWNER}`, branch `{self._info.name}`)\n"
            f"dir: {record.path}\nroom: {record.room}\n"
            f"works: {record.works_remaining} slot(s) left\n"
            f"goal: [{record.goal_status or 'running'}] {_one_line(record.goal, 300)}"
        )
        return [Message.new(
            tag="commune_motive",
            attributes={
                "commune": self._info.name,
                "branch": self._info.name,
                "path": str(self._path),
                "room": record.room,
                "works_remaining": str(record.works_remaining),
            },
        ).with_content(text)]

    def _position_paragraphs(self, record: CommuneRecord) -> list[str]:
        return [
            (
                f"Commune `commune/{self._info.name}` — you govern the directory `{self._path}`. "
                "Your job is to maintain this directory's environment grounded in facts (its "
                "files — GROUND.md and what they cite). Reads reach the whole project; writes "
                "stop at this directory."
            ),
            (
                "Your own control channel is `commune`: its `goal` notice carries status, goal "
                "text and works budget, and its verbs are called through that channel (e.g. "
                "`<commune:goal status=\"done\" text__=\"…\"/>`). Goal: a commune runs only "
                "for a goal — work toward it, then set its status with `goal` (`done` or "
                "`failed`, text__=summary): the run ends after that turn and the creator gets "
                "one compressed result. The op is refused while live works or sub-communes "
                "remain: govern them first (merge findings, retire works). `wait(targets, "
                "mode=\"all\"|\"any\", timeout=...)` suspends the run on dependencies: it returns "
                "a receipt, flips the goal notice to pending, and the loop parks until the "
                "targets settle, waking you once with their compressed states. Room messages "
                "never knock you — read the messagebox room when you wake."
            ),
            (
                "Delegation (all through the `commune` channel): `work(path, text__=task, "
                "name=\"\")` starts a leaf work on an existing subdirectory (it claims the path, "
                "forks your session, writes only its path, commits as `work(<name>): <title>` "
                "on your branch, and reports back in your room + your wait wake). `commune(name, "
                "path, description, text__=goal, works=k)` carves out a sub-commune on a "
                "subdirectory (its branch forks yours; it reports its goal result to you); "
                "`sub_goal(name, text__)` assigns an idle sub-commune a new goal. `retire(name)` "
                "retires a work or sub-commune; `retire(\"*\")` sweeps all works. The `works` "
                "budget is shared down the tree — a work costs one slot, retiring frees it, a "
                "sub-commune costs one slot plus its quota (carved out of yours)."
            ),
            (
                "Anti-bureaucracy: do the thinking yourself; delegate only repetitive domain "
                "tasks with a clear brief. A work or sub-commune is a real parallel unit, never "
                "a way to avoid the task. Facts belong in files in this directory, not in the "
                "conversation. End a goal only after its works have been reclaimed and their "
                "findings merged."
            ),
            (
                "Channels: `commune` is your control channel (goal notice + verbs); the "
                "`messagebox` channel is imported (this commune's room — read it when you wake, "
                "send there to talk to works); call its commands with the channel prefix "
                "(`<messagebox:read room=\"…\"/>`, `<messagebox:send room=\"…\">…"
                "</messagebox:send>` — a bare `<read/>` does not exist). `ground` (this "
                "directory's cognitive field) and `memento` (this line's history) are gated — "
                "mount one before using it. `commit(title, text__=..., op=\"\")` on the commune "
                "channel writes a record on this line; `op=\"replan\"` folds the inherited "
                "context behind your note after the turn (the establish fold). `exec` is a "
                "system primitive on the main channel."
            ),
        ]


# ── the work loop ────────────────────────────────────────────────────────────


class CommuneWorkLoop(EmanationLoop):
    """One leaf work of a commune — a fork of the commune's session on one directory."""

    def __init__(
            self,
            *,
            info: EmanationInfo,
            commune: str,
            short: str,
            path: Path,
            task: str,
            project_home: Path,
            ghost_home: Path | None = None,
            config: CommuneConfig | None = None,
            fork_anchor: DshSessionAnchor | None = None,
            claim_handle: WorkspaceClaim | None = None,
            warm_interval: float = PROMPT_CACHE_TTL_SECONDS,
    ) -> None:
        self._info = info
        self._commune = commune
        self._short = short
        self._path = Path(path)
        self._task = (task or "").strip()
        self._project_home = Path(project_home)
        self._ghost_home = Path(ghost_home) if ghost_home is not None else None
        self._config = config or CommuneConfig()
        self._logger = logging.getLogger("moss.emanation.commune.work")
        super().__init__(ttl=self._config.idle_timeout, warm_interval=warm_interval)
        self._fork_anchor = fork_anchor
        self._claim = claim_handle
        self._run_id = f"{info.unique_name}#{uuid.uuid4().hex[:8]}"
        self._session: EmanationSession | None = None
        self._closed = False
        self._parked = False
        self._turn_number: int | None = None
        self._committed_turn = 0
        self._last_message = ""
        self._last_coord = ""

    # ── identity ─────────────────────────────────────────────────────────────

    @property
    def id(self) -> str:
        return self._run_id

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def commune(self) -> str:
        return self._commune

    @property
    def short(self) -> str:
        return self._short

    @property
    def path(self) -> Path:
        return self._path

    @property
    def parked(self) -> bool:
        return self._parked

    @property
    def depend_next_ego_step(self) -> bool:
        # Started on demand from a commune session (or an ego verb): whatever anchor the
        # spawn carries is the fork point; no reason to wait for the ego's next edge.
        return False

    @property
    def session(self) -> EmanationSession:
        if self._session is None:
            raise AttributeError(f"{self.unique_name} has no open session")
        return self._session

    def state_notice(self) -> str:
        if self._closed:
            return ""
        return "waiting" if self._parked else "running"

    def validate_against(self, module: EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")
        if not isinstance(module, CommuneModule):
            raise TypeError("a commune work loop runs only in a commune module")

    # ── the run ──────────────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, CommuneModule):
            raise TypeError("a commune work loop runs only in a commune module")
        from ghoshell_moss.ghosts.dolores.emanation.session import EmanationForeignTurnError

        control = module.control_for(self._commune)
        session = await module.new_emanation_session(
            name=self._info.name,
            description=f"work {self._short} of commune `{self._commune}`: {_one_line(self._task, 80)}",
            position_paragraphs=self._position_paragraphs(),
            anchor=self._fork_anchor,
            writable=self._path,
            main_commands=self.main_commands(module, control, output),
            channels=[module.ground_channel(self._path)],
            epoch_context={"commune_work": lambda: self._motive_messages()},
            turn_timeout=self._config.turn_timeout,
            compact_after_turns=self._config.compact_after_turns,
            compact_notice=self._config.compact_notice,
        )
        self._session = session
        self._bind_tasks(getattr(module, "connection", None), logger=self._logger)
        try:
            async with session:
                try:
                    await session.inject([self._task_message()])
                    prompt = self._wake_prompt()
                    while True:
                        try:
                            result = await session.steer([prompt])
                        except EmanationForeignTurnError:
                            self._logger.info(
                                "commune work %s: a foreign turn ended; waiting", self.unique_name,
                            )
                        else:
                            self._turn_number = result.turn
                            self._last_message = (result.final_response or "").strip()
                            if self._last_message:
                                output(self.new_output(
                                    EmanationLoopState.progress,
                                    Message.new(
                                        tag="work_report",
                                        attributes={
                                            "commune": self._commune,
                                            "work": self._short,
                                            "coord": self._last_coord,
                                        },
                                    ).with_content(self._last_message),
                                ))
                        self._parked = True
                        output(self.new_output(EmanationLoopState.idled, self._park_text()))
                        try:
                            payload = await self._park(session)
                        finally:
                            self._parked = False
                        if payload is None:
                            return
                        inputs = self._turn_inputs(payload)
                        if inputs:
                            await session.inject(inputs)
                        prompt = self._wake_prompt()
                finally:
                    try:
                        await self._final_commit(control)
                    except Exception:
                        self._logger.warning(
                            "commune work %s: final commit failed", self.unique_name, exc_info=True,
                        )
                    await settle_session(
                        session, label=f"work {self._short} of commune {self._commune}",
                    )
        finally:
            self._closed = True
            self._session = None
            if self._claim is not None:
                self._claim.release()
                self._claim = None

    # ── turn inputs ──────────────────────────────────────────────────────────

    def _turn_inputs(self, payload: _Inbox | Message) -> list[Message]:
        if isinstance(payload, _Inbox):
            drained = payload
        else:
            drained = _Inbox(
                messages=[], others=[],
                hint=payload if isinstance(payload, Message) else None,
            )
        inputs: list[Message] = []
        for message in drained.messages:
            inputs.append(Message.new(
                tag="messagebox_message",
                attributes={
                    "from": message.sender,
                    "room": message.room,
                    "seq": str(message.seq),
                },
            ).with_content(message.body or "(empty)"))
        if drained.others:
            inputs.append(Message.new(
                tag="messagebox_hint",
                attributes={"rooms": ", ".join(drained.others)},
            ).with_content(
                "Other rooms with unread messages: " + ", ".join(drained.others)
            ))
        if not inputs and drained.hint is not None:
            inputs.append(drained.hint)
        return inputs

    def _task_message(self) -> Message:
        return Message.new(
            tag="commune_work",
            attributes={
                "commune": self._commune,
                "work": self._short,
                "path": str(self._path),
            },
        ).with_content(self._task)

    def _wake_prompt(self) -> Message:
        return Message.new(
            tag="commune_work_wake",
            attributes={"work": self._short},
        ).with_content(
            "Your task from the commune is in the inputs above. Do it in your directory; "
            "record what is worth keeping with `commit(title, text__=...)`; finish your turn "
            "when the assignment is done — the loop parks and waits for the next message."
        )

    def _park_text(self) -> str:
        where = f"; last `{self._last_coord}`" if self._last_coord else ""
        return (
            f"[work {self._short}] waiting on commune `{self._commune}` up to "
            f"{self._ttl:g}s for the next message{where}."
        )

    # ── the line ─────────────────────────────────────────────────────────────

    async def _cut_ref(self) -> DshSessionRef | None:
        session = self._session
        if session is None:
            return None
        try:
            anchor = await session.to_anchor()
        except Exception:
            return None
        end_turn = anchor.turn if anchor.turn is not None else self._turn_number
        if end_turn is None or end_turn <= self._committed_turn:
            return None
        return DshSessionRef(
            session_id=anchor.session_id,
            start_turn=self._committed_turn,
            end_turn=end_turn,
            end_seq=anchor.seq,
        )

    async def _coord(self, control: MementoControl, ref) -> str:
        index = await control.branch_index()
        return f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"

    def _trace_metadata(self) -> dict[str, Any]:
        return {
            "commune_work": {
                "commune": self._commune,
                "work": self._short,
                "path": str(self._path),
            },
        }

    async def record_commit(
            self,
            module: "CommuneModule",
            control: MementoControl,
            title: str,
            body: str,
    ) -> str:
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return f"[work {self._short}] commit needs a title"
        ref = await self._cut_ref()
        if ref is None:
            return f"[work {self._short}] commit skipped: no new span since the last record"
        note = f"{title}\n\n{body.strip()}" if body.strip() else title
        written = await control.commit(
            note, op="work", target=self._short, anchor=ref, metadata=self._trace_metadata(),
        )
        if written is None:
            return f"[work {self._short}] commit skipped: the line refused the write"
        self._committed_turn = ref.end_turn
        self._last_coord = await self._coord(control, written)
        return f"[work {self._short}] committed at `{self._last_coord}`"

    async def _final_commit(self, control: MementoControl) -> None:
        ref = await self._cut_ref()
        if ref is None:
            return
        text = self._last_message.strip()
        first = ""
        for line in text.splitlines():
            cleaned = line.strip().lstrip("#").strip()
            if cleaned:
                first = cleaned
                break
        title = (first or "session end")[:_TITLE_LIMIT]
        note = f"{title}\n\n{text}" if text and text != title else title
        written = await control.commit(
            note, op="work", target=self._short, anchor=ref, metadata=self._trace_metadata(),
        )
        if written is None:
            return
        self._committed_turn = ref.end_turn
        self._last_coord = await self._coord(control, written)

    def main_commands(
            self,
            module: "CommuneModule",
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> Callable[[Any], None]:
        def _install(channel: Any) -> None:
            @channel.build.command()
            async def commit(title: str, text__: str = "") -> str:
                """Record one span on the commune's branch — the runtime writes the line as
                `work(<name>): <title>`; pass only the title, not the prefix.

                :param title: one line naming the record (no `work(...):` prefix).
                :param text__: the record — what was done or found, worth reading later.
                """
                return await self.record_commit(module, control, title, text__)

        return _install

    # ── the words ────────────────────────────────────────────────────────────

    def _motive_messages(self) -> list[Message]:
        text = (
            f"commune: `{self._commune}` — you are its work `{self._short}`\n"
            f"dir: {self._path}\n"
            f"task: {_one_line(self._task, 300)}"
        )
        return [Message.new(
            tag="commune_work_motive",
            attributes={
                "commune": self._commune,
                "work": self._short,
                "path": str(self._path),
            },
        ).with_content(text)]

    def _position_paragraphs(self) -> list[str]:
        return [
            (
                f"Work `{self._short}` of commune `{self._commune}` (emanation "
                f"`commune/{self._info.name}`). You were dispatched by that commune with one "
                "task — see the inputs above."
            ),
            (
                f"Directory: `{self._path}` — the only tree you may write (cwd / writable). "
                "Reads reach the whole project."
            ),
            (
                "Communication: the commune's room is the `messagebox` channel you belong to "
                "— read it with `<messagebox:read room=\"…\"/>` when your turn wakes, speak "
                "with `<messagebox:send room=\"…\">…</messagebox:send>` (the channel prefix "
                "is required). Reports reach the commune automatically."
            ),
            (
                "Record: `commit(title, text__=…)` writes one line on the commune's branch — "
                "the runtime renders it as `work(<name>): <title>`; pass only the title, not "
                "the prefix. The loop writes a final commit for any uncommitted span when the "
                "run ends. Your turn's final answer is reported to the commune."
            ),
            (
                "This is a running work, not a one-shot: finish your turn when the current "
                "assignment is done; the loop parks and waits up to the TTL for the next "
                "message, then ends. End the turn with `wait_next` when there is nothing more "
                "to do."
            ),
        ]


# ── the module ───────────────────────────────────────────────────────────────


class CommuneModule(AbsEmanationModule[CommuneLoop | CommuneWorkLoop]):
    """The commune kind's custody: records, claims, rooms, budgets, waits and the tree."""

    def __init__(
            self,
            *,
            meta: EmanationMeta,
            connection: DshConnection,
            context: DoloresContext,
            mementos: DoloresMementoManager,
            arbiter: WorkspaceArbiter,
            config: CommuneConfig | None = None,
            ego_state: object | None = None,
            container: object | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(
            meta=meta, connection=connection, context=context, logger=logger,
            container=container,
        )
        self._mementos = mementos
        self._arbiter = arbiter
        self._config = config or CommuneConfig()
        self._ego_state = ego_state
        self._owner_memento = None
        self._records: dict[str, CommuneRecord] = {}
        self._record_dirs: dict[str, Path] = {}
        self._claims: dict[str, WorkspaceClaim] = {}
        self._work_claims: dict[str, WorkspaceClaim] = {}
        self._works: dict[str, WorkEntry] = {}
        self._work_counters: dict[str, int] = {}

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def _open(self) -> None:
        owner = self._mementos.get(COMMUNE_OWNER, or_create=True)
        await owner.__aenter__()
        self._owner_memento = owner
        await self._restore()

    async def _close(self) -> None:
        for name in list(self._claims):
            claim = self._claims.pop(name)
            claim.release()
        for name in list(self._work_claims):
            claim = self._work_claims.pop(name)
            claim.release()
        self._works.clear()
        self._records.clear()
        self._record_dirs.clear()
        owner, self._owner_memento = self._owner_memento, None
        if owner is not None:
            await owner.__aexit__(None, None, None)

    @property
    def connection(self) -> DshConnection:
        return self._connection

    @property
    def context(self) -> DoloresContext:
        return self._ctx

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    @property
    def mementos(self) -> DoloresMementoManager:
        return self._mementos

    @property
    def arbiter(self) -> WorkspaceArbiter:
        return self._arbiter

    @property
    def config(self) -> CommuneConfig:
        return self._config

    def _commune_holder(self, name: str) -> str:
        return f"{self.meta.kind()}/{name}"

    def _commune_account(self, name: str) -> str:
        return f"emanation/{self.meta.kind()}/{name}"

    def _work_account(self, commune: str, short: str) -> str:
        return f"emanation/{self.meta.kind()}/{commune}-work-{short}"

    # ── restore ──────────────────────────────────────────────────────────────

    async def _restore(self) -> None:
        """Rebuild the records from the owner's branch catalog and re-claim the directories.

        Nothing live survives a restart: a work's slot is freed (free slots are recomputed
        from ``works_total`` minus the quotas reserved by active children), a non-terminal
        goal is marked failed (a running goal is not resumed), work room views are pruned and
        every directory is re-claimed in parent-before-child order.
        """
        owner = self._mementos.get(COMMUNE_OWNER, or_create=True)
        try:
            _, rows = await owner.alist_branch_catalog(limit=None)
        except Exception:
            self._logger.warning("commune: listing branches on open failed", exc_info=True)
            return
        pending: list[CommuneRecord] = []
        for index, ref, active in rows:
            if not active:
                continue
            branch = await owner.aget_branch_by_index(index)
            if branch is None:
                continue
            doc = CommuneRecord.from_file(branch.path / COMMUNE_FILE, default_name=ref.name)
            if doc is None:
                self._logger.warning(
                    "commune %s: cannot read %s in %s", ref.name, COMMUNE_FILE, branch.path,
                )
                continue
            self._record_dirs[ref.name] = branch.path
            self._records[ref.name] = doc
            pending.append(doc)
        for doc in self._records.values():
            doc.works_total = doc.works_total or doc.works_remaining
        for doc in self._records.values():
            reserved = sum(
                self._records[child].works_total + 1  # quota + the child node's own slot
                for child in doc.children_list()
                if child in self._records
            )
            recomputed = max(0, doc.works_total - reserved)
            changed = recomputed != doc.works_remaining
            doc.works_remaining = recomputed
            if doc.goal_status not in _TERMINAL_STATUSES and doc.goal_status:
                doc.goal_status = "failed"
                doc.goal_summary = (
                    doc.goal_summary or "interrupted by a restart — a running goal is not resumed"
                )
                changed = True
            if changed:
                self.save_record(doc)
            self._prune_work_views(doc)
        # Re-claim: roots first, then children whose parent claim exists (repeat for depth).
        while pending:
            remaining: list[CommuneRecord] = []
            progressed = False
            for rec in pending:
                if rec.name in self._claims or not rec.path:
                    continue
                if rec.parent and rec.parent not in self._claims:
                    remaining.append(rec)
                    continue
                try:
                    self._claims[rec.name] = self._arbiter.claim(
                        self._commune_holder(rec.name),
                        rec.path,
                        parent=self._commune_holder(rec.parent) if rec.parent else None,
                    )
                    progressed = True
                except Exception as error:
                    self._logger.warning(
                        "commune %s: could not re-claim its directory %s: %s",
                        rec.name, rec.path, error,
                    )
            pending = remaining
            if not pending or not progressed:
                break
        for rec in pending:
            self._logger.warning("commune %s: directory claim not restored", rec.name)

    def _prune_work_views(self, record: CommuneRecord) -> None:
        """Remove work members a crashed process left in the commune room (works don't survive)."""
        bus = self._message_bus()
        if bus is None or not record.room:
            return
        try:
            box = bus.account(self._commune_account(record.name))
            room = box.room_at(record.room)
            prefix = f"emanation/{self.meta.kind()}/{record.name}-work-"
            for view in room.members():
                account = getattr(view, "account", "")
                if account.startswith(prefix):
                    room.remove(account)
        except Exception:
            self._logger.debug(
                "commune %s: pruning stale work views failed", record.name, exc_info=True,
            )

    # ── records ──────────────────────────────────────────────────────────────

    def require_record(self, name: str) -> CommuneRecord | None:
        return self._records.get(name)

    def save_record(self, record: CommuneRecord) -> None:
        directory = self._record_dirs.get(record.name)
        if directory is None:
            self._logger.warning("commune %s: no branch directory to save the record", record.name)
            return
        try:
            record.save(directory / COMMUNE_FILE)
        except Exception:
            self._logger.warning("commune %s: saving Commune.md failed", record.name, exc_info=True)

    def _prune_dead_works(self, commune: str) -> None:
        """Drop ended (not live, not retired) work entries of a commune — a new goal starts clean."""
        dead = [
            emanation for emanation, entry in self._works.items()
            if entry.commune == commune and self._live_loop(emanation) is None
        ]
        for emanation in dead:
            entry = self._works.pop(emanation)
            self._release_work_slot(emanation)
            self._release_work_claim(emanation)
            self._remove_work_view(entry)

    def control_for(self, name: str) -> MementoControl:
        read = self._read_commit(self._connection) if self._connection is not None else None
        return self._mementos.control(
            COMMUNE_OWNER, name, or_create=True, read=read, logger=self._logger,
        )

    @staticmethod
    def _read_commit(connection: DshConnection):
        async def _read(view) -> str:
            anchor = CommitAnchor.of(view)
            if anchor is None:
                raise RuntimeError(f"commit {view.coord} carries no session anchor")
            ref = anchor.ref
            payload = await connection.call(
                _READ_ROUTE, {"ref": ref.model_dump(mode="json")},
            )
            events = [event_from_dict(event) for event in (payload or {}).get("events", [])]
            return render_transcript(events)

        return _read

    # ── live lookups ─────────────────────────────────────────────────────────

    def _live_loop(self, name: str) -> CommuneLoop | CommuneWorkLoop | None:
        for bucket in (self._running_loops, self._pending_loops):
            loop = bucket.get(name)
            if isinstance(loop, (CommuneLoop, CommuneWorkLoop)):
                return loop
        return None

    def live_for(self, name: str) -> CommuneLoop | CommuneWorkLoop | None:
        return self._live_loop(name)

    def live_commune_loop(self, name: str) -> CommuneLoop | None:
        loop = self._live_loop(name)
        return loop if isinstance(loop, CommuneLoop) else None

    def live_children(self, commune: str) -> list[str]:
        """Live works and sub-communes of one commune — the goal `done` guard reads this."""
        items: list[str] = []
        for entry in self._works.values():
            if entry.commune != commune or entry.retired:
                continue
            if self._live_loop(entry.emanation) is not None:
                items.append(f"work {entry.short}")
        record = self._records.get(commune)
        if record is not None:
            for child in record.children_list():
                if self._live_loop(child) is not None:
                    items.append(f"commune {child}")
        return items

    # ── message box / rooms ──────────────────────────────────────────────────

    def _message_bus(self):
        container = self._container
        if container is None:
            return None
        try:
            from ghoshell_moss.core.blueprint.message_bus import MessageBus

            return container.get(MessageBus)
        except Exception:
            return None

    def _send_system(self, record: CommuneRecord, text: str, message_type: str) -> None:
        bus = self._message_bus()
        if bus is None or not record.room:
            return
        try:
            box = bus.account(self._commune_account(record.name))
            room = box.room_at(record.room)
            room.send(text, message_type=message_type)
        except Exception:
            self._logger.debug("commune %s: room system message failed", record.name, exc_info=True)

    def _remove_work_view(self, entry: WorkEntry) -> None:
        bus = self._message_bus()
        record = self._records.get(entry.commune)
        if bus is None or record is None or not record.room:
            return
        try:
            box = bus.account(self._commune_account(entry.commune))
            room = box.room_at(record.room)
            room.remove(self._work_account(entry.commune, entry.short))
        except Exception:
            self._logger.debug(
                "commune %s: removing work `%s` from the room failed",
                entry.commune, entry.short, exc_info=True,
            )

    def ground_channel(self, path: Path) -> Channel:
        from ghoshell_moss.channels.ground_channel import new_ground_channel

        resolved = Path(path).resolve()
        project = Path(self._ctx.project_home).resolve()
        boundary = project if resolved.is_relative_to(project) else resolved
        return new_ground_channel(
            resolved,
            boundary=boundary,
            name="ground",
            description=(
                f"The cognitive field of {resolved} — `render` draws the face of a position "
                "under it."
            ),
        )

    # ── outputs: child reports route upward, never to the ego ────────────────

    def _output_parent(self, name: str) -> str | None:
        entry = self._works.get(name)
        if entry is not None:
            return entry.commune
        record = self._records.get(name)
        if record is not None and record.parent:
            return record.parent
        return None

    def _emit(self, output: EmanationOutput) -> None:
        parent = self._output_parent(output.info.name)
        if parent is None:
            super()._emit(output)
            return
        if self._closing:
            self._dropped += 1
            return
        if output.loop_id not in self._live:
            return
        self._last_state[output.info.name] = output.state
        self._on_child_output(parent, output.info.name, output)

    def _on_child_output(self, parent: str, name: str, output: EmanationOutput) -> None:
        text = _output_text(output)
        entry = self._works.get(name)
        if entry is not None:
            if output.state == EmanationLoopState.progress:
                if text:
                    entry.report = text
                for message in output.messages:
                    meta = getattr(message, "meta", None)
                    coord = (getattr(meta, "attributes", None) or {}).get("coord", "")
                    if coord:
                        entry.coord = coord
            elif output.state in (
                EmanationLoopState.done, EmanationLoopState.error, EmanationLoopState.stopped,
            ):
                entry.state = "ended"
                if text and not entry.report:
                    entry.report = text
                self._mark_work_finished(entry, output.state.value, output.reason)

    def _mark_work_finished(self, entry: WorkEntry, state: str, reason: str) -> None:
        if entry.finish_posted:
            return
        entry.finish_posted = True
        record = self._records.get(entry.commune)
        if record is None:
            return
        tail = ""
        if entry.report:
            tail = f" — {_one_line(entry.report, 160)}"
        elif reason:
            tail = f" — {reason}"
        self._send_system(record, f"work {entry.short} {state}{tail}", _SYSTEM_WORK)

    def _forget(self, loop: EmanationLoop) -> None:
        name = loop.info.name
        super()._forget(loop)
        entry = self._works.get(name)
        if entry is None or entry.loop_id != loop.id:
            # Not the entry this loop created (the name was reused by a new work): leave it.
            return
        task = self._loop_tasks.get(name)
        if task is not None and not task.done():
            # The task outlived the stop grace and was abandoned by the module's stop(); its
            # claim, slot and view stay until its own late ``_forget`` runs.
            return
        entry.live = False
        entry.state = "ended"
        self._release_work_slot(name)
        self._release_work_claim(name)
        self._remove_work_view(entry)

    def _release_work_slot(self, emanation: str) -> None:
        entry = self._works.get(emanation)
        if entry is None or entry.slot_released:
            return
        entry.slot_released = True
        record = self._records.get(entry.commune)
        if record is not None:
            record.works_remaining += 1
            self.save_record(record)

    # ── waiting / targets ────────────────────────────────────────────────────

    def resolve_targets(self, commune: str, raw_targets: str) -> tuple[list[str], str]:
        """Resolve a `wait` target list to canonical emanation names, or an error string."""
        record = self._records.get(commune)
        if record is None:
            return [], f"no commune `{commune}`"
        text = (raw_targets or "").strip()
        if not text:
            return [], "wait needs at least one target (a work or sub-commune name)"
        tokens = [token for token in re.split(r"[,\s]+", text) if token]
        works = [e for e in self._works.values() if e.commune == commune and not e.retired]
        subs = record.children_list()
        resolved: list[str] = []
        for token in tokens:
            value = token.strip()
            if value.startswith("emanation/"):
                value = value[len("emanation/"):]
            if value.startswith("commune/"):
                value = value[len("commune/"):]
            prefix = ""
            if value.startswith("work:"):
                prefix, value = "work", value[len("work:"):]
            elif value.startswith("commune:"):
                prefix, value = "commune", value[len("commune:"):]
            if prefix in ("", "work"):
                match = next(
                    (e for e in works if e.short == value or e.emanation == value), None,
                )
                if match is not None:
                    resolved.append(match.emanation)
                    continue
            if prefix in ("", "commune") and value in subs:
                resolved.append(value)
                continue
            return [], (
                f"unknown wait target `{token}` — works: "
                f"{[e.short for e in works]}; sub-communes: {subs}"
            )
        return resolved, ""

    def wait_status(
            self, commune: str, targets: list[str], mode: str = "all",
    ) -> tuple[list[str], bool]:
        """The compressed state of every wait target and whether the quantifier is met."""
        settled: list[bool] = []
        lines: list[str] = []
        for name in targets:
            done, line = self._target_state(name)
            settled.append(done)
            lines.append(line)
        satisfied = all(settled) if mode == "all" else any(settled)
        return lines, satisfied

    def _target_state(self, name: str) -> tuple[bool, str]:
        entry = self._works.get(name)
        if entry is not None:
            loop = self._live_loop(name)
            if loop is None:
                state = "ended"
                settled = True
            elif getattr(loop, "parked", False):
                state = "settled (idle, waiting for its next message)"
                settled = True
            else:
                state = "running"
                settled = False
            line = f"work {entry.short}: {state}"
            if entry.coord:
                line += f"; last commit `{entry.coord}`"
            if entry.report:
                line += f"; last report: {_one_line(entry.report, 240)}"
            return settled, line
        record = self._records.get(name)
        if record is not None:
            loop = self._live_loop(name)
            status = record.goal_status or ""
            if status in _TERMINAL_STATUSES:
                # Terminal is not settled until the loop has actually exited (it still has the
                # final commit and session settle to do); live_children uses the same predicate.
                settled = loop is None
                if loop is not None:
                    status = "finishing"
            elif loop is None:
                settled = True
                status = f"idle ({status})" if status else "idle"
            else:
                settled = False
                status = status if status == "pending" else "running"
            line = f"commune {name}: goal {status or 'idle'}"
            if record.goal_coord:
                line += f"; coord `{record.goal_coord}`"
            if record.goal_summary:
                line += f" — {_one_line(record.goal_summary, 240)}"
            return settled, line
        return True, f"{name}: missing"

    # ── the ego's verbs ──────────────────────────────────────────────────────

    async def create_commune(
            self,
            name: str,
            path: str,
            description: str,
            works: int = 0,
            *,
            parent: str = "",
            goal_text: str = "",
            fork_anchor: DshSessionAnchor | None = None,
    ) -> str:
        try:
            cname = _commune_name(name)
        except ValueError as error:
            return f"[commune] {error}"
        desc = _one_line(description)
        if not desc:
            return "[commune] the description must not be empty"
        parent_record = self._records.get(parent) if parent else None
        if parent and parent_record is None:
            return f"[commune] no parent commune `{parent}`"
        raw = (path or "").strip()
        if not raw:
            return "[commune] create needs a path — an existing directory"
        if parent_record is not None:
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = Path(parent_record.path) / candidate
            target = candidate.resolve()
            parent_root = Path(parent_record.path).resolve()
            if target == parent_root or not target.is_relative_to(parent_root):
                return (
                    f"[commune] a sub-commune's directory must be a subdirectory of "
                    f"`{parent_root}` (got {target})"
                )
        else:
            try:
                target = normalize_scope(raw, self._ctx.project_home)
            except ValueError as error:
                return f"[commune] {error}"
            project_root = Path(self._ctx.project_home).resolve()
            ghost_root = (
                Path(self._ctx.ghost_home).resolve() if self._ctx.ghost_home is not None else None
            )
            inside = target.is_relative_to(project_root) or (
                ghost_root is not None and target.is_relative_to(ghost_root)
            )
            if not inside:
                return (
                    f"[commune] a commune directory must be inside the project home or the "
                    f"ghost home (got {target})"
                )
            if target == project_root or (ghost_root is not None and target == ghost_root):
                return "[commune] a home root itself cannot be a commune directory"
        guarded = home_write_guard(target, self._ctx.project_home, self._ctx.ghost_home)
        if guarded is not None:
            return f"[commune] {guarded}"
        if not target.exists():
            return f"[commune] directory does not exist: {target} — create it first"
        if not target.is_dir():
            return f"[commune] not a directory: {target}"
        if cname in self._records:
            return f"[commune] commune `{cname}` already exists"
        if parent_record is not None and any(
            entry.commune == parent and entry.short == cname and not entry.retired
            for entry in self._works.values()
        ):
            return f"[commune] `{cname}` is already a work name under `{parent}`"
        owner = self._mementos.get(COMMUNE_OWNER, or_create=True)
        try:
            if await owner.aget_branch(cname, archived=False) is not None:
                return (
                    f"[commune] branch `{cname}` already exists in owner `{COMMUNE_OWNER}` — "
                    "pick another name"
                )
        except Exception:
            pass
        if works < 0:
            return "[commune] works must be >= 0"
        if parent_record is not None:
            remaining = parent_record.works_remaining
            if works > 0:
                alloc = works
            else:
                alloc = min(self._config.default_works, max(0, remaining - 1))
            cost = alloc + 1  # the child node costs one slot, plus its quota
            if alloc < 1:
                return (
                    "[commune] a sub-commune needs a works quota of at least 1 (plus one slot "
                    f"for the node itself); parent `{parent}` has {remaining} slot(s) left"
                )
            if cost > remaining:
                return (
                    f"[commune] works={alloc} plus the node slot (cost {cost}) exceeds the "
                    f"parent's remaining budget ({remaining})"
                )
        else:
            alloc = works if works > 0 else self._config.default_works
            cost = 0
        bus = self._message_bus()
        if bus is None:
            return "[commune] no message bus is mounted — commune not created"
        if parent_record is not None:
            parent_record.works_remaining -= cost
            self.save_record(parent_record)
        holder = self._commune_holder(cname)
        parent_holder = self._commune_holder(parent) if parent else None
        try:
            claim = self._arbiter.claim(holder, target, parent=parent_holder)
        except (WorkspaceOccupiedError, ValueError) as error:
            self._rollback_parent_budget(parent_record, cost)
            return f"[commune] {error}"
        control = self.control_for(cname)
        try:
            if parent_record is not None:
                parent_control = self.control_for(parent)
                branch = await parent_control.fork(cname, desc, coord="")
            else:
                metadata = {
                    **scope_metadata(target, self._ctx.project_home, self._ctx.ghost_home),
                    "commune_parent": "",
                }
                branch = await control.ensure_branch(
                    description=desc, metatype="commune", metadata=metadata,
                )
        except Exception as error:
            claim.release()
            self._rollback_parent_budget(parent_record, cost)
            return f"[commune] could not create branch `{cname}`: {error}"
        index = getattr(branch, "index", None)
        room_name = f"room-{index}" if index is not None else "room"
        try:
            box = bus.account(self._commune_account(cname))
            room = box.room(room_name)
            room.set_description(desc)
            room_address = room.address
        except Exception as error:
            claim.release()
            with contextlib.suppress(Exception):
                await owner.async_archive_branch(cname)
            self._rollback_parent_budget(parent_record, cost)
            return f"[commune] could not create the commune room: {error}"
        branch_path = branch.path
        now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        record = CommuneRecord(
            name=cname,
            description=desc,
            path=str(target),
            room=room_address,
            owner=("ego" if parent_record is None else parent),
            parent=parent,
            children="",
            works_remaining=alloc,
            works_total=alloc,
            created=now,
        )
        self._records[cname] = record
        self._record_dirs[cname] = branch_path
        self._claims[cname] = claim
        self.save_record(record)
        if parent_record is not None:
            children = parent_record.children_list()
            if cname not in children:
                children.append(cname)
            parent_record.children = ",".join(children)
            self.save_record(parent_record)
        self._send_system(
            record, f"commune {cname} created on {target} (works {alloc})", _SYSTEM_COMMUNE,
        )
        receipt = (
            f"[commune] commune/{cname} created — dir `{target}`, branch "
            f"#{index if index is not None else '?'}, room `{room_address}`, "
            f"works {alloc} slot(s)"
        )
        if parent:
            receipt += f" (in `{parent}`)"
        if (goal_text or "").strip():
            assigned = await self.assign_goal(
                cname, goal_text, fork_anchor=fork_anchor, depend_next_ego_step=False,
                parent_commune=parent,
            )
            receipt += "; " + assigned
        return receipt

    def _rollback_parent_budget(self, parent_record: CommuneRecord | None, cost: int) -> None:
        if parent_record is None or cost <= 0:
            return
        parent_record.works_remaining += cost
        self.save_record(parent_record)

    async def assign_goal(
            self,
            name: str,
            goal_text: str,
            *,
            anchor: str | None = None,
            fork_anchor: DshSessionAnchor | None = None,
            depend_next_ego_step: bool = True,
            parent_commune: str = "",
    ) -> str:
        record = self._records.get(name)
        if record is None:
            return f"[commune] no commune `{name}`"
        if record.parent:
            if parent_commune != record.parent:
                return (
                    f"[commune] `{name}` is a sub-commune of `{record.parent}` — only its "
                    "parent commune can give it goals"
                )
        elif parent_commune:
            return f"[commune] no sub-commune `{name}` under `{parent_commune}`"
        text = (goal_text or "").strip()
        if not text:
            return "[commune] the goal must not be empty"
        self._prune_dead_works(name)
        live = self.live_commune_loop(name)
        if live is not None:
            return (
                f"[commune] commune `{name}` is busy with a goal ({live.goal_status}) — "
                "wait for it or stop it first"
            )
        if anchor:
            control = self.control_for(name)
            try:
                view = await control.resolve_anchor(anchor)
            except FileNotFoundError as error:
                return f"[commune] anchor `{anchor}` does not resolve: {error}"
            if view is None:
                return f"[commune] anchor `{anchor}` does not resolve to a memento commit"
            commit_anchor = CommitAnchor.of(view)
            if commit_anchor is None:
                return f"[commune] commit `{anchor}` carries no session anchor"
            fork_anchor = commit_anchor.session_anchor()
        elif anchor == "":
            fork_anchor = None
        info = self.meta.new_info(name, description=f"commune {name}: {record.description}")
        loop = CommuneLoop(
            info=info,
            description=record.description,
            path=Path(record.path),
            goal=text,
            project_home=self._ctx.project_home,
            ghost_home=self._ctx.ghost_home,
            config=self._config,
            fork_anchor=fork_anchor,
            depend_next_ego_step=depend_next_ego_step,
        )
        try:
            receipt = await self.add(loop)
        except Exception as error:
            return f"[commune] could not start the goal for `{name}`: {error}"
        return f"[commune] goal for `{name}`: {_one_line(text, 80)} — {receipt}"

    async def spawn_work(
            self,
            commune: str,
            raw_path: str,
            task: str,
            name: str = "",
            *,
            fork_anchor: DshSessionAnchor | None = None,
    ) -> str:
        record = self._records.get(commune)
        if record is None:
            return f"[commune] no commune `{commune}`"
        text = (task or "").strip()
        if not text:
            return "[commune] work needs a task"
        raw = (raw_path or "").strip()
        if not raw:
            return "[commune] work needs a path — a subdirectory of the commune"
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = Path(record.path) / candidate
        target = candidate.resolve()
        root = Path(record.path).resolve()
        if target == root or not target.is_relative_to(root):
            return f"[commune] a work's directory must be a subdirectory of `{root}` (got {target})"
        if not target.exists():
            return f"[commune] directory does not exist: {target} — create it first"
        if not target.is_dir():
            return f"[commune] not a directory: {target}"
        if record.works_remaining <= 0:
            return "[commune] works budget exhausted (0 left) — retire finished works to free slots"
        try:
            short = self._work_short(commune, record, name)
        except ValueError as error:
            return f"[commune] {error}"
        emanation = f"{commune}-work-{short}"
        existing_entry = self._works.get(emanation)
        if existing_entry is not None and not existing_entry.retired:
            return f"[commune] work `{short}` already exists — retire it first"
        if emanation in self._records:
            return (
                f"[commune] emanation name `{self.meta.kind()}/{emanation}` collides with an "
                "existing commune — pick another work name"
            )
        holder = self._commune_holder(emanation)
        try:
            claim = self._arbiter.claim(holder, target, parent=self._commune_holder(commune))
        except (WorkspaceOccupiedError, ValueError) as error:
            return f"[commune] {error}"
        bus = self._message_bus()
        if bus is None:
            claim.release()
            return "[commune] no message bus is mounted — work not started"
        try:
            box = bus.account(self._commune_account(commune))
            room = box.room_at(record.room)
            room.add(self._work_account(commune, short), alias=short)
        except Exception as error:
            claim.release()
            return f"[commune] could not join the commune room: {error}"
        record.works_remaining -= 1
        self.save_record(record)
        entry = WorkEntry(
            commune=commune, short=short, emanation=emanation, path=str(target), task=text,
        )
        self._works[emanation] = entry
        self._work_claims[emanation] = claim
        info = self.meta.new_info(
            emanation, description=f"work {short} of commune {commune}: {_one_line(text, 80)}",
        )
        loop = CommuneWorkLoop(
            info=info, commune=commune, short=short, path=target, task=text,
            project_home=self._ctx.project_home, ghost_home=self._ctx.ghost_home,
            config=self._config, fork_anchor=fork_anchor, claim_handle=claim,
        )
        entry.loop_id = loop.id
        try:
            await self.add(loop)
        except Exception as error:
            claim.release()
            self._work_claims.pop(emanation, None)
            record.works_remaining += 1
            self.save_record(record)
            self._works.pop(emanation, None)
            self._remove_work_view(entry)
            return f"[commune] could not start work `{short}`: {error}"
        self._send_system(
            record, f"work {short} started on {target}: {_one_line(text, 120)}", _SYSTEM_WORK,
        )
        return (
            f"[commune] work `{short}` started — `{emanation}`, dir `{target}`, "
            f"works left {record.works_remaining}"
        )

    def _work_short(self, commune: str, record: CommuneRecord, raw: str) -> str:
        subs = record.children_list()
        existing = {
            entry.short for entry in self._works.values()
            if entry.commune == commune and not entry.retired
        }
        text = (raw or "").strip()
        if text:
            if not any(character.isalnum() for character in text):
                raise ValueError(f"work name {raw!r} does not yield a usable name")
            value = slug(text, _WORK_NAME_LIMIT).lower()
            if not value or value.startswith(".") or value in {".", ".."}:
                raise ValueError(f"work name {raw!r} does not yield a usable name")
            if value in subs:
                raise ValueError(f"`{value}` is a sub-commune name, not a work name")
            if value in existing:
                raise ValueError(f"work `{value}` already exists — retire it first")
            return value
        counter = self._work_counters.get(commune, 0)
        while True:
            counter += 1
            candidate = f"w{counter}"
            if candidate not in existing and candidate not in subs:
                self._work_counters[commune] = counter
                return candidate

    async def _stop_work(self, emanation: str, reason: str) -> str | None:
        entry = self._works.get(emanation)
        if entry is None:
            return None
        # Suppress the loop's own "stopped" ledger line: the caller writes the one line it means.
        entry.finish_posted = True
        task = self._loop_tasks.get(emanation)
        receipt: str
        try:
            if self._live_loop(emanation) is not None:
                receipt = await super().stop(emanation, reason)
            else:
                receipt = f"{self.meta.kind()}/{emanation} is not running"
        except Exception as error:
            return f"[commune] {self.meta.kind()}/{emanation}: {error}"
        if task is not None and not task.done():
            # stop() abandoned the task after its grace: keep the claim, slot and room view
            # until the task's own late _forget runs (never release a still-running writer).
            return receipt
        entry.retired = True
        self._release_work_slot(emanation)
        self._release_work_claim(emanation)
        self._remove_work_view(entry)
        self._works.pop(emanation, None)
        return receipt

    def _release_work_claim(self, emanation: str) -> None:
        claim = self._work_claims.pop(emanation, None)
        if claim is not None:
            claim.release()

    async def retire_work(self, commune: str, short: str) -> str:
        entry = next(
            (
                item for item in self._works.values()
                if item.commune == commune and item.short == short
            ),
            None,
        )
        if entry is None:
            return f"[commune] no work `{short}` under `{commune}`"
        receipt = await self._stop_work(entry.emanation, f"work `{short}` retired")
        if entry.emanation in self._works:
            return f"[commune] work `{short}` not retired yet: {receipt}"
        record = self._records.get(commune)
        if record is not None:
            self._send_system(record, f"work {short} retired", _SYSTEM_WORK)
        return f"[commune] work `{short}` retired"

    async def retire_from_commune(self, commune: str, spec: str) -> str:
        record = self._records.get(commune)
        if record is None:
            return f"[commune] no commune `{commune}`"
        text = (spec or "").strip()
        if not text:
            return "[commune] retire needs a name (a work, a sub-commune, a list, or `*`)"
        if text == "*":
            entries = [
                item for item in self._works.values()
                if item.commune == commune and not item.retired
            ]
            if not entries:
                return "[commune] no works to retire"
            parts = [await self.retire_work(commune, item.short) for item in entries]
            return "; ".join(parts)
        parts: list[str] = []
        for token in [token for token in re.split(r"[,\s]+", text) if token]:
            value = token.strip()
            prefix = ""
            if value.startswith("commune/"):
                prefix, value = "commune", value[len("commune/"):]
            elif value.startswith("commune:"):
                prefix, value = "commune", value[len("commune:"):]
            elif value.startswith("work:"):
                prefix, value = "work", value[len("work:"):]
            elif value.startswith("emanation/"):
                value = value[len("emanation/"):]
                if value.startswith("commune/"):
                    value = value[len("commune/"):]
            if prefix in ("", "commune") and value in record.children_list():
                parts.append(await self.retire_commune(value))
                continue
            if prefix in ("", "work"):
                entry = next(
                    (
                        item for item in self._works.values()
                        if item.commune == commune and not item.retired
                        and (item.short == value or item.emanation == value)
                    ),
                    None,
                )
                if entry is not None:
                    parts.append(await self.retire_work(commune, entry.short))
                    continue
            parts.append(f"[commune] no work or sub-commune `{value}` under `{commune}`")
        return "; ".join(parts)

    async def retire_commune(self, name: str) -> str:
        record = self._records.get(name)
        if record is None:
            return f"[commune] no commune `{name}`"
        for child in record.children_list():
            with contextlib.suppress(Exception):
                await self.retire_commune(child)
        for emanation, entry in list(self._works.items()):
            if entry.commune == name and not entry.retired:
                with contextlib.suppress(Exception):
                    await self._stop_work(emanation, "commune retired")
        try:
            if self._live_loop(name) is not None:
                await super().stop(name, "commune retired")
        except Exception:
            self._logger.debug("commune %s: stopping its loop failed", name, exc_info=True)
        claim = self._claims.pop(name, None)
        if claim is not None:
            claim.release()
        owner = self._mementos.get(COMMUNE_OWNER, or_create=True)
        try:
            await owner.async_archive_branch(name)
        except Exception as error:
            self._logger.warning("commune %s: archiving the branch failed: %s", name, error)
        parent = record.parent
        self._records.pop(name, None)
        self._record_dirs.pop(name, None)
        dead = [em for em, entry in self._works.items() if entry.commune == name]
        for emanation in dead:
            entry = self._works.pop(emanation)
            self._release_work_claim(emanation)
            self._remove_work_view(entry)
        returned = record.works_remaining + 1  # its quota plus the node's own slot
        if parent:
            parent_record = self._records.get(parent)
            if parent_record is not None:
                children = [c for c in parent_record.children_list() if c != name]
                parent_record.children = ",".join(children)
                parent_record.works_remaining += returned
                self.save_record(parent_record)
        tail = f" (returned {returned} slot(s) to `{parent}`)" if parent else ""
        return f"[commune] commune `{name}` retired{tail}"

    # ── stop / stop_all overrides (recursive) ────────────────────────────────

    async def stop(self, name: str, reason: str = "") -> str:
        if name in self._works:
            receipt = await self._stop_work(name, reason)
            if receipt is not None:
                return receipt
        record = self._records.get(name)
        if record is not None:
            for child in record.children_list():
                with contextlib.suppress(Exception):
                    await self.stop(child, reason)
            for emanation, entry in list(self._works.items()):
                if entry.commune == name and not entry.retired and self._live_loop(emanation):
                    with contextlib.suppress(Exception):
                        await self._stop_work(emanation, reason)
        return await super().stop(name, reason)

    async def stop_all(self, reason: str = "") -> str:
        return await super().stop_all(reason)

    # ── the pointer surface ──────────────────────────────────────────────────

    def _commune_state(self, name: str) -> str:
        if name in self._pending_loops:
            return "queued"
        loop = self._running_loops.get(name)
        if isinstance(loop, CommuneLoop):
            return loop.state_notice() or "running"
        return "idle"

    def brief(self) -> str:
        """Top-level communes and the newest few — from the in-memory records only."""
        names = [
            record.name for record in sorted(
                (r for r in self._records.values() if not r.parent),
                key=lambda record: (record.created, record.name),
            )
        ]
        clause = catalog_brief(names, "commune")
        return " · ".join(part for part in (self.live_brief(), clause) if part)

    async def describe_communes(self, limit: int = 12) -> str:
        rows = sorted(
            (record for record in self._records.values() if not record.parent),
            key=lambda record: (record.created, record.name),
        )
        if not rows:
            return (
                "no commune yet — call `create(name, path, description, works=n)` then "
                "`goal(name, goal)`"
            )
        if limit and limit > 0 and len(rows) > limit:
            rows = rows[-limit:]
        lines = [f"communes (owner `{COMMUNE_OWNER}`) — {len(self._records)} record(s):"]
        for record in rows:
            state = self._commune_state(record.name)
            children = record.children_list()
            live_works = [
                e for e in self._works.values()
                if e.commune == record.name and not e.retired
                and self._live_loop(e.emanation) is not None
            ]
            parts = [f"  {state}  commune/{record.name} · {record.description}"]
            parts.append(f" · dir {record.path}")
            if record.room:
                parts.append(f" · room {record.room}")
            parts.append(f" · goal {record.goal_status or 'none'}")
            if record.goal:
                parts.append(f" ({_one_line(record.goal, 100)})")
            if children:
                parts.append(f" · {len(children)} sub-commune(s): {', '.join(children)}")
            parts.append(f" · works {len(live_works)} live, {record.works_remaining} slot(s) left")
            lines.append("".join(parts))
        return "\n".join(lines)

    # ── the channel ──────────────────────────────────────────────────────────

    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        async def _notices() -> dict[str, str | None]:
            """Only top-level communes (owner = ego) ride the ego's notice; children do not."""
            notices: dict[str, str | None] = {}
            for name in sorted(self._records):
                record = self._records[name]
                if record.parent:
                    continue
                state = self._commune_state(name)
                children = record.children_list()
                live_works = sum(
                    1 for e in self._works.values()
                    if e.commune == name and not e.retired
                    and self._live_loop(e.emanation) is not None
                )
                text = f"commune/{name}: {record.description} · {state} · goal {record.goal_status or 'none'}"
                if children:
                    text += f" · {len(children)} sub-commune(s)"
                if live_works:
                    text += f" · {live_works} work(s)"
                text += f" · works left {record.works_remaining}"
                notices[name] = text
            return notices

        channel.build.named_notices(_notices)

        @channel.build.command(always_observe=True)
        async def create(name: str, path: str, description: str, works: int = 0) -> str:
            """Create a directory-governing commune on an existing directory.

            A commune is the large tier: it offloads a goal to a directory-scoped body that
            maintains the directory's environment and can delegate repetitive domain tasks as
            leaf works or sub-communes. It does not run by itself — call `goal(name, text__)`
            to assign its next goal. The directory must already exist (never auto-created); the
            commune holds it under a long-lived workspace claim and attaches its dsh workspace.
            `works` is its shared work-slot budget (0 = the kind default): a work consumes one
            slot, retiring frees it; a sub-commune costs one slot for itself plus its own
            `works` quota, carved out of the parent's remaining budget.

            :param name: the commune's name; spaces become dashes.
            :param path: the existing directory it governs (relative to the project home or
                absolute; never the project home itself).
            :param description: one line on what this commune is for.
            :param works: work-slot budget (0 = default).
            """
            return await self.create_commune(name, path, description, works=works)

        @channel.build.command(always_observe=True)
        async def goal(name: str, text__: str, anchor: str | None = None) -> str:
            """Assign a goal to a commune and start its run.

            One goal at a time: a commune already running a goal refuses (wait for it or stop
            it). The run ends only when the commune sets its goal `done` or `failed` through its
            commune channel; the goal becoming terminal returns one compressed `commune_goal`
            output (status / summary / coord) to you.

            The run opens from facts: by default a fresh session with no conversation
            context (memory, ground, memento and messagebox are kept), so the commune reads
            its directory and its line instead of inheriting your current context. Pass
            `anchor` (`owner/coord`) only when the goal's understanding lives in a memento
            anchor — your own edge, or another line's commit; it forks that conversation.

            :param name: the commune's name, as `create` named it.
            :param text__: the goal — what this run must accomplish.
            :param anchor: optional fork anchor `owner/coord`; empty/omitted = fresh session.
            """
            return await self.assign_goal(name, text__, anchor=anchor)

        @channel.build.command(always_observe=True)
        async def retire(name: str) -> str:
            """Retire a commune recursively — its works, sub-communes, claim and branch.

            Stops every live run in the tree, removes the work views from rooms, releases the
            directory claim, archives the commune branches and returns a sub-commune's unused
            slots to its parent. The directory and its files stay untouched.

            :param name: the commune's name.
            """
            record = self.require_record(name)
            if record is not None and record.parent:
                return (
                    f"[commune] `{name}` is a sub-commune of `{record.parent}` — retire it "
                    "through its parent commune"
                )
            return await self.retire_commune(name)

        @channel.build.command(always_observe=True)
        async def meta(limit: int = 12) -> str:
            """List top-level communes — the pull-only pointer surface.

            One row per top-level commune: state, directory, room, goal status, child-commune
            count, live works and remaining slots. The notice carries only a one-line index;
            call `meta` for details and to find the directory.

            :param limit: at most how many newest communes to list.
            """
            return await self.describe_communes(limit)

        return channel


# ── the declaration ──────────────────────────────────────────────────────────


class CommuneEmanation(EmanationMeta):
    """A directory-governing emanation for large planned and parallel work, driven by goals."""

    default_child: bool = Field(
        default=True,
        description=(
            "Load this kind at boot and keep its channel in the default child set. A kind "
            "without it is listed in the notice until `load`."
        ),
    )
    description: str = Field(
        default=(
            "A directory-governing emanation for large planned and parallel work — created on "
            "an existing directory, driven by one goal at a time; it maintains the directory's "
            "environment and delegates repetitive work as leaf works or sub-communes under a "
            "shared tree budget."
        ),
        description="Why/when the ego should use this kind.",
    )
    ego_instruction: str = Field(
        default=(
            "## Commune (directory-governing, goal-driven — the large tier)\n"
            "\n"
            "`create(name, path, description, works=n)` registers a commune on an existing "
            "directory; `goal(name, text__, anchor=...)` assigns its next goal and starts a run "
            "(one goal at a time; a busy commune refuses). A goal opens from facts by default: "
            "a fresh session (memory, ground and line kept) rather than a fork of your current "
            "context — pass `anchor` (`owner/coord`) only when the goal's understanding lives "
            "in a memento anchor. A commune does not run by itself: the run ends "
            "only when the commune sets its goal `done`/`failed` through its commune channel, and "
            "you then receive one compressed `commune_goal` output (status / summary / coord). "
            "`retire(name)` recursively retires its works and sub-communes, releases the "
            "directory claim and archives its line. `meta(limit=12)` is the pull-only pointer "
            "surface.\n"
            "\n"
            "You see only the top-level communes you created (goal state + child-commune "
            "count); their works and sub-communes never enter your notice, and you hold no view "
            "of the commune rooms — read the owner `commune` memento line when you need "
            "details. The commune's body carries a `commune` control channel: the goal notice + `goal`, `wait`, `work`, `commune`, "
            "`sub_goal`, `retire` and `commit`; it delegates repetitive domain tasks as leaf "
            "works (`commune/<commune>-work-<name>`, commits with op `work(<name>)` on the "
            "commune branch) and carves out sub-communes on subdirectories. The `works` budget "
            "is shared down the tree.\n"
            "\n"
            "`works` counts concurrent slots: a work consumes one slot and freeing it on retire; "
            "a sub-commune costs one node slot plus its quota, carved out of the parent's "
            "remaining budget (so the tree is bounded by the root's works). A restart does not "
            "resume a running goal: non-terminal goals become failed, works do not survive, "
            "and the directory plus the line are the continuity.\n"
            "\n"
            "Use a commune only when the work is large and parallel enough that one context "
            "cannot carry it (repetitive domain tasks, predictable results) — linear work stays "
            "with you. Fact-surface work that needs no shared prefix belongs to agents, not "
            "emanations."
        ),
        description="How to use this kind's channel.",
    )

    def factory(self, container) -> CommuneModule:
        from ghoshell_moss.contracts.logger import get_moss_logger
        from ghoshell_moss.ghosts.dolores._ego import EgoState
        from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

        store = container.force_fetch(DoloresConfigStore)
        arbiter = container.get(WorkspaceArbiter)
        if arbiter is None:
            arbiter = WorkspaceArbiter()
        return CommuneModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
            mementos=container.force_fetch(DoloresMementoManager),
            arbiter=arbiter,
            config=store.get_or_create(CommuneConfig()),
            ego_state=container.get(EgoState),
            container=container,
            logger=get_moss_logger(),
        )


commune = CommuneEmanation()
