"""Work — a task-centred emanation with a line, a room, and claimed workspace.

Explorer is organised by *topic* (a research line with a desk); work is organised by *task*.
The difference is where the identity lives and what the ego can pre-arrange:

- **a task** — one long-lived memento branch in the ``work`` owner. Its truth is a ``Task.md``
  file in the branch directory (YAML frontmatter + the announcement body), not branch metadata:
  name, description, room, workspace, verification, anchor, work name, created, status.
  Anyone reading the branch later can recover the whole task from that one file.
- **a room** — ``ghost/<ghost>:task-<task>``, owned by the ego account; the task's ``content``
  is the room's announcement. The room outlives single runs, so an unfinished task keeps one
  shared message surface across restarts.
- **a workspace** — claimed at ``enter`` time through the process-wide :class:`WorkspaceArbiter`
  under the emanation's address; overlapping write roots raise before a run is created.
- **a work run** — one emanation instance (``work/<name>``) executing one task: it reads the
  whole project, writes only the claimed workspace, commits anchors on the task's line (titles
  signed ``by emanation/work/<name>``), and leaves any uncommitted span as a final commit when
  it ends. Git commits belong to the ego.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType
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
    AbsEmanationModule,
    EmanationInfo,
    EmanationLoop,
    EmanationLoopState,
    EmanationMeta,
    EmanationModule,
    EmanationOutput,
    EmanationSession,
    settle_session,
)
from ghoshell_moss.ghosts.dolores.emanation.scope import normalize_scope, slug
from ghoshell_moss.ghosts.dolores.emanation.task import EmanationTasks, PROMPT_CACHE_TTL_SECONDS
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
    "ARCHIVED_STATUS",
    "TaskDoc",
    "TASK_FILE",
    "WORK_OWNER",
    "WorkConfig",
    "WorkEmanation",
    "WorkLoop",
    "WorkModule",
    "task_name",
]

WORK_OWNER = "work"
"""Memento owner of every task line. The task's name is the branch name."""

TASK_FILE = "Task.md"
"""The task's durable definition — YAML frontmatter plus the announcement body."""

ARCHIVED_STATUS = "archived"
"""The one special status value: setting it retires the task and archives its branch."""

_ROOM_PREFIX = "task-"
_TASK_NAME_LIMIT = 48
_TITLE_LIMIT = 120

_READ_ROUTE = "/moss-api/ghost/dolores/read"
_PARK_PROBE = 5.0

_GROUND_TEXT = """# Work workspace

This is the workspace claimed by one work task — the only tree this run may write.

- Short-lived notes and probes may live here; they are yours for this run.
- Material that should outlive the run belongs on the task's memento line (commit) or on this
  workspace's own files — the next run enters the same workspace.
"""


class _Inbox(NamedTuple):
    """What a message-box wake pulled out of the loop's inbox, plus other hinted rooms."""

    messages: list[Message]
    others: list[str]
    hint: Message | None = None


def task_name(task: str) -> str:
    """The task's address half — a slug safe as a branch name and a room-name suffix."""
    text = (task or "").strip()
    if not text:
        raise ValueError("task name must not be empty")
    if not any(character.isalnum() for character in text):
        raise ValueError(f"task {task!r} does not yield a usable name")
    name = slug(text, _TASK_NAME_LIMIT).lower()
    if not name or name in {".", ".."} or name.startswith("."):
        raise ValueError(f"task {task!r} does not yield a usable name")
    return name


def work_room_name(task: str) -> str:
    """The task room's name under the ego's account: ``task-<task>``."""
    return f"{_ROOM_PREFIX}{task}"


# ── Task.md ──────────────────────────────────────────────────────────────────


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


@dataclass
class TaskDoc:
    """The task definition kept in ``Task.md`` — the single source of truth for a task."""

    name: str
    description: str = ""
    room: str = ""
    workspace: str = ""
    verification: str = ""
    anchor: str = ""
    work: str = ""
    created: str = ""
    status: str = ""
    content: str = field(default="", repr=False)

    def to_frontmatter(self) -> dict[str, str]:
        return {
            "name": self.name,
            "description": self.description,
            "room": self.room,
            "workspace": self.workspace,
            "verification": self.verification,
            "anchor": self.anchor,
            "work": self.work,
            "created": self.created,
            "status": self.status,
        }

    @classmethod
    def from_file(cls, path: str | Path, *, default_name: str = "") -> "TaskDoc | None":
        """Load a Task.md; None when the file is missing or unreadable."""
        file = Path(path)
        if not file.is_file():
            return None
        try:
            import frontmatter

            post = frontmatter.load(str(file))
        except Exception:
            return None
        meta = {str(key): ("" if value is None else str(value)) for key, value in post.metadata.items()}
        return cls(
            name=meta.get("name") or default_name,
            description=_one_line(meta.get("description", "")),
            room=meta.get("room", ""),
            workspace=meta.get("workspace", ""),
            verification=_one_line(meta.get("verification", "")),
            anchor=meta.get("anchor", ""),
            work=meta.get("work", ""),
            created=meta.get("created", ""),
            status=_one_line(meta.get("status", "")),
            content=post.content,
        )

    def save(self, path: str | Path) -> None:
        import frontmatter

        post = frontmatter.Post(self.content, **self.to_frontmatter())
        Path(path).write_text(frontmatter.dumps(post), encoding="utf-8")


# ── config ───────────────────────────────────────────────────────────────────


class WorkConfig(ConfigType):
    """The work kind's defaults — session-level knobs the kind itself chooses."""

    idle_timeout: float = Field(
        default=300.0,
        description="The default TTL: how long a waiting work run stays parked for the next message.",
    )
    turn_timeout: float | None = Field(
        default=None,
        description="Safety bound for one turn; None = the transport's own default.",
    )
    compact_after_turns: int | None = Field(
        default=40,
        description="Turn-budget fallback for compaction; None disables the automatic trigger.",
    )
    compact_notice: str = Field(
        default="",
        description="The text that replaces a compacted surface; empty uses the session's own.",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "work"


# ── the loop ─────────────────────────────────────────────────────────────────


class WorkLoop(EmanationLoop):
    """One work run: one task, one claimed workspace, and a session that waits, works, ends."""

    def __init__(
            self,
            *,
            info: EmanationInfo,
            task: str,
            workspace: Path,
            project_home: Path,
            ghost_home: Path | None = None,
            config: WorkConfig | None = None,
            anchor_spec: str | None = None,
            claim: WorkspaceClaim | None = None,
            ttl: float | None = None,
            warm_interval: float = PROMPT_CACHE_TTL_SECONDS,
    ) -> None:
        self._info = info
        self._task = task
        self._workspace = Path(workspace)
        self._project_home = Path(project_home)
        self._ghost_home = Path(ghost_home) if ghost_home is not None else None
        self._config = config or WorkConfig()
        self._ttl = float(self._config.idle_timeout if ttl is None else ttl)
        if self._ttl <= 0:
            raise ValueError("work: ttl must be positive")
        self._warm_interval = float(warm_interval)
        self._park_deadline: float | None = None
        self._tasks: EmanationTasks | None = None
        self._anchor_spec = anchor_spec
        self._claim = claim
        self._run_id = f"{info.unique_name}#{uuid.uuid4().hex[:8]}"
        self._logger = logging.getLogger("moss.emanation.work")
        self._session: EmanationSession | None = None
        self._closed = False
        self._parked = False
        self._turn_number: int | None = None
        self._committed_turn = 0
        self._commits = 0
        self._fork_anchor: DshSessionAnchor | None = None
        self._answer_coord = ""
        self._last_message: str = ""
        self._total = 0
        self._latest = ""

    # ── identity ─────────────────────────────────────────────────────────────

    @property
    def id(self) -> str:
        return self._run_id

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def task(self) -> str:
        return self._task

    @property
    def workspace(self) -> Path:
        return self._workspace

    @property
    def parked(self) -> bool:
        return self._parked

    @property
    def ttl(self) -> float:
        """The wait TTL in seconds — public-internal: the channel notice and tests read it."""
        return self._ttl

    def running_session(self) -> EmanationSession | None:
        """Public-internal: the live transport while this run holds it open, else None."""
        return self._session

    def set_ttl(self, ttl: float) -> None:
        """Set the wait TTL (seconds); when already parked, the current deadline moves with it."""
        value = float(ttl)
        if value <= 0:
            raise ValueError("work: ttl must be positive")
        self._ttl = value
        if self._parked:
            self._park_deadline = time.monotonic() + value

    def state_notice(self) -> str:
        if self._closed:
            return ""
        return "waiting" if self._parked else "running"

    @property
    def session(self) -> EmanationSession:
        if self._session is None:
            raise AttributeError(f"{self.unique_name} has no open session")
        return self._session

    def validate_against(self, module: EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")
        if not isinstance(module, WorkModule):
            raise TypeError("a work loop runs only in a work module")

    def _signed(self, title: str) -> str:
        """Append the run identity to every commit title: ``by emanation/work/<name>``."""
        suffix = f" by emanation/work/{self._info.name}"
        head = (title or "").strip()
        room = max(1, _TITLE_LIMIT - len(suffix))
        return (head[:room].rstrip() or "session") + suffix

    # ── the run ──────────────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, WorkModule):
            raise TypeError("a work loop runs only in a work module")
        self._workspace.mkdir(parents=True, exist_ok=True)
        control = await self._open_task(module)
        anchor = await self._resolve_anchor(control, anchor, logger=module.logger)
        self._fork_anchor = anchor
        channels = self._channels(module, control)
        memento_face: list[Message] = []

        async def _refresh_memento_face() -> None:
            face = await control.aview()
            memento_face[:] = [face] if face is not None else []

        await _refresh_memento_face()
        session = await module.new_emanation_session(
            name=self._info.name,
            description=(
                f"work for {self._task} — line {self._task}, {self._total} commit(s), "
                f"workspace {self._workspace}"
            ),
            reminder=self._reminder_paragraphs(),
            anchor=anchor,
            writable=self._workspace,
            main_commands=self._main_commands(control, output),
            channels=channels,
            epoch_context={
                "work_motive": self._motive_messages,
                "memento": lambda: list(memento_face),
            },
            epoch_refreshers=[_refresh_memento_face],
            turn_timeout=self._config.turn_timeout,
            compact_after_turns=self._config.compact_after_turns,
            compact_notice=self._config.compact_notice,
        )
        self._session = session
        connection = getattr(module, "connection", None)
        if connection is not None and self._tasks is None:
            self._tasks = EmanationTasks(connection, logger=self._logger)
        try:
            async with session:
                try:
                    await self._rebuild_commit(control, output)
                    while True:
                        output(self.new_output(EmanationLoopState.idled, self._park_text()))
                        self._parked = True
                        try:
                            payload = await self._park(session)
                        finally:
                            self._parked = False
                        if payload is None:
                            return
                        await self._run_turn(session, payload)
                finally:
                    try:
                        await self._final_commit(control, output)
                    except Exception:
                        self._logger.warning(
                            "work: final commit failed for %s", self.unique_name, exc_info=True,
                        )
                    await self._settle(session)
        finally:
            self._closed = True
            self._session = None
            if self._claim is not None:
                self._claim.release()

    async def _park(self, session: EmanationSession) -> _Inbox | Message | None:
        drained = self._drain_inbox(session)
        if drained is not None and (drained.messages or drained.others):
            return drained
        hint: asyncio.Future | None = None
        now = time.monotonic()
        self._park_deadline = now + self._ttl
        next_warm = now + self._warm_interval if self._warm_interval > 0 else float("inf")
        try:
            while True:
                now = time.monotonic()
                remaining = (self._park_deadline or now) - now
                if remaining <= 0:
                    return None
                if now >= next_warm:
                    # The provider's prefix cache is about to go cold: one ping keeps the next
                    # real turn on the same warm family. A ping is not activity — no reset.
                    await self._warm(session)
                    next_warm = time.monotonic() + self._warm_interval
                    continue
                timeout = min(_PARK_PROBE, remaining, max(0.0, next_warm - now))
                if hint is None or hint.done():
                    hint = asyncio.ensure_future(
                        session.wait_messagebox_hint(timeout)
                    )
                await asyncio.wait({hint}, timeout=timeout)
                if hint.done():
                    message = hint.result()
                    hint = None
                    if message is not None:
                        drained = self._drain_inbox(session)
                        if drained is None:
                            return message
                        if drained.messages or drained.others:
                            return drained._replace(hint=message)
                if await session.is_busy():
                    now = time.monotonic()
                    self._park_deadline = now + self._ttl
                    if self._warm_interval > 0:
                        next_warm = now + self._warm_interval
        finally:
            self._park_deadline = None
            if hint is not None and not hint.done():
                hint.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await hint

    async def _warm(self, session: EmanationSession) -> None:
        """One off-record ping over the provider's prefix-cache window; failures are logged."""
        if self._tasks is None:
            return
        try:
            anchor = await session.to_anchor()
            await self._tasks.ping(anchor)
        except Exception:
            self._logger.info(
                "work: warm ping failed for %s", self.unique_name, exc_info=True,
            )

    @staticmethod
    def _drain_inbox(session: EmanationSession) -> _Inbox | None:
        reader = getattr(session, "read_inbox", None)
        if not callable(reader):
            return None
        try:
            messages, others = reader()
        except Exception:
            return None
        return _Inbox(messages=list(messages), others=list(others))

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
        if drained.messages:
            self._last_message = drained.messages[-1].body or ""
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

    async def _run_turn(self, session: EmanationSession, payload: _Inbox | Message) -> None:
        from ghoshell_moss.ghosts.dolores.emanation.session import EmanationForeignTurnError

        self._last_message = ""
        inputs = self._turn_inputs(payload)
        if not inputs:
            return
        await session.inject(inputs)
        try:
            result: DshRunResult = await session.steer([self._wake_message()])
        except EmanationForeignTurnError:
            self._logger.info(
                "work %s: a foreign turn ended; going back to wait", self.unique_name,
            )
            return
        self._turn_number = result.turn

    def _wake_message(self) -> Message:
        return Message.new(tag="work_wake").with_content(
            "A message-box update — new messages are in the inputs above."
        )

    async def _settle(self, session: EmanationSession) -> None:
        await settle_session(session, label=f"work for {self._task}")

    def _line_commits(self) -> int:
        return self._total + self._commits

    # ── the task line ────────────────────────────────────────────────────────

    async def _open_task(self, module: "WorkModule") -> MementoControl:
        control = module.mementos.control(
            WORK_OWNER,
            self._task,
            or_create=True,
            read=self._read_commit(module.connection),
            logger=module.logger,
        )
        self._total, self._latest = await control.branch_stats()
        return control

    async def _resolve_anchor(
            self,
            control: MementoControl,
            dispatch_anchor: DshSessionAnchor | None,
            *,
            logger: logging.Logger | None = None,
    ) -> DshSessionAnchor | None:
        """Three-valued anchor: owner/coord, "" (fresh session), or omitted (ego edge)."""
        log = logger or logging.getLogger(__name__)
        spec = self._anchor_spec
        if spec is None:
            return dispatch_anchor
        if spec == "":
            return None
        try:
            view = await control.resolve_anchor(spec)
        except FileNotFoundError:
            view = None
        if view is None:
            log.warning(
                "work %s: anchor %r does not resolve — falling back to the ego edge",
                self.unique_name, spec,
            )
            return dispatch_anchor
        anchor = CommitAnchor.of(view)
        if anchor is None:
            log.warning(
                "work %s: anchor %r carries no session anchor — falling back to the ego edge",
                self.unique_name, spec,
            )
            return dispatch_anchor
        return anchor.session_anchor()

    def _act_attributes(self, *, coord: str = "") -> dict[str, str]:
        attributes = {
            "owner": WORK_OWNER,
            "task": self._task,
            "workspace": str(self._workspace),
            "commits": str(self._line_commits()),
            "work": self._info.name,
        }
        if coord:
            attributes["coord"] = coord
        return attributes

    async def _coord(self, control: MementoControl, ref) -> str:
        index = await control.branch_index()
        return f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"

    async def _cut_ref(self) -> DshSessionRef | None:
        session = self._session
        if session is None:
            return None
        anchor = await session.to_anchor()
        end_turn = anchor.turn if anchor.turn is not None else self._turn_number
        if end_turn is None or end_turn <= self._committed_turn:
            return None
        return DshSessionRef(
            session_id=anchor.session_id,
            start_turn=self._committed_turn,
            end_turn=end_turn,
            end_seq=anchor.seq,
        )

    def _trace_metadata(self) -> dict[str, Any]:
        return {
            "emanation": {
                "kind": self._info.kind,
                "name": self._info.name,
                "target": str(self._workspace),
            },
            "task": self._task,
            "commits": self._line_commits(),
        }

    @staticmethod
    def _read_commit(connection: DshConnection) -> Callable[[Any], Awaitable[str]]:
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

    async def record_commit(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
            title: str,
            body: str = "",
    ) -> str:
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return "[work] commit needs a title"
        ref = await self._cut_ref()
        if ref is None:
            return "[work] commit skipped: no new span since the last record"
        signed = self._signed(title)
        note = f"{signed}\n\n{body.strip()}" if body.strip() else signed
        written = await control.commit(
            note, op="work", anchor=ref, metadata=self._trace_metadata(),
        )
        if written is None:
            return "[work] commit skipped: the line refused the write"
        self._committed_turn = ref.end_turn
        self._commits += 1
        coord = await self._coord(control, written)
        self._answer_coord = coord
        output(self.new_output(
            EmanationLoopState.progress,
            Message.new(tag="work_committed", attributes=self._act_attributes(coord=coord))
            .with_messages(
                Message.new(tag="title").with_content(title),
                *([Message.new(tag="body").with_content(body)] if body else []),
                Message.new(tag="coord").with_content(coord),
            ),
        ))
        return f"[work] committed at `{coord}`"

    async def _rebuild_commit(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        session = self._session
        session_id = (session.session_id if session is not None else None) or ""
        anchor = self._fork_ref()
        if anchor is None:
            return
        signed = self._signed(f"session rebuilt — {self._task}")
        body = (
            f"a new work session `{session_id}` opened on task `{self._task}`"
            if session_id else
            f"a new work session opened on task `{self._task}`"
        )
        ref = await control.commit(
            f"{signed}\n\n{body}", op="rebuild", anchor=anchor,
            metadata=self._trace_metadata(),
        )
        if ref is None:
            return
        self._commits += 1
        coord = await self._coord(control, ref)
        self._answer_coord = coord
        output(self.new_output(
            EmanationLoopState.progress,
            Message.new(tag="work_rebuilt", attributes=self._act_attributes(coord=coord))
            .with_content(f"session rebuilt at `{coord}`"),
        ))

    def _fork_ref(self) -> DshSessionRef | None:
        anchor = self._fork_anchor
        if anchor is not None:
            turn = anchor.turn
            if turn:
                return DshSessionRef(
                    session_id=anchor.session_id,
                    start_turn=max(turn - 1, 0),
                    end_turn=turn,
                    end_seq=anchor.seq,
                )
        session = self._session
        session_id = session.session_id if session is not None else None
        if session_id:
            return DshSessionRef(session_id=session_id, start_turn=0, end_turn=0)
        return None

    async def _final_commit(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        ref = await self._cut_ref()
        if ref is None:
            return
        lines = (self._last_message or "").splitlines()
        title = ""
        for line in lines:
            cleaned = line.strip().lstrip("#").strip()
            if cleaned:
                title = cleaned
                break
        title = title or "session end"
        signed = self._signed(title)
        body = self._last_message.strip()
        note = f"{signed}\n\n{body}" if body and body != title else signed
        written = await control.commit(
            note, op="work", anchor=ref, metadata=self._trace_metadata(),
        )
        if written is None:
            return
        self._committed_turn = ref.end_turn
        self._commits += 1
        coord = await self._coord(control, written)
        self._answer_coord = coord
        output(self.new_output(
            EmanationLoopState.progress,
            Message.new(tag="work_committed", attributes=self._act_attributes(coord=coord))
            .with_messages(
                Message.new(tag="title").with_content(title),
                Message.new(tag="coord").with_content(coord),
            ),
        ))

    # ── channels ─────────────────────────────────────────────────────────────

    def _channels(self, module: "WorkModule", control: MementoControl) -> list[Channel]:
        channels: list[Channel] = []
        workspace = self._workspace.resolve()
        project = self._project_home.resolve()
        boundary = project if workspace.is_relative_to(project) else workspace
        from ghoshell_moss.channels.ground_channel import new_ground_channel

        channels.append(new_ground_channel(
            workspace,
            boundary=boundary,
            name="ground",
            description=(
                f"The workspace's cognitive field ({workspace}) — `render` draws the face of "
                "a position under it."
            ),
        ))
        channels.append(control.as_channel(
            cross_owner=True,
            commit=False,
            chat=False,
            branch_admin=False,
            latest_title=True,
            description=(
                f"History of this work task — line `{self._task}` of owner `{WORK_OWNER}`, "
                f"{self._total} commit(s)"
                f"{f', latest {self._latest}' if self._latest else ''}. Read any owner or "
                "branch here; writing this line is the work's `commit` act alone."
            ),
        ))
        return channels

    def _main_commands(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> Callable[[Any], None]:
        def _install(channel: Any) -> None:
            @channel.build.command()
            async def commit(title: str, text__: str = "") -> str:
                """Record this work on the task line — its memento deliverable.

                :param title: one line naming the record.
                :param text__: the record — what was done or found, worth reading later.
                """
                return await self.record_commit(control, output, title, text__)

        return _install

    # ── the words ────────────────────────────────────────────────────────────

    def _motive_messages(self) -> list[Message]:
        committed = f"; last `{self._answer_coord}`" if self._answer_coord else ""
        text = (
            f"task: `{self._task}` (owner `{WORK_OWNER}`), "
            f"{self._line_commits()} commit(s){committed}\n"
            f"work: {self._info.name}\n"
            f"workspace: {self._workspace}"
        )
        return [Message.new(
            tag="work_motive",
            attributes={
                "task": self._task,
                "work": self._info.name,
                "path": str(self._workspace),
                "commits": str(self._line_commits()),
            },
        ).with_content(text)]

    def _reminder_paragraphs(self) -> list[str]:
        body = (
            "Body: the `messagebox` read/send face is visible; `ground` (the workspace's field) "
            "and `memento` (the task line's history channel) are gated — mount one before "
            "using it."
        )
        return [
            (
                f"Task: `{self._task}` (owner `{WORK_OWNER}`); the ego reads it through memento. "
                "The epoch's `<memento>` face carries this task line's recent commits and "
                "folded past; mount the `memento` channel for deeper reads (`read`, `history`). "
                "Earlier runs live on that line and in the workspace, not in this conversation."
            ),
            (
                f"Workspace: `{self._workspace}` — the only tree you may write. Reads reach "
                "the whole project; writes stop at the workspace. Keep material there."
            ),
            body,
            (
                "Messages arrive as `<messagebox_message>` inputs for the loop's inbox, and a "
                "`<messagebox_hint>` names other rooms with unread messages (the task room is "
                "one of them) — read them with the messagebox face. Answer with "
                "`send(room=…)` when a message needs one. Do not poll or sleep to wait: end "
                "the turn with `wait_next` — the loop waits for the next message and wakes you."
            ),
            (
                "`commit(title, text__=…)` records a span on the task line whenever there is a "
                "record to leave — it takes effect immediately and is signed with your work "
                "identity. It is not required every turn: the loop writes one final commit for "
                "any uncommitted span when the run ends. Git commits belong to the ego."
            ),
            (
                "We may receive further messages while this run is waiting. If none comes, the "
                "run ends and this conversation is archived; the task line and the workspace "
                "remain."
            ),
        ]

    def _park_text(self) -> str:
        where = f"; last `{self._answer_coord}`" if self._answer_coord else ""
        return (
            f"[work] waiting on `{self._task}` — {self._line_commits()} commit(s){where}. "
            f"Waiting up to {self._ttl:g}s for the next message; if none comes, "
            "this run ends and its conversation is archived."
        )


# ── the module ───────────────────────────────────────────────────────────────


class WorkModule(AbsEmanationModule[WorkLoop]):
    """The work kind's custody: tasks on disk, rooms, workspace claims, and live runs."""

    def __init__(
            self,
            *,
            meta: EmanationMeta,
            connection: DshConnection,
            context: DoloresContext,
            mementos: DoloresMementoManager,
            arbiter: WorkspaceArbiter,
            config: WorkConfig | None = None,
            container: object | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(
            meta=meta, connection=connection, context=context, logger=logger,
            container=container,
        )
        self._mementos = mementos
        self._arbiter = arbiter
        self._config = config or WorkConfig()
        self._owner_memento = None
        self._claims: dict[str, WorkspaceClaim] = {}

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def _open(self) -> None:
        owner = self._mementos.get(WORK_OWNER, or_create=True)
        await owner.__aenter__()
        self._owner_memento = owner

    async def _close(self) -> None:
        for name in list(self._claims):
            claim = self._claims.pop(name)
            claim.release()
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
    def config(self) -> WorkConfig:
        return self._config

    # ── claim reconciliation ─────────────────────────────────────────────────

    def _reconcile_claims(self) -> None:
        """Release claims whose run is no longer queued or running (e.g. dropped pending)."""
        alive = set(self._running_loops) | set(self._pending_loops)
        for name in list(self._claims):
            if name not in alive:
                claim = self._claims.pop(name)
                claim.release()

    async def tick(self, anchor: DshSessionAnchor) -> int:
        started = await super().tick(anchor)
        self._reconcile_claims()
        return started

    async def stop(self, name: str, reason: str = "") -> str:
        receipt = await super().stop(name, reason)
        self._reconcile_claims()
        return receipt

    async def stop_all(self, reason: str = "") -> str:
        receipt = await super().stop_all(reason)
        self._reconcile_claims()
        return receipt

    def live_for(self, name: str) -> WorkLoop | None:
        """A run with this emanation name — queued or running."""
        for bucket in (self._running_loops, self._pending_loops):
            loop = bucket.get(name)
            if isinstance(loop, WorkLoop):
                return loop
        return None

    # ── Task.md ──────────────────────────────────────────────────────────────

    async def _task_branch(self, branch: str) -> "AioBranch | None":
        memento = self._mementos.get(WORK_OWNER, or_create=True)
        return await memento.aget_branch(branch, archived=False)

    async def _load_task(self, branch: str) -> TaskDoc | None:
        handle = await self._task_branch(branch)
        if handle is None:
            return None
        doc = TaskDoc.from_file(handle.path / TASK_FILE, default_name=branch)
        if doc is not None:
            return doc
        return TaskDoc(
            name=branch,
            description=(handle.meta().description or "").strip(),
        )

    def _save_task(self, doc: TaskDoc, branch_dir: Path) -> Path:
        path = branch_dir / TASK_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(path)
        return path

    # ── message box ──────────────────────────────────────────────────────────

    def _message_bus(self):
        container = self._container
        if container is None:
            return None
        try:
            from ghoshell_moss.core.blueprint.message_bus import MessageBus

            return container.get(MessageBus)
        except Exception:
            return None

    def room_address(self, task: str) -> str:
        return f"ghost/{self._ctx.name}:{work_room_name(task)}"

    def _send_request(self, bus, room_address: str, name: str, text: str) -> str:
        if bus is None:
            return "no message bus is mounted — the request was not sent"
        try:
            account = f"emanation/{self.meta.kind()}/{name}"
            box = bus.account(f"ghost/{self._ctx.name}")
            room = box.room_at(room_address)
            room.add(account)
        except Exception as error:
            return f"could not join the task room: {error}"
        try:
            message = box.send(room_address, text)
        except Exception as error:
            return f"could not send the request: {error}"
        return f"sent #{message.seq} to `{message.room}`"

    # ── the ego's verbs ──────────────────────────────────────────────────────

    async def create_task(
            self,
            task: str,
            description: str,
            content: str = "",
            verification: str = "",
    ) -> str:
        try:
            branch = task_name(task)
        except ValueError as error:
            return f"[work] {error}"
        desc = _one_line(description)
        if not desc:
            return "[work] the description must not be empty"
        bus = self._message_bus()
        if bus is None:
            return "[work] no message bus is mounted — task not created"
        existing = await self._task_branch(branch)
        if existing is not None:
            return f"[work] task `{branch}` already exists — use `enter` or `set_status`"
        control = self.mementos.control(WORK_OWNER, branch, or_create=True, logger=self._logger)
        try:
            handle = await control.ensure_branch(description=desc, metatype="work")
        except Exception as error:
            return f"[work] could not create task `{branch}`: {error}"
        room_address = self.room_address(branch)
        try:
            box = bus.account(f"ghost/{self._ctx.name}")
            room = box.room(work_room_name(branch))
            room.set_description(desc)
            if content.strip():
                room.set_announcement(content.strip())
            room_address = room.address
        except Exception as error:
            return f"[work] task line `{branch}` created, but its room failed: {error}"
        doc = TaskDoc(
            name=branch,
            description=desc,
            room=room_address,
            verification=_one_line(verification),
            created=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            content=content,
        )
        path = self._save_task(doc, handle.path)
        index = await control.branch_index()
        return (
            f"[work] task `{branch}` created — branch #{index if index is not None else '?'}, "
            f"room `{room_address}`, Task.md `{path}`"
        )

    async def enter(
            self,
            name: str,
            task: str,
            request: str = "",
            workspace: str = "",
            anchor: str | None = None,
            ttl: float | None = None,
    ) -> str:
        try:
            run_name = task_name(name)
            branch = task_name(task)
        except ValueError as error:
            return f"[work] {error}"
        direction = (request or "").strip()
        if not direction:
            return "[work] the request must not be empty"
        if ttl is not None and ttl <= 0:
            return "[work] ttl must be positive"
        raw_workspace = (workspace or "").strip()
        if not raw_workspace:
            return "[work] enter needs a workspace — the writable path this work may modify"
        try:
            workspace_path = normalize_scope(raw_workspace, self._ctx.project_home)
        except ValueError as error:
            return f"[work] {error}"
        doc = await self._load_task(branch)
        if doc is None:
            return f"[work] no task `{branch}` — call `create_task(...)` first"
        if self.live_for(run_name) is not None:
            return f"[work] work `{run_name}` is already queued or running"
        if anchor is not None and anchor != "":
            control = self.mementos.control(
                WORK_OWNER, branch, or_create=True, logger=self._logger,
            )
            try:
                view = await control.resolve_anchor(anchor)
            except FileNotFoundError as error:
                return f"[work] anchor `{anchor}` does not resolve: {error}"
            if view is None:
                return f"[work] anchor `{anchor}` does not resolve to a memento commit"
            if CommitAnchor.of(view) is None:
                return f"[work] commit `{anchor}` carries no session anchor"
        stale = self._claims.pop(run_name, None)
        if stale is not None:
            stale.release()
        holder = f"{self.meta.kind()}/{run_name}"
        try:
            claim = self._arbiter.claim(holder, workspace_path)
        except WorkspaceOccupiedError as error:
            return f"[work] {error}"
        workspace_path.mkdir(parents=True, exist_ok=True)
        doc.work = run_name
        doc.workspace = str(workspace_path)
        if anchor is not None and anchor != "" and not doc.anchor:
            doc.anchor = anchor
        handle = await self._task_branch(branch)
        if handle is not None:
            self._save_task(doc, handle.path)
        info = self.meta.new_info(
            run_name,
            description=f"work for {branch}: {doc.description}",
        )
        loop = WorkLoop(
            info=info,
            task=branch,
            workspace=workspace_path,
            project_home=self._ctx.project_home,
            ghost_home=self._ctx.ghost_home,
            config=self._config,
            anchor_spec=anchor,
            claim=claim,
            ttl=ttl,
        )
        try:
            receipt = await self.add(loop)
        except Exception as error:
            claim.release()
            return f"[work] could not start `{run_name}`: {error}"
        self._claims[run_name] = claim
        bus = self._message_bus()
        sent = self._send_request(bus, doc.room or self.room_address(branch), run_name, direction)
        return (
            f"{receipt}; {sent}; task `{branch}`; workspace `{workspace_path}`; "
            f"room `{doc.room or self.room_address(branch)}`"
        )

    async def set_status(self, name: str, status: str) -> str:
        text = _one_line(status)
        if not text:
            return "[work] status must not be empty — an empty status means the task is still open"
        branch: str | None = None
        loop = self.live_for(name)
        if loop is not None:
            branch = loop.task
        else:
            try:
                branch = await self._task_by_work(name)
            except ValueError:
                branch = None
        if branch is None:
            return f"[work] no work or task `{name}`"
        handle = await self._task_branch(branch)
        if handle is None:
            return f"[work] task `{branch}` is not active"
        doc = TaskDoc.from_file(handle.path / TASK_FILE, default_name=branch)
        if doc is None:
            doc = TaskDoc(name=branch, description=(handle.meta().description or "").strip())
        doc.status = text
        path = self._save_task(doc, handle.path)
        stopped_parts: list[str] = []
        live_loops: list[WorkLoop] = []
        for bucket in (self._running_loops, self._pending_loops):
            for candidate in bucket.values():
                if isinstance(candidate, WorkLoop) and candidate.task == branch:
                    live_loops.append(candidate)
        for live in live_loops:
            try:
                stopped_parts.append(await self.stop(live.info.name, f"status set: {text}"))
            except Exception as error:
                stopped_parts.append(f"could not stop `{live.info.name}`: {error}")
        stopped = ("; " + "; ".join(stopped_parts)) if stopped_parts else ""
        archived = ""
        if text.lower() == ARCHIVED_STATUS:
            try:
                memento = self._mementos.get(WORK_OWNER, or_create=True)
                await memento.async_archive_branch(branch)
                archived = "; branch archived"
            except Exception as error:
                archived = f"; archiving the branch failed: {error}"
        return f"[work] task `{branch}` status: {text}{stopped}{archived} (Task.md `{path}`)"

    async def _task_by_work(self, name: str) -> str | None:
        """Find the task whose Task.md records this work name (or whose branch name matches)."""
        memento = self._mementos.get(WORK_OWNER, or_create=True)
        _, rows = await memento.alist_branch_catalog(limit=None)
        normalized: str | None = None
        try:
            normalized = task_name(name)
        except ValueError:
            normalized = None
        for _, ref, active in rows:
            if not active:
                continue
            if normalized is not None and ref.name == normalized:
                return ref.name
            branch = await memento.aget_branch(ref.name)
            if branch is None:
                continue
            doc = TaskDoc.from_file(branch.path / TASK_FILE, default_name=ref.name)
            if doc is not None and doc.work == name:
                return ref.name
        return None

    # ── the pointer surface ──────────────────────────────────────────────────

    async def describe_works(self, limit: int = 12) -> str:
        """The `meta` command's body — one row per unfinished task, no notice cost."""
        memento = self._mementos.get(WORK_OWNER, or_create=True)
        total, rows = await memento.alist_branch_catalog(limit=None)
        if not rows:
            return "no work task yet — call `create_task(task, description, content)` then `enter(...)`"
        rows = rows[-limit:] if limit and limit > 0 else rows
        lines = [f"works (owner `{WORK_OWNER}`) — {total} task(s):"]
        for index, ref, active in rows:
            branch = await memento.aget_branch_by_index(index)
            if branch is None:
                continue
            doc = TaskDoc.from_file(branch.path / TASK_FILE, default_name=ref.name) or TaskDoc(
                name=ref.name, description=ref.description or "",
            )
            live = None
            for bucket in (self._running_loops, self._pending_loops):
                candidate = bucket.get(doc.work) if doc.work else None
                if isinstance(candidate, WorkLoop):
                    live = candidate
            if live is not None:
                state = "waiting" if live.parked else "running"
            elif not active:
                state = "archived"
            elif doc.status:
                state = f"closed: {doc.status}"
            else:
                state = "open"
            commits = await branch.acommits()
            coord = f" · last {index}-{commits[-1].seq}" if commits else ""
            parts = [
                f"  {state}  work/{doc.work or '?'} · task `{ref.name}` #{index}",
            ]
            if doc.description:
                parts.append(f" · {doc.description}")
            if doc.room:
                parts.append(f" · room {doc.room}")
            if doc.workspace:
                parts.append(f" · workspace {doc.workspace}")
            if doc.verification:
                parts.append(f" · verification {doc.verification}")
            if doc.anchor:
                parts.append(f" · anchor {doc.anchor}")
            lines.append("".join(parts) + coord)
        return "\n".join(lines)

    # ── the channel ──────────────────────────────────────────────────────────

    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        async def _notices() -> dict[str, str | None]:
            """Unfinished tasks surface here every wake: name, room, description, verification."""
            memento = self._mementos.get(WORK_OWNER, or_create=True)
            notices: dict[str, str | None] = {}
            try:
                _, rows = await memento.alist_branch_catalog(limit=None)
            except Exception:
                self._logger.warning("work: listing tasks for the notice failed", exc_info=True)
                return notices
            states = dict(self.loop_states())
            for index, ref, active in rows:
                if not active:
                    continue
                branch = await memento.aget_branch_by_index(index)
                if branch is None:
                    continue
                doc = TaskDoc.from_file(branch.path / TASK_FILE, default_name=ref.name)
                if doc is None:
                    doc = TaskDoc(name=ref.name, description=ref.description or "")
                if doc.status:
                    continue
                text = f"task `{ref.name}`: {doc.description}"
                if doc.room:
                    text += f"; room {doc.room}"
                if doc.verification:
                    text += f"; verification {doc.verification}"
                if doc.work and doc.work in states:
                    text += f" ({states[doc.work]})"
                notices[ref.name] = text
            return notices

        channel.build.named_notices(_notices)

        @channel.build.command()
        async def create_task(
                task: str,
                description: str,
                text__: str = "",
                verification: str = "",
        ) -> str:
            """Create a work task — its memento line, Task.md, and its room.

            A task is one long-lived work subject: `task` is its memento branch, its address,
            and its room suffix (`ghost/<ghost>:task-<task>`). Call `create_task` once, then
            `enter(...)` one or more times to run parallel works on it.

            :param task: the task name; spaces become dashes.
            :param description: one line on what this task is for.
            :param text__: the task's announcement — the room's message board text.
            :param verification: how the task is judged finished (natural language, optional).
            """
            return await self.create_task(task, description, text__, verification)

        @channel.build.command()
        async def enter(
                name: str,
                task: str,
                text__: str = "",
                workspace: str = "",
                anchor: str | None = None,
                ttl: float | None = None,
        ) -> str:
            """Start one work run on a task.

            Claims `workspace` through the process-wide workspace arbiter (another live run
            holding an overlapping path refuses this call: "workspace occupied by ..."), then
            forks a session loop and sends the request into the task room. Use distinct
            `name`s to run several works on one task in parallel (e.g. one per directory).

            `ttl` overrides the run's wait TTL (seconds): how long it stays parked for the
            next message; empty uses the kind default. While a wait outlasts the provider's
            cache window (4.5 min), the run sends one minimal off-record ping per window so
            the next turn still hits a warm prefix.

            :param name: the emanation name — the run's address is `work/<name>`.
            :param task: the task branch name, as `create_task` created it.
            :param text__: the request — the direction for this run.
            :param workspace: the writable path this run may modify (claimed exclusively).
            :param anchor: optional fork anchor — `owner/coord`, `""`, or omitted (ego edge).
            :param ttl: optional wait TTL in seconds; empty uses the kind default.
            """
            return await self.enter(name, task, text__, workspace, anchor, ttl)

        @channel.build.command()
        async def set_status(name: str, status: str) -> str:
            """Set a task's status (one natural-language line); `archived` retires it.

            `name` is the work name (or the task name). The status line is written into
            `Task.md`; any live run of that work is stopped. The special value `archived`
            also archives the task's memento branch — the task disappears from the unfinished
            notice and its name is released.

            :param name: the work name or task name.
            :param status: one line, or `archived` to retire the task.
            """
            return await self.set_status(name, status)

        @channel.build.command()
        async def meta(limit: int = 12) -> str:
            """List work tasks — the pull-only pointer surface.

            One row per task: state, work name, branch ordinal, room, workspace, verification,
            anchor and latest coordinate. The notice carries only unfinished tasks.

            :param limit: at most how many newest tasks to list.
            """
            return await self.describe_works(limit)

        return channel


# ── the declaration ──────────────────────────────────────────────────────────


class WorkEmanation(EmanationMeta):
    """A task with its own line, room and claimed workspace — parallel works on one task."""

    default_child: bool = Field(
        default=True,
        description=(
            "Load this kind at boot and keep its channel in the default child set. A kind "
            "without it is listed in the notice until `load`."
        ),
    )
    description: str = Field(
        default=(
            "A task-centred emanation: one task has a memento line, a room shared with the "
            "ego, and a workspace claimed exclusively; parallel work runs its directories."
        ),
        description="Why/when the ego should use this kind.",
    )
    ego_instruction: str = Field(
        default=(
            "## Work (task with a line, a room and a workspace)\n"
            "\n"
            "`create_task(task, description, content, verification=\"\")` creates a task — "
            "its memento line, its `Task.md`, and the room `ghost/<ghost>:task-<task>` whose "
            "announcement is `content`. `enter(name, task, request, workspace, anchor=None)` "
            "starts one work run (`work/<name>`): it claims `workspace` exclusively (an "
            "overlapping live claim refuses with `workspace occupied by ...`), forks a session "
            "loop, and sends `request` into the task room. Run several works on the same task "
            "in parallel with distinct names — one per directory — then merge and adjust "
            "yourself. `set_status(name, status)` writes a natural-language status into "
            "`Task.md` and stops the run; the special status `archived` also archives the "
            "task's branch. `meta(limit=12)` lists every task.\n"
            "\n"
            "Each work run reads the whole project and writes only its claimed workspace; it "
            "commits anchors on the task line, signed `by emanation/work/<name>`. Git commits "
            "belong to you. Unfinished tasks — status empty — ride this channel's notice "
            "with their name, room, description and verification."
        ),
        description="How to use this kind's channel.",
    )

    def factory(self, container) -> WorkModule:
        from ghoshell_moss.contracts.logger import get_moss_logger
        from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

        store = container.force_fetch(DoloresConfigStore)
        arbiter = container.get(WorkspaceArbiter)
        if arbiter is None:
            arbiter = WorkspaceArbiter()
        return WorkModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
            mementos=container.force_fetch(DoloresMementoManager),
            arbiter=arbiter,
            config=store.get_or_create(WorkConfig()),
            container=container,
            logger=get_moss_logger(),
        )


work = WorkEmanation()
