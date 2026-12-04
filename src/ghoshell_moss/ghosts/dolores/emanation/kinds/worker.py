"""Worker — a parallel developer bound to one directory.

Four things stay distinct here, because collapsing any two of them loses the mechanism:

- **the emanation** — the fork. It starts from the ego at a step edge and inherits everything
  the ego had thought by then. Nothing is hidden: the reminder names the source coordinate, so
  the run knows it is a parallel world, not a continuation.
- **the loop** — one run of that mind. It may open more than one dsh session over its life
  (a review session is the planned second one); a session ending is not the loop ending.
- **the dsh session** — one transport, one run. It is created when the loop enters it, its
  identity is revoked when the loop leaves, and it is archived unless someone is talking in it.
  The next run on the same scope is a fresh session forked at the new ask.
- **the memento branch** — the *improvement trajectory of a scope*, not of the loop. It is keyed
  by the directory, so a later run on the same directory continues the same line. Archiving the
  line releases the name; the next run creates it again, because the key is the path.

So one loop can own several sessions, and one branch outlives every loop that touches it.

The flow this kind implements:

1. `develop(target, task)` creates the loop (or feeds the one already bound to that target).
2. The loop ensures the scope's line, mounts journal / ground / memento as **gated** children
   of the body, and creates a dsh session forked at the ask.
3. One task is delivered as an `<inputs>` moment; a `<worker_wake>` opens the turn. The worker
   has two explicit acts: `reply` (the answer to the ego) and `commit` (the line's record).
   Neither is derived from the final assistant message — a human may be talking in the same
   session, and the last thing said is not necessarily the reply. If either act is missing at
   the turn boundary, the loop nudges with a new moment. The acts are channel commands whose
   closures capture the run's output, so they speak for as long as the run lives — a human
   talking to the worker between tasks gets a reply through, not a silent receipt.
4. After a task it parks for `idle_timeout`; a new `develop` on the same target continues the
   same run. If nobody comes — no task and nobody talking in the session — the loop ends: the
   identity is revoked and the conversation is archived unless a human is holding it. The next
   `develop` starts a fresh session forked at that ask; continuity is the line's.

The motive — scope, task, line, commits — is an epoch bucket, not just a prompt line: it is
re-delivered after every compaction, so a long run never forgets why it exists.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
from ghoshell_moss.ghosts.dolores.channels.journal_channel import build_journal_channel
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
)
from ghoshell_moss.ghosts.dolores.journal.contract import DoloresJournal
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager, MementoControl
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_moss.ghosts.dolores._ego import EgoState
    from ghoshell_moss.memento.abcd import BranchRef
    from ghoshell_moss.memento.aio import AioMemento

__all__ = [
    "Answer",
    "WorkerConfig",
    "WorkerEmanation",
    "WorkerLoop",
    "WorkerModule",
    "branch_name_for",
    "commit_note",
    "instance_name_for",
    "normalize_target",
    "scope_conflict",
    "task_note",
    "worker",
]

WORKER_OWNER = "worker"
"""Memento owner of every worker line. One owner, one branch per scope — see ``branch_name_for``."""

_READ_ROUTE = "/moss-api/ghost/dolores/read"
"""The plugin's session-span read route. Shared with the ego's memento read; keep in sync."""

_PARK_PROBE = 5.0
"""How often a parked run asks whether someone is talking in it. Small enough that a human
conversation keeps the run alive, large enough that idling costs one query every few seconds."""

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_BRANCH_STEM_LIMIT = 48
_INSTANCE_STEM_LIMIT = 48
_TITLE_LIMIT = 120


# ── scope identity ───────────────────────────────────────────────────────────


def normalize_target(raw: str, project_home: Path) -> Path:
    """Resolve one scope path: relative to the project home, ``~`` expanded, absolute.

    Existence and boundary checks are separate (``validate_target``) so this stays a pure
    path operation and can be tested without a filesystem.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("target must not be empty")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = Path(project_home) / path
    return path.resolve()


def _scope_root(
        target: Path,
        project_home: Path,
        ghost_home: Path | None,
) -> tuple[str, Path]:
    """Which home contains this scope — ``project`` or ``ghost_home`` — and that home.

    The ghost home may live outside the project; a scope's line identity must be relative to
    the home it belongs to, or moving the home would mint new lines. The ghost home wins when
    both contain the target (the current layout nests it inside the project).
    """
    resolved = Path(target).resolve()
    if ghost_home is not None:
        home = Path(ghost_home).resolve()
        if resolved == home or resolved.is_relative_to(home):
            return "ghost_home", home
    return "project", Path(project_home).resolve()


def scope_key(target: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """The scope's identity string — relative to its home, POSIX form.

    A copy of the project to another machine keeps the same relative layout, so the same
    directory keeps the same worker line; an absolute path would mint a new line per host. A
    worktree outside the home keeps its relative position (``../foo``) for the same reason.
    Ghost-home scopes carry a ``ghost:`` prefix so the two roots cannot collide.
    """
    kind, root = _scope_root(target, project_home, ghost_home)
    resolved = Path(target).resolve()
    if resolved.is_relative_to(root):
        key = resolved.relative_to(root).as_posix()
    else:
        key = Path(os.path.relpath(resolved, root)).as_posix()
    return key if kind == "project" else f"ghost:{key}"


def scope_metadata(
        target: Path,
        project_home: Path,
        ghost_home: Path | None = None,
) -> dict[str, str]:
    """What a line is about — the creation facts stored in ``BranchMeta.metadata``.

    ``workspace`` is the absolute address the run needs; ``scope_root``/``scope_key`` are the
    portable identity, so a moved ghost home or a copied project keeps the same line.
    """
    kind, _ = _scope_root(target, project_home, ghost_home)
    return {
        "workspace": str(target),
        "scope_root": kind,
        "scope_key": scope_key(target, project_home, ghost_home),
    }


def scope_digest(target: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """A short stable tag of the relative scope path — what keeps same-named scopes apart."""
    return hashlib.sha1(scope_key(target, project_home, ghost_home).encode("utf-8")).hexdigest()[:8]


def _slug(name: str, limit: int) -> str:
    cleaned = _UNSAFE.sub("-", name or "").strip("-._")
    return (cleaned or "scope")[:limit]


def branch_name_for(target: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """The directory's line name — stable across runs and across host copies.

    Readable on purpose: the ego sees ``worker-<basename>-<hash>`` in the branch list, with the
    scope in the branch metadata. That list is the registry of directories that have unarchived
    development history.
    """
    digest = scope_digest(target, project_home, ghost_home)
    return f"worker-{_slug(target.name, _BRANCH_STEM_LIMIT)}-{digest}"


_SCOPE_PREFIX = "worker improvements: "
"""The line's description prefix. The scope key follows it, so the branch list is invertible."""


def _target_from_description(
        description: str,
        project_home: Path,
        ghost_home: Path | None = None,
) -> Path | None:
    """Read the scope back from a line's description — the branch list is the work registry.

    Only old lines need this: new lines carry ``workspace`` / ``scope_root`` in their branch
    metadata, so the description is a label, not the address.
    """
    if not description.startswith(_SCOPE_PREFIX):
        return None
    key = description[len(_SCOPE_PREFIX):].strip()
    if not key:
        return None
    if key.startswith("ghost:"):
        if ghost_home is None:
            return None
        return (Path(ghost_home) / key[len("ghost:"):]).resolve()
    return (Path(project_home) / key).resolve()


def instance_name_for(target: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """The live instance's address half — also the label the ego reads in notices."""
    digest = scope_digest(target, project_home, ghost_home)
    return f"{_slug(target.name, _INSTANCE_STEM_LIMIT)}-{digest[:4]}"


def scope_conflict(a: Path, b: Path) -> bool:
    """Two scopes conflict when one contains the other — writing both would step on toes."""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


@dataclass(frozen=True)
class Answer:
    """An explicit reply to the ego — title and body, as the worker stated them."""

    title: str
    body: str


def _split_first_line(text: str) -> tuple[str, str]:
    """``(title, rest)`` — the first non-empty line, and everything after it."""
    lines = (text or "").splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped[:_TITLE_LIMIT], "\n".join(lines[index + 1:]).strip()
    return "", ""


def task_head(task: str, limit: int = 80) -> str:
    """The task's own head, flattened to one line and bounded — the line's description.

    The description rides the works notice, so it has to be one line a reader can act on —
    not an id, not a path. The full task still lives in the ask commit.
    """
    flat = " ".join(str(task or "").split())
    if not flat:
        return ""
    return flat if len(flat) <= limit else flat[:limit - 1].rstrip() + "…"


def task_note(task: str) -> str:
    """The task's ask, as its own marker commit.

    An ask is a point, not a span: it is what the answer commit is an answer *to*. Keeping it
    as a separate commit is what makes the following answer readable months later, after the
    ego's own memory of the request has compacted away. No round number: a loop's counter
    resets every run and says nothing about the line; the line's own commit count is the
    honest measure.
    """
    title, rest = _split_first_line(task)
    parts = [title or "worker task"]
    if rest:
        parts.append(rest)
    return "\n\n".join(parts)


def commit_note(title: str, body: str) -> str:
    """One answer's memento note: a title line, then the body.

    The task is not repeated here — it lives in its own marker commit immediately before this
    one, and in this commit's metadata. Repeating it would make the pair redundant.
    """
    title = (title or "").strip()[:_TITLE_LIMIT]
    body = (body or "").strip()
    return f"{title}\n\n{body}" if body else title


# ── config ───────────────────────────────────────────────────────────────────


class WorkerConfig(ConfigType):
    """The worker kind's defaults — the only knobs the kind itself reads.

    Session-level values live here because a kind is the unit that chooses them: a worker may
    want a deeper effort or a longer turn bound than another kind, and the module config is the
    narrowest place that can say so.
    """

    idle_timeout: float = Field(
        default=300.0,
        description="How long a finished task parks for the next one before the loop ends.",
    )
    max_nudges: int = Field(
        default=2,
        description=(
            "How many times a task is nudged when reply or commit is still missing at the turn "
            "boundary. The loop sends a new moment each time; it never infers the answer from "
            "the final message."
        ),
    )
    effort: str = Field(
        default="high",
        description="Thinking depth for the run; empty inherits the ego's.",
    )
    turn_timeout: float | None = Field(
        default=None,
        description="Safety bound for one turn; None = the transport's own default (unbounded).",
    )
    compact_after_turns: int | None = Field(
        default=40,
        description="Turn-budget fallback for compaction; None disables the automatic trigger.",
    )
    compact_notice: str = Field(
        default="",
        description="The text that replaces a compacted surface; empty uses the session's own.",
    )
    owner: str = Field(
        default=WORKER_OWNER,
        description="Memento owner that holds every worker line.",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "worker"


# ── the loop ─────────────────────────────────────────────────────────────────


class WorkerLoop(EmanationLoop):
    """One worker run: a scoped mind that works, commits, parks, and takes more work."""

    def __init__(
            self,
            *,
            info: EmanationInfo,
            target: Path,
            project_home: Path,
            task: str,
            config: WorkerConfig,
            journal: DoloresJournal | None = None,
            ask_ref: DshSessionRef | None = None,
            multi_task: bool = True,
            ghost_home: Path | None = None,
    ) -> None:
        self._info = info
        self._target = Path(target)
        self._project_home = Path(project_home)
        self._ghost_home = Path(ghost_home) if ghost_home is not None else None
        self._task = (task or "").strip()
        # The ask's anchor: the ego turn that proposed this task. It comes from the module at
        # create/feed time and travels with the task, not with the loop.
        self._ask_ref = ask_ref
        self._config = config
        self._journal = journal
        self._multi_task = multi_task
        self._run_id = f"{info.unique_name}#{uuid.uuid4().hex[:8]}"
        self._inbox: asyncio.Queue[tuple[str, DshSessionRef | None]] = asyncio.Queue()
        self._session: EmanationSession | None = None
        self._connection: DshConnection | None = None
        self._closed = False
        self._parked = False
        self._turn_number: int | None = None
        self._committed_turn = 0
        self._asks = 0
        self._commits = 0
        self._pending_ref: DshSessionRef | None = None
        self._fork_anchor: DshSessionAnchor | None = None
        self._ask_coord = ""
        self._answer_coord = ""
        # One task's explicit acts. `commit` is the deliverable: it records the line and its
        # note is what the ego receives at the turn's end. `reply` is dialogue, not a delivery:
        # it is a pending question, and the loop waits for the ego instead of closing the task.
        # Neither is derived from the final assistant message.
        self._reply: Answer | None = None
        self._commit_note: Answer | None = None
        self._committed = False
        # Whether a task's turn loop is in flight. An act reports `progress` inside a task and
        # `idled` between tasks: the run is alive in both cases, but only one is working.
        self._in_task = False
        self._branch = branch_name_for(self._target, self._project_home, self._ghost_home)
        self._branch_dir: Path | None = None
        # Descriptions for the ego and for the body; both are refreshed from the line at run time.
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
    def target(self) -> Path:
        return self._target

    @property
    def parked(self) -> bool:
        return self._parked

    def state_notice(self) -> str:
        """The loop's self-description for the worker channel's warm face.

        The framework shows this instead of the raw output state: an idle `progress` and a
        parked loop are both interesting for different reasons, and the ego should not have to
        remember which instance was on which scope. Empty once closed — the module drops it.
        """
        if self._closed:
            return ""
        phase = "idled · parked" if self._parked else "progress"
        where = f" @ {self._answer_coord}" if self._answer_coord else ""
        return f"{phase}{where} — {self._target}; line {self._branch}, {self._line_commits()} commit(s)"

    @property
    def session(self) -> EmanationSession:
        if self._session is None:
            raise AttributeError(f"{self.unique_name} has no open session")
        return self._session

    def validate_against(self, module: EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(
                f"{self._info.kind} is not {module.meta.kind()}"
            )
        if not isinstance(module, WorkerModule):
            raise TypeError("a worker loop runs only in a worker module")
        module.validate_scope(self._target)

    # ── multiple tasks ───────────────────────────────────────────────────────

    def feed(self, task: str, ask_ref: DshSessionRef | None = None) -> bool:
        """Hand the running loop one more task. False once it is closing.

        ``ask_ref`` is the ego turn that proposed the task; it is committed with the ask and
        is what makes the ask readable/chat-able later.
        """
        text = (task or "").strip()
        if not text or self._closed:
            return False
        self._inbox.put_nowait((text, ask_ref))
        return True

    # ── the run ──────────────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, WorkerModule):
            raise TypeError("a worker loop runs only in a worker module")
        self._fork_anchor = anchor
        control = await self._open_line(module)
        channels = self._channels(module, control)
        session = await module.new_emanation_session(
            name=self._info.name,
            description=f"worker for {self._target} — line {self._branch}, {self._total} commit(s)",
            reminder=self._reminder(anchor),
            anchor=anchor,
            # dsh 0.2.0 has one root per session: the cognitive scope and the write fence are
            # the same directory. The read range is already wider than the box (reads are
            # unfenced), and the project root prompt is in context; `writable` stays future-facing.
            workspace=self._target,
            writable=self._target,
            main_commands=self._main_commands(control, output),
            channels=channels,
            epoch_context={
                "worker_motive": self._motive_messages,
                "branch_ground": self._branch_ground_messages,
            },
            effort=self._config.effort,
            turn_timeout=self._config.turn_timeout,
            compact_after_turns=self._config.compact_after_turns,
            compact_notice=self._config.compact_notice,
        )
        self._session = session
        self._connection = module.connection
        try:
            async with session:
                try:
                    while True:
                        await self._one_task(session, control, output)
                        if not self._multi_task:
                            return
                        pair = self._take_nowait()
                        if pair is None:
                            output(self.new_output(
                                EmanationLoopState.idled,
                                self._park_text(),
                            ))
                            self._parked = True
                            try:
                                pair = await self._park(session)
                            finally:
                                self._parked = False
                            if pair is None:
                                return
                        self._task, self._ask_ref = pair
                finally:
                    await self._settle(session)
        finally:
            self._closed = True
            self._session = None

    async def last_turn(self) -> str:
        """What the run did in its last turn — the blocks, never their results.

        The ego's window into a silently working emanation. A turn's tool calls say what is
        being done and how long ago; the outputs stay out, because they are what the worker
        is going to commit, and reading them here would let the ego grade work in flight.
        """
        session = self._session
        connection = self._connection
        if session is None or connection is None:
            return "no session is open"
        try:
            anchor = await session.to_anchor()
        except Exception as error:
            return f"cannot locate the session: {error}"
        turn = int(self._turn_number or anchor.turn or 0)
        if turn <= 0:
            return "no turn has run yet"
        ref = DshSessionRef(
            session_id=anchor.session_id,
            start_turn=max(turn - 1, 0),
            end_turn=turn,
        )
        try:
            payload = await connection.call(_READ_ROUTE, {"ref": ref.model_dump(mode="json")})
        except Exception as error:
            return f"cannot read the session: {error}"
        events = [event_from_dict(event) for event in (payload or {}).get("events", [])]
        calls = [event for event in events if event.meta.type == "tool/call"]
        header = (
            f"worker {self._target} · last turn {turn} · "
            f"{'parked' if self._parked else 'running'} · {self._ago(events)}"
        )
        if not calls:
            return f"{header}\nthe last turn made no tool calls"
        lines = [header]
        for event in calls:
            name = str((event.data or {}).get("name") or "?")
            arguments = " ".join(str((event.data or {}).get("arguments") or "").split())
            if len(arguments) > 160:
                arguments = arguments[:159] + "…"
            lines.append(f"  @ {name}({arguments})")
        return "\n".join(lines)

    @staticmethod
    def _ago(events: list) -> str:
        """How long ago the last event landed — the difference between working and stuck."""
        stamps = [getattr(event.meta, "time", 0) or 0 for event in events]
        last = max(stamps) if stamps else 0
        if not last:
            return "no timestamp"
        seconds = time.time() - (last / 1000 if last > 1e12 else last)
        if seconds < 0:
            return "just now"
        if seconds < 90:
            return f"{int(seconds)}s ago"
        if seconds < 5400:
            return f"{int(seconds // 60)}m ago"
        return f"{int(seconds // 3600)}h ago"

    async def _park(self, session) -> tuple | None:
        """Wait for the next task, or for the session to fall quiet.

        The timeout is not "how long the queue has been empty" — it is "how long nobody has been
        here". A human talking in this session keeps the run alive: this loop is the only thing
        that will answer them as an emanation, and expiring under them cuts the conversation. The
        inbox read is kept pending across probes, so a task that lands on a probe boundary is
        never lost.

        A task is taken as soon as it lands, even if a human turn is in flight: the thread
        belongs to the ego, and human talk in this session is a side path, not a priority that
        reorders the loop.
        """
        getter = asyncio.ensure_future(self._inbox.get())
        deadline = time.monotonic() + self._config.idle_timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                await asyncio.wait({getter}, timeout=min(_PARK_PROBE, remaining))
                if getter.done():
                    return getter.result()
                if await session.is_busy():
                    # Someone is mid-turn: the clock restarts from here, not from the park's start.
                    deadline = time.monotonic() + self._config.idle_timeout
        finally:
            if not getter.done():
                getter.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await getter

    async def _settle(self, session) -> None:
        """Put the run's conversation away — unless someone is holding it.

        The run ending is not a close. A conversation someone is talking in stays alive (the
        identity is revoked by ``__aexit__``; it continues as a bypass session), and a quiet one
        is archived so no live agent outlives its driver. The choice is the loop's: the transport
        only offers ``archive``.
        """
        try:
            if await session.is_busy():
                return
            await session.archive()
        except Exception:
            self._logger.warning(
                "worker: could not settle the session for %s", self._target, exc_info=True,
            )

    def _line_commits(self) -> int:
        """The line's size — stable across loops and compaction, unlike a loop counter."""
        return self._total + self._asks + self._commits

    # ── the explicit acts ────────────────────────────────────────────────────

    def _act_state(self) -> EmanationLoopState:
        """The state an act speaks under.

        `progress` while a task's turn loop is in flight; `idled` while the run waits — parked
        for the next task, or holding a pending question. An act outside a task — a human
        asking the worker to commit or reply — still reaches the ego: the output is captured by
        the command closure, so it lives as long as the run, not only as long as one task.
        """
        return EmanationLoopState.progress if self._in_task else EmanationLoopState.idled

    def _act_attributes(self, *, coord: str = "") -> dict[str, str]:
        """The address an act carries: always the scope; ask/coord only when they are current.

        `ask` belongs to a task in flight. `coord` is passed by the caller because a commit's
        own coordinate is current even when no task is running — that is how the ego finds the
        anchor a human asked the worker to write between tasks.
        """
        attributes = {
            "owner": self._config.owner,
            "line": self._branch,
            "scope": str(self._target),
            "commits": str(self._line_commits()),
        }
        if self._in_task and self._ask_coord:
            attributes["ask"] = self._ask_coord
        if coord:
            attributes["coord"] = coord
        return attributes

    def record_reply(
            self,
            output: Callable[[EmanationOutput], None],
            title: str,
            body: str = "",
    ) -> str:
        """Record the worker's question to the ego — a pending, not a delivery.

        ``reply`` does not close the task and does not touch the line. It says something the
        ego has to answer, and the loop then waits. The final assistant message is never read
        as this: a human may be talking in the same session, and the last thing said is not
        necessarily addressed to the ego.
        """
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return "[worker] reply needs a one-line title"
        self._reply = Answer(title=title, body=(body or "").strip())
        if not self._in_task:
            # Between tasks this is a human conversation, not a task's turn: there is no turn
            # end to deliver at, so the pending speaks now.
            output(self._pending_output())
        return f"[worker] pending recorded: {self._reply.title}"

    def _pending_output(self) -> EmanationOutput:
        reply = self._reply
        assert reply is not None
        return self.new_output(
            EmanationLoopState.idled,
            Message.new(
                tag="worker_pending",
                attributes={**self._act_attributes(), "waiting": "ego"},
            ).with_messages(
                Message.new(tag="title").with_content(reply.title),
                *(
                    [Message.new(tag="body").with_content(reply.body)]
                    if reply.body else []
                ),
            ),
        )

    async def record_commit(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
            title: str,
            body: str = "",
    ) -> str:
        """Record the task on the scope's line — the deliverable, and the line's only writer.

        The note is what the ego receives. Inside a task the output waits for the turn's end
        (the loop emits it), so the commit's span is closed when the ego reads the coordinate;
        between tasks, a human asked for it, and it speaks now.
        """
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return "[worker] commit needs a title"
        self._pending_ref = await self._cut_ref()
        if self._pending_ref is None:
            return "[worker] commit skipped: no new span since the last record"
        note = commit_note(title, body)
        async with control:
            ref = await control.commit(note, op="dev", metadata=self._replay_metadata())
        if ref is None:
            return "[worker] commit skipped: the line refused the write"
        self._committed = True
        self._commit_note = Answer(title=title, body=(body or "").strip())
        self._committed_turn = self._pending_ref.end_turn
        self._commits += 1
        index = await control.branch_index()
        self._answer_coord = f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"
        if not self._in_task:
            output(self._commit_output())
        return f"[worker] committed at `{self._answer_coord}`"

    def _commit_output(self) -> EmanationOutput:
        note = self._commit_note
        assert note is not None
        return self.new_output(
            self._act_state(),
            Message.new(
                tag="worker_committed",
                attributes=self._act_attributes(coord=self._answer_coord),
            ).with_messages(
                Message.new(tag="title").with_content(note.title),
                *(
                    [Message.new(tag="body").with_content(note.body)]
                    if note.body else []
                ),
                Message.new(tag="coord").with_content(self._answer_coord),
            ),
        )

    def _main_commands(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> Callable[[Any], None]:
        """The worker's two explicit acts, mounted on the body's main channel.

        Not gated children: answering the ego and recording the task are the point of the
        body, not an organ it mounts on demand. The handlers are thin closures over the loop,
        and they capture the run's ``output`` directly — a command is only an async function
        registered on a channel, so the closure can speak for as long as the run lives, not
        just between two ``steer`` calls of one task. A human talking to the worker between
        tasks still gets a reply through.
        """
        def _install(channel: Any) -> None:
            @channel.build.command()
            async def reply(title: str, body: str = "") -> str:
                """Ask the ego — a pending question; the task stays open and the loop waits.

                A turn ends with exactly one of `commit` or `reply`. Use `reply` only when the
                answer must come from the ego; the final assistant message is never read as it.

                :param title: one line naming what you need decided.
                :param body: the context the ego needs to answer.
                """
                return self.record_reply(output, title, body)

            @channel.build.command()
            async def commit(title: str, body: str = "") -> str:
                """Record this task on the scope's line — the deliverable.

                The note is what the ego receives, at the turn's end. A turn ends with exactly
                one of `commit` or `reply`; `commit` closes the task.

                :param title: one line naming the record.
                :param body: the details worth reading later.
                """
                return await self.record_commit(control, output, title, body)

        return _install

    # ── one task ─────────────────────────────────────────────────────────────

    def _ask_anchor(self) -> DshSessionRef | None:
        """The ego turn that proposed this task — the ask's readable span."""
        if self._ask_ref is not None:
            return self._ask_ref
        anchor = self._fork_anchor
        if anchor is None:
            return None
        turn = anchor.turn
        if not turn:
            return None
        return DshSessionRef(
            session_id=anchor.session_id,
            start_turn=max(turn - 1, 0),
            end_turn=turn,
            end_seq=anchor.seq,
        )

    async def _commit_task(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        """Write the task's ask as its own commit when the task is handed to the session.

        The ask's anchor is the **ego's** turn — the span that proposed the task — not the
        worker's session. A long directory history must still answer "how was this asked?",
        and `read` / `chat` at that coordinate reach the conversation that framed it. The
        commit happens at the handoff, not at `develop`: a proposal the run never picked up
        must not sit on the line as if it had been taken.
        """
        note = task_note(self._task)
        async with control:
            ref = await control.commit(
                note, op="task", anchor=self._ask_anchor(), metadata=self._replay_metadata(),
            )
        if ref is None:
            self._ask_coord = ""
        else:
            self._asks += 1
            index = await control.branch_index()
            self._ask_coord = f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"
        where = f"`{self._ask_coord}`" if self._ask_coord else "(no anchor)"
        output(self.new_output(
            EmanationLoopState.progress,
            Message.new(
                tag="worker_task_committed",
                attributes={
                    "owner": self._config.owner,
                    "line": self._branch,
                    "scope": str(self._target),
                    "coord": self._ask_coord,
                    "commits": str(self._line_commits()),
                },
            ).with_content(f"ask committed at {where}"),
        ))

    async def _one_task(
            self,
            session: EmanationSession,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        """Deliver one task as a moment, then drive turns until it closes or asks.

        A turn closes in exactly one of two ways: ``commit`` (the deliverable — the line is
        written and its note is sent to the ego) or ``reply`` (a pending question — the task
        stays open and the loop waits). Neither is inferred from the final assistant message.
        """
        self._reply = None
        self._commit_note = None
        self._committed = False
        self._answer_coord = ""
        self._in_task = True
        try:
            # The ask is written when the task is handed to the open session — the ego turn
            # still anchors it (that is how it was asked), but the line no longer records a
            # proposal that the run may never have picked up.
            await self._commit_task(control, output)
            await session.inject([self._task_message()])
            for attempt in range(self._config.max_nudges + 1):
                result: DshRunResult = await session.steer([self._wake_message()])
                self._turn_number = result.turn
                # The turn is over: the acts' outcomes can be delivered now. A commit is the
                # deliverable and closes the task; a reply is a pending and leaves it open.
                if self._committed:
                    output(self._commit_output())
                    return
                if self._reply is not None:
                    output(self._pending_output())
                    return
                if attempt < self._config.max_nudges:
                    await session.inject([self._nudge_message()])
            self._emit_incomplete(output)
        finally:
            self._in_task = False

    def _task_message(self) -> Message:
        return Message.new(
            tag="worker_task",
            attributes={
                "from": "ego",
                "owner": self._config.owner,
                "line": self._branch,
                "coord": self._ask_coord,
                "scope": str(self._target),
                "commits": str(self._line_commits()),
            },
        ).with_content(self._task)

    def _wake_message(self) -> Message:
        return Message.new(tag="worker_wake").with_content(
            "continue — the task is in the inputs above"
        )

    def _nudge_message(self) -> Message:
        missing = []
        if self._reply is None:
            missing.append("reply")
        if not self._committed:
            missing.append("commit")
        return Message.new(
            tag="worker_nudge",
            attributes={"missing": ",".join(missing)},
        ).with_content(
            "This turn closed with neither a commit nor a reply: "
            + " and ".join(missing)
            + " missing. A turn ends with exactly one of them — `commit` when the task is "
            "delivered, `reply` when the ego must answer something. Call the missing one; "
            "use wait_next only after it."
        )

    def _emit_incomplete(self, output: Callable[[EmanationOutput], None]) -> None:
        missing = []
        if self._reply is None:
            missing.append("reply")
        if not self._committed:
            missing.append("commit")
        output(self.new_output(
            EmanationLoopState.idled,
            Message.new(
                tag="worker_incomplete",
                attributes={
                    "owner": self._config.owner,
                    "line": self._branch,
                    "scope": str(self._target),
                    "missing": ",".join(missing),
                    "commits": str(self._line_commits()),
                },
            ).with_content(
                "the task ended without " + " and ".join(missing)
                + "; the ask stays on the line without an answer"
            ),
        ))

    def _replay_metadata(self) -> dict[str, Any]:
        """What a later RSI pass needs to run this case again: fork, ask, scope, commits."""
        metadata: dict[str, Any] = {
            "emanation": {
                "kind": self._info.kind,
                "name": self._info.name,
                "target": str(self._target),
            },
            "task": self._task,
            "commits": self._line_commits(),
        }
        if self._fork_anchor is not None:
            metadata["fork"] = self._fork_anchor.model_dump(mode="json")
        return metadata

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

    async def _commit_anchor(self) -> DshSessionRef | None:
        """The control's anchor hook — pure: the anchor was cut before the write block."""
        return self._pending_ref

    # ── the line ─────────────────────────────────────────────────────────────

    async def _open_line(self, module: WorkerModule) -> MementoControl:
        control = module.mementos.control(
            self._config.owner,
            self._branch,
            or_create=True,
            read=self._read_commit(module.connection),
            commit_anchor=self._commit_anchor,
            logger=module.logger,
        )
        async with control:
            await control.ensure_branch(
                description=f"worker improvements: {scope_key(self._target, self._project_home, self._ghost_home)}",
                metatype="worker",
                metadata=self._scope_metadata(),
            )
        self._branch_dir = await control.branch_path()
        self._total, self._latest = await control.branch_stats()
        return control

    def _scope_metadata(self) -> dict[str, str]:
        """What the line is about — creation facts readable without parsing a description."""
        return scope_metadata(self._target, self._project_home, self._ghost_home)

    @staticmethod
    def _read_commit(connection: DshConnection) -> Callable[[Any], Awaitable[str]]:
        """Read one commit's raw span through the plugin's shared read route.

        The commit metadata carries the dsh session ref written at commit time; the route turns
        it back into the transcript. A commit without a ref is refused, never rendered empty.
        """

        async def _read(view) -> str:
            raw = (view.ref.metadata or {}).get("ref")
            if not raw:
                raise RuntimeError(f"commit {view.coord} carries no session ref")
            ref = DshSessionRef.model_validate(raw)
            payload = await connection.call(
                _READ_ROUTE, {"ref": ref.model_dump(mode="json")},
            )
            events = [event_from_dict(event) for event in (payload or {}).get("events", [])]
            return render_transcript(events)

        return _read

    def _channels(self, module: WorkerModule, control: MementoControl) -> list[Channel]:
        channels: list[Channel] = []
        if self._journal is not None:
            # The same face the ego mounts, unchanged: one journal, one instruction.
            channels.append(build_journal_channel(self._journal))
        channels.append(module.ground_channel(self._target))
        channels.append(control.as_channel(
            cross_owner=True,
            commit=False,
            # Chat stays off until a chat-at-anchor caller is bound to this control; the ego's
            # own memento channel can already chat with this line (owner `worker`).
            chat=False,
            branch_admin=False,
            description=(
                f"History of this scope's changes — line `{self._branch}` of owner "
                f"`{self._config.owner}`, {self._total} commit(s)"
                f"{f', latest {self._latest}' if self._latest else ''}. Read any owner or branch "
                "here; writing this line is the worker's `commit` act alone."
            ),
        ))
        return channels

    # ── the words ────────────────────────────────────────────────────────────

    def _motive_messages(self) -> list[Message]:
        """Epoch bucket: re-delivered after every compaction, so the motive cannot be lost."""
        marks = []
        if self._ask_coord:
            marks.append(f"ask `{self._ask_coord}`")
        if self._answer_coord:
            marks.append(f"answer `{self._answer_coord}`")
        committed = f"; last {', '.join(marks)}" if marks else ""
        text = (
            f"task: {self._task}\n"
            f"scope: {self._target}\n"
            f"history: memento line `{self._branch}` (owner `{self._config.owner}`), "
            f"{self._line_commits()} commit(s){committed}"
        )
        return [Message.new(
            tag="worker_motive",
            attributes={
                "path": str(self._target),
                "branch": self._branch,
                "commits": str(self._line_commits()),
            },
        ).with_content(text)]

    def _branch_ground_messages(self) -> list[Message]:
        """The line's own cognitive face — present only when someone grew one.

        It lives beside the commits (``branches/<id>/GROUND.md``), never inside the workspace:
        a face about the work must not become a fact of the work. Default is absent; the worker
        (or the ego) may write one when the scope needs a standing memory of its own method.
        """
        if self._branch_dir is None:
            return []
        path = self._branch_dir / "GROUND.md"
        try:
            if not path.is_file():
                return []
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            return []
        if not text:
            return []
        return [Message.new(
            tag="ground",
            attributes={"path": str(path)},
        ).with_content(text)]

    def _reminder(self, anchor: DshSessionAnchor | None) -> str:
        fork = anchor.describe() if anchor is not None else "the step edge this run was accepted at"
        latest = f", latest `{self._latest}`" if self._latest else ""
        lineage = f'fork="{fork}"'
        opening = [
            "THIS SESSION is one of us: forked from the ego session above at that step edge.",
            "The record above is ours — we are reading our own prefix, nothing was misdelivered.",
            "Earlier rounds on this scope are not in this conversation: they are on the line below.",
        ]
        body = [
            f'<emanation-reminder task="worker" scope="{self._target}" '
            f'line="{self._branch}" owner="{self._config.owner}" {lineage}>',
            *opening,
            "",
            f"We run in {self._target}: paths resolve against it, reads reach the whole project",
            "and the ghost home, and writes stop at this scope. The boundary is already set — do",
            "not widen it.",
            f"Line: `{self._branch}` (owner `{self._config.owner}`), {self._line_commits()} commit(s).",
            "The ego reads it through the memento channel with owner `worker`. This body's",
            "`memento` child reads any owner and branch; the line is written by your `commit`",
            "act alone.",
            "The line's own cognitive face, when it exists, rides the epoch above",
            "(`branches/<id>/GROUND.md`); it is standing memory about this work, not a task.",
            "Body: gated children; mount one before using it — `ground` (this scope's field),",
            f"`memento` (this scope's history{latest})"
            + (", and `journal` (the shared temporal face)." if self._journal is not None else "."),
            "",
            "A task arrives as an <inputs> moment; a <worker_wake> message only opens the turn.",
            "Anything else in this conversation is a human speaking to us, not a task from the ego.",
            "",
            "A task has two explicit acts; neither is the final assistant message, and a turn",
            "ends with exactly one of them:",
            "- `commit(title, body)`: the deliverable — it writes this scope's line, and its",
            "  note is what the ego receives at the turn's end. It closes the task.",
            "- `reply(title, body)`: a pending question — it does not touch the line; the task",
            "  stays open and the loop waits for the ego's answer.",
            "If the loop nudges us, neither was called: call the one this turn needed.",
            "wait_next ends the turn; it does not substitute for commit or reply.",
            "",
            "We may receive further tasks while this run is parked. If none comes, the run ends",
            "and this conversation is archived; the next `develop` on this scope forks a fresh",
            "session at its ask. The line, not this conversation, is the memory across rounds.",
            "</emanation-reminder>",
        ]
        return "\n".join(body)

    def _park_text(self) -> str:
        marks = []
        if self._ask_coord:
            marks.append(f"ask `{self._ask_coord}`")
        if self._answer_coord:
            marks.append(f"answer `{self._answer_coord}`")
        where = f"{', '.join(marks)}" if marks else "no record this task"
        return (
            f"[worker] task done; `{self._branch}` — {where}, line "
            f"{self._line_commits()} commit(s). Parked for up to "
            f"{self._config.idle_timeout:g}s — call `develop` with the same target to continue; "
            "if nobody comes, this run ends and its conversation is archived; the next `develop` "
            "forks a fresh session at its ask on this line."
        )

    def _take_nowait(self) -> tuple[str, DshSessionRef | None] | None:
        try:
            return self._inbox.get_nowait()
        except asyncio.QueueEmpty:
            return None


# ── the module ───────────────────────────────────────────────────────────────


class WorkerModule(AbsEmanationModule[WorkerLoop]):
    """The worker kind's custody: one live loop per scope, and the ego's one verb."""

    def __init__(
            self,
            *,
            meta: EmanationMeta,
            connection: DshConnection,
            context: DoloresContext,
            mementos: DoloresMementoManager,
            journal: DoloresJournal | None = None,
            config: WorkerConfig | None = None,
            ego_state: EgoState | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(meta=meta, connection=connection, context=context, logger=logger)
        self._mementos = mementos
        self._journal = journal
        self._config = config or WorkerConfig()
        self._ego_state = ego_state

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
    def journal(self) -> DoloresJournal | None:
        return self._journal

    @property
    def mementos(self) -> DoloresMementoManager:
        return self._mementos

    @property
    def config(self) -> WorkerConfig:
        return self._config

    # ── scope rules ──────────────────────────────────────────────────────────

    def validate_target(self, target: Path) -> None:
        """What a scope may be, before anything is started.

        The root checks are not about permissions — dsh already bounds the session's cwd. They
        are about *meaning*: a scope must be a directory somebody meant, not the whole world,
        not the project root, and not the whole ghost home — the cognitive surface as a whole is
        not one work item.
        """
        if not target.is_dir():
            raise ValueError(f"target {target} is not a directory")
        if target == Path(target.anchor):
            raise ValueError("the filesystem root cannot be a worker scope")
        project_home = Path(self._ctx.project_home).resolve()
        if target == project_home:
            raise ValueError(
                "the project root cannot be a worker scope — name the subtree you mean"
            )
        ghost_home = Path(self._ctx.ghost_home).resolve()
        if target == ghost_home:
            raise ValueError(
                "the whole ghost home cannot be one worker scope — name the field you mean "
                "(e.g. journal/ or people/)"
            )

    def live_loops(self) -> list[WorkerLoop]:
        loops: list[WorkerLoop] = []
        for bucket in (self.running_loops(), self.pending_loops()):
            loops.extend(loop for loop in bucket.values() if isinstance(loop, WorkerLoop))
        return loops

    def conflicting(self, target: Path) -> WorkerLoop | None:
        for loop in self.live_loops():
            if scope_conflict(loop.target, target):
                return loop
        return None

    def live_for(self, target: Path) -> WorkerLoop | None:
        for loop in self.live_loops():
            if loop.target == target:
                return loop
        return None

    def validate_scope(self, target: Path) -> None:
        self.validate_target(target)
        other = self.conflicting(target)
        if other is not None:
            raise ValueError(
                f"{target} overlaps {other.target} (`{other.unique_name}` is live there); "
                "stop it first or pick a non-overlapping directory"
            )

    # ── the task's ego anchor ────────────────────────────────────────────────

    def task_ref(self) -> DshSessionRef | None:
        """The ego turn that is proposing the task right now.

        ``EgoState.turn_in_flight`` is set while the ego is inside a turn — which is exactly
        when a command reaches this module. The span is the whole turn, not a sub-turn step:
        memento's ref is turn-based, and a reader wants the conversation that framed the ask.
        If the live state is unavailable, the last step edge is the closest coordinate.
        """
        state = self._ego_state
        if state is not None and state.session_id:
            turn = state.turn_in_flight or state.turn
            if turn and turn > 0:
                return DshSessionRef(
                    session_id=state.session_id,
                    start_turn=max(turn - 1, 0),
                    end_turn=turn,
                )
        anchor = self._last_anchor
        if anchor is not None and anchor.turn:
            return DshSessionRef(
                session_id=anchor.session_id,
                start_turn=max(anchor.turn - 1, 0),
                end_turn=anchor.turn,
                end_seq=anchor.seq,
            )
        return None

    # ── the scope's line ─────────────────────────────────────────────────────

    async def ensure_line(self, target: Path, description: str = "") -> str:
        """Create the scope's line if it is absent; return its branch name.

        A worker's name is defined by its scope, so the line exists the moment the ego hands
        the first task over — the channel's notice can then list active development without a
        run having started yet. Archiving releases the name; the next `develop` creates it
        again under the same name.
        """
        ghost_home = self._ctx.ghost_home
        branch = branch_name_for(target, self._ctx.project_home, ghost_home)
        control = self.mementos.control(
            self._config.owner, branch, or_create=True, logger=self._logger,
        )
        async with control:
            await control.ensure_branch(
                description=(
                    description.strip()
                    or "worker improvements: "
                    f"{scope_key(target, self._ctx.project_home, ghost_home)}"
                ),
                metatype="worker",
                metadata=scope_metadata(target, self._ctx.project_home, ghost_home),
            )
        return branch

    async def _work_scope(
            self,
            memento: AioMemento,
            ref: BranchRef,
    ) -> tuple[Path | None, str]:
        """A line's scope — from branch metadata, or the description for old lines.

        New lines carry ``workspace`` / ``scope_key`` at creation; parsing the description is a
        compatibility path for lines created before the metadata existed, not the address.
        """
        branch = await memento.aget_branch(ref.name)
        data = branch.meta().metadata if branch is not None else {}
        workspace = data.get("workspace")
        if workspace:
            target = Path(workspace).resolve()
            return target, (data.get("scope_key") or ref.description or str(target))
        target = _target_from_description(
            ref.description, self._ctx.project_home, self._ctx.ghost_home,
        )
        if target is None:
            return None, (ref.description or "(no scope)")
        return target, scope_key(target, self._ctx.project_home, self._ctx.ghost_home)

    async def describe_works(self, limit: int = 12) -> str:
        """The warm face of the channel: the works the ego has touched, live or not.

        A work is a directory with a line. It is `running` when a loop is on it and `idle`
        otherwise — there is no "open" state to keep tidy, so nothing on this face is a debt.
        Live works come first; the rest are the most recently created lines.
        """
        memento = self._mementos.get(self._config.owner, or_create=True)
        entries = await memento.alist_branch_entries()
        if not entries:
            return "no work yet"
        live = {loop.target for loop in self.live_loops()}
        rows: list[tuple[bool, int, str, str]] = []
        for index, ref in entries:
            target, label = await self._work_scope(memento, ref)
            running = target is not None and target in live
            # The proposal, not the address: a hash suffix tells a reader nothing, and a line
            # is addressed by its target, not by its memento name.
            description = (ref.description or "").strip()
            if not description or description.startswith("worker improvements:"):
                description = label
            rows.append((running, index, description, label))
        rows.sort(key=lambda row: (not row[0], -row[1]))
        lines = [f"works (owner `{self._config.owner}`):"]
        for running, index, description, label in rows[:limit]:
            state = "running" if running else "idle   "
            where = f" · {label}" if label != description else ""
            lines.append(f"  {state}  {description}{where}  #{index}")
        if len(rows) > limit:
            lines.append(f"  … {len(rows) - limit} more")
        return "\n".join(lines)

    # ── the ego's verb ───────────────────────────────────────────────────────

    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        async def _notices() -> dict[str, str | None]:
            # One named-notice function per channel: compose the per-instance states (the base's
            # face) with the works, instead of replacing either.
            fragments: dict[str, str | None] = dict(self.loop_states())
            try:
                fragments["works"] = await self.describe_works()
            except Exception:
                self._logger.exception("worker: cannot read the works")
                fragments["works"] = None
            return fragments

        channel.build.named_notices(_notices)

        @channel.build.command()
        async def develop(target: str, task: str, name: str = "") -> str:
            """Give one directory's worker a task — start it, or feed the one already there.

            The target is the scope: a worker writes only inside it, and two live workers may
            not own overlapping scopes (a parent and its child conflict). Calling again with the
            same target while the run is parked gives it its next round in the same session. If
            the run already ended, the next call starts a fresh session forked at this ask — the
            earlier rounds live on the line, not in the conversation.

            :param target: the directory — a project subtree or a ghost-home field; absolute or
                relative to the project home.
            :param task: what to do — written for a mind that already inherited your context.
            :param name: instance name; empty derives one from the path.
            """
            return await self.develop(target, task, name)

        @channel.build.command()
        async def read(target: str) -> str:
            """Read what the run is doing right now — the last turn's actions, not their results.

            Use it when a worker has been quiet: the header says whether it is running or
            parked and how long ago its last event landed; the blocks say what it did. The
            outputs are deliberately withheld — they are the deliverable, and grading work in
            flight is the ego's job at review, not here.

            :param target: the directory, the same address `develop` takes.
            """
            return await self.read_scope(target)

        @channel.build.command()
        async def archive(target: str) -> str:
            """Close this scope's work — the explicit ending.

            `develop` starts or feeds; a run ending is not a close. `archive` stops the live run
            and archives the scope's line. Nothing forces it: an untouched work is simply history,
            and the channel lists only what has been touched.

            :param target: the directory — a project subtree or a ghost-home field; absolute or
                relative to the project home.
            """
            return await self.archive_scope(target)

        return channel

    async def develop(self, target: str, task: str, name: str = "") -> str:
        """The `develop` command's backend.

        Public-internal: the channel command is a thin closure over it, and tests call it
        directly rather than driving a shell just to reach the same method.
        """
        try:
            path = normalize_target(target, self._ctx.project_home)
            self.validate_target(path)
        except (ValueError, OSError) as error:
            return f"[worker] {error}"
        text = (task or "").strip()
        if not text:
            return "[worker] task must not be empty"

        ghost_home = self._ctx.ghost_home
        branch = branch_name_for(path, self._ctx.project_home, ghost_home)
        live = self.live_for(path)
        if live is not None:
            if not live.feed(text, ask_ref=self.task_ref()):
                return (
                    f"[worker] `{live.unique_name}` is closing; call `develop` again after it ends"
                )
            where = "woke it from its park" if live.parked else "it will run after the current round"
            return f"[worker] fed `{live.unique_name}` ({path}); {where}; line `{branch}`"

        other = self.conflicting(path)
        if other is not None:
            return (
                f"[worker] {path} overlaps {other.target} (`{other.unique_name}` is live there); "
                "stop it first or pick a non-overlapping directory"
            )

        await self.ensure_line(path, description=task_head(text))
        info = self.meta.new_info(
            name or instance_name_for(path, self._ctx.project_home, ghost_home),
            description=f"worker for {path} — line {branch}",
        )
        loop = WorkerLoop(
            info=info,
            target=path,
            project_home=self._ctx.project_home,
            ghost_home=ghost_home,
            task=text,
            ask_ref=self.task_ref(),
            config=self._config,
            journal=self._journal,
        )
        receipt = await self.add(loop)
        return f"{receipt}; line `{branch}`"

    async def read_scope(self, target: str) -> str:
        """The `read` backend — one live run's last turn, pulled on demand.

        Public-internal: the channel command is a thin closure, and tests call this directly.
        """
        try:
            path = normalize_target(target, self._ctx.project_home)
            self.validate_target(path)
        except (ValueError, OSError) as error:
            return f"[worker] {error}"
        live = self.live_for(path)
        if live is None:
            return f"[worker] no live run at {path} — read its line instead"
        return await live.last_turn()

    async def archive_scope(self, target: str) -> str:
        """Close this scope's work — the explicit ending, and the only one.

        Three verbs, three jobs: ``develop`` starts or feeds, stopping a loop ends only that run,
        and this closes the *work*: the live run is stopped (its conversation settles itself — an
        idle one is archived, a spoken-in one stays), and the scope's line is archived. The line
        is what makes the work identifiable, so archiving it is the act that ends the work.
        """
        try:
            path = normalize_target(target, self._ctx.project_home)
            self.validate_target(path)
        except (ValueError, OSError) as error:
            return f"[worker] {error}"
        live = self.live_for(path)
        if live is not None:
            try:
                await self.stop(live.info.name, "the work was archived")
            except Exception as error:
                return f"[worker] could not stop `{live.unique_name}`: {error}"
        branch = branch_name_for(path, self._ctx.project_home, self._ctx.ghost_home)
        try:
            memento = self._mementos.get(self._config.owner, or_create=True)
            async with memento:
                known = {ref.name for _, ref in await memento.alist_branch_entries()}
                if branch not in known:
                    return f"[worker] no work at {path}; nothing to archive"
                await memento.async_archive_branch(branch)
        except Exception as error:
            self._logger.warning("worker: archiving the line %s failed", branch, exc_info=True)
            return f"[worker] archive failed for {path}: {error}"
        return f"[worker] archived `{branch}`; the work at {path} is closed"

    # ── body channels ────────────────────────────────────────────────────────

    def ground_channel(self, target: Path):
        from ghoshell_moss.channels.ground_channel import new_ground_channel

        return new_ground_channel(
            target,
            name="ground",
            description=(
                f"The cognitive field of this scope ({target}) — `render` draws the face of a "
                "position under it."
            ),
        )


# ── the declaration ──────────────────────────────────────────────────────────


class WorkerEmanation(EmanationMeta):
    """The worker kind's declaration — the one place it enters the ego's catalog."""

    autostart: bool = Field(
        default=True,
        description="The primary organ of the emanation root: visible without an extra mount.",
    )
    description: str = Field(
        default=(
            "A parallel developer bound to one directory — a project subtree or a ghost-home "
            "field. You hand it work you already understand, it writes there, and keeps that "
            "scope's history line."
        ),
        description="Why/when the ego should use this kind.",
    )
    ego_instruction: str = Field(
        default=(
            "## Worker (parallel development)\n"
            "\n"
            "`develop` starts one, or hands the next task to the worker already on that target: "
            "same target → same instance, same dsh session, same memento line **while it is "
            "parked**. A target that overlaps a live worker's target (parent or child) is "
            "refused — stop that worker first, or choose a non-overlapping directory.\n"
            "\n"
            "The target is either a project subtree or a ghost-home field (e.g. `journal/`). "
            "Before handing work over, read the context yourself and set the boundary. The "
            "worker reads the whole project but writes only inside its target; reviewing the "
            "result stays yours. `read` shows what a live run is doing — the last turn's "
            "actions and how long ago its last event landed, never the results. Use it when a "
            "worker has gone quiet; it is a read, not a nudge.\n"
            "\n"
            "Every task writes two commits to a memento line named after the directory, in "
            "owner `worker`: the **ask** (op `task`, anchored at your turn that proposed it) and "
            "the **answer** (op `dev`, anchored at the worker's own span). `read` and `chat` on "
            "the ask reach the conversation that framed the task. The line's branch metadata "
            "carries `workspace` / `scope_root` / `scope_key`, so its identity stays relative to "
            "the home it belongs to (a copied project or a moved ghost home keeps its keys). "
            "That line is the work's memory across runs.\n"
            "\n"
            "A turn ends with exactly one explicit act, never with the final assistant message: "
            "`commit(title, body)` is the deliverable — it writes the line, and its note reaches "
            "you at the turn's end; `reply(title, body)` is a pending question — the task stays "
            "open and the worker waits for your answer (feed it with `develop`). If neither is "
            "called, the loop nudges.\n"
            "\n"
            "The subject here is the **work** — a directory you have handed something to — not a "
            "worker process. A live line is an unfinished proposition; the notice lists active "
            "lines and their live runs. A run is one executor: it starts on `develop`, parks "
            "when the task is done, and ends when nothing comes; its conversation is then "
            "archived unless someone is talking in it. The next `develop` on the same directory "
            "forks a fresh session at that ask and continues the same line, so the work resumes "
            "from its notes rather than from a frozen process. `archive` closes the work itself: "
            "it stops any live run and archives the line. Nothing forces it — an idle work is "
            "just history, and the notice lists what has been touched.\n"
            "\n"
            "A line may grow a cognitive face at `branches/<id>/GROUND.md` beside its commits; "
            "when present, the run reads it as standing memory. It is never created by default, "
            "and it never lives inside the workspace."
        ),
        description="How to use this kind's channel.",
    )

    def factory(self, container) -> WorkerModule:
        from ghoshell_moss.contracts.logger import get_moss_logger
        from ghoshell_moss.ghosts.dolores._ego import EgoState
        from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

        store = container.force_fetch(DoloresConfigStore)
        return WorkerModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
            mementos=container.force_fetch(DoloresMementoManager),
            journal=container.force_fetch(DoloresJournal),
            config=store.get_or_create(WorkerConfig()),
            ego_state=container.force_fetch(EgoState),
            logger=get_moss_logger(),
        )


worker = WorkerEmanation()
