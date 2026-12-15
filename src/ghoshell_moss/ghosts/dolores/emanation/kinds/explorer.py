"""Explorer — a research mind with a desk of its own.

The explorer is the emanation for a question that needs more than one turn of the ego's
attention but is not a code change. It is deliberately not a worker with a different prompt:

- **a line** — one memento branch per topic, owned by ``explorer``. The line is the research
  record: the ask (op ``task``) and the answer (op ``explore``) are its two markers; the next
  session on the same topic continues the same line.
- **a desk** — the workspace is ``<branch dir>/ground`` under the ghost home, not a project
  directory. The body may write there and nowhere else; it reads the whole project as usual.
  The desk is what makes exploration durable: files, drafts and the desk's own ``GROUND.md``
  survive every session, and the session's workspace ground renders that face into its epoch.
- **a message box** — an account at ``emanation/explorer/<name>``, a visible direct child of
  the body (the ``messagebox`` read/send face; the channel's own instruction is the manual).
  It is the asynchronous side channel: the ghost leaves a note in the account's inbox while
  the run is parked, and the run reads it without a steer. Pull only.
- **the same loop as every kind** — one task, an explicit ``commit`` or ``reply`` at the turn
  boundary, a park for the next task, and a session that is archived when nobody is talking in
  it. The line, not the conversation, is the memory across sessions.

The subject is the **line** — a research line with a desk — not a worker process and not a
project directory. ``create(name, description)`` opens a line; ``explore(name, direction)``
forks a loop for it (or feeds the live one); ``archive(name)`` closes the line (the desk stays);
``meta()`` is the pull-only pointer surface: every line's branch address, branch directory,
desk, latest coordinate and message-box account.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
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
    EmanationRef,
    EmanationSession,
    settle_session,
)
from ghoshell_moss.ghosts.dolores.emanation.scope import slug
from ghoshell_moss.ghosts.dolores.journal.contract import DoloresJournal
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager, MementoControl
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_moss.ghosts.dolores._ego import EgoState
    from ghoshell_moss.memento.aio import AioBranch

__all__ = [
    "ExplorerConfig",
    "ExplorerEmanation",
    "ExplorerLoop",
    "ExplorerModule",
    "branch_name_for",
    "explorer",
    "topic_name",
]

EXPLORER_OWNER = "explorer"
"""Memento owner of every explorer line. The line's name is the branch name."""

EXPLORER_DESK_TEMPLATE = "explorer-desk"
"""The desk's default face — a render table under the ghost home's ``.grounds/``."""

EXPLORER_DESK_GROUND = """# Explorer desk

This is the desk of one research line — its ground. Edit it freely.

You can edit anything here: short-lived notes and persistent artifacts both live on this
desk, and everything you leave here stays with this line's memento — the next session
wakes on this field as its opening face.

- short-lived: scratch notes, probes — things you will not need after this round;
- persistent: findings, extracts, drafts — things the next round should pick up.
"""
"""The default ``GROUND.md`` written into a fresh desk by ``create``."""


class _Inbox(NamedTuple):
    """What a message-box wake pulled out of the inbox, plus other hinted rooms."""

    messages: list[Message]
    others: list[str]
    hint: Message | None = None


_READ_ROUTE = "/moss-api/ghost/dolores/read"
"""The plugin's session-span read route. Shared with the ego's memento read; keep in sync."""

_PARK_PROBE = 5.0
"""How often a parked run asks whether someone is talking in it."""

_MESSAGEBOX_HINT = "__messagebox_hint__"
"""A park result marker: the pair's second item is the message-box payload."""


def _emanation_address(kind: str, name: str) -> str:
    """The account address convention — `emanation/<kind>/<name>`."""
    return f"emanation/{kind}/{name}"

_TOPIC_LIMIT = 48
"""The branch/instance stem limit — long enough to read, short enough to be a name."""

_TITLE_LIMIT = 120


# ── topic identity ───────────────────────────────────────────────────────────


def topic_name(topic: str) -> str:
    """The topic's address half — a slug safe as a branch name and a channel notice token.

    The topic itself is prose and stays in the line's description; the name is derived once and
    then used everywhere (branch, instance, desk, mailbox). A topic that slugifies to nothing is
    refused rather than silently becoming ``scope``: an address nobody chose is worse than an
    honest error.
    """
    text = (topic or "").strip()
    if not text:
        raise ValueError("topic must not be empty")
    if not any(character.isalnum() for character in text):
        raise ValueError(f"topic {topic!r} does not yield a usable name")
    name = slug(text, _TOPIC_LIMIT).lower()
    if not name or name in {".", ".."} or name.startswith("."):
        raise ValueError(f"topic {topic!r} does not yield a usable name")
    return name


def branch_name_for(topic: str) -> str:
    """The line's name — the topic slug, inside the ``explorer`` owner."""
    return topic_name(topic)


def _split_first_line(text: str) -> tuple[str, str]:
    lines = (text or "").splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped[:_TITLE_LIMIT], "\n".join(lines[index + 1:]).strip()
    return "", ""


def task_note(task: str) -> str:
    title, rest = _split_first_line(task)
    parts = [title or "explorer task"]
    if rest:
        parts.append(rest)
    return "\n\n".join(parts)


def commit_note(title: str, body: str) -> str:
    title = (title or "").strip()[:_TITLE_LIMIT]
    body = (body or "").strip()
    return f"{title}\n\n{body}" if body else title


# ── config ───────────────────────────────────────────────────────────────────


class ExplorerConfig(ConfigType):
    """The explorer kind's defaults — session-level knobs the kind itself chooses."""

    idle_timeout: float = Field(
        default=300.0,
        description="How long a finished task parks for the next one before the run ends.",
    )
    max_nudges: int = Field(
        default=2,
        description="How many times a turn is nudged when neither commit nor reply was called.",
    )
    effort: str = Field(
        default="",
        description="Thinking depth for the run; empty inherits the ego's selection at fork.",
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
        return "explorer"


# ── the loop ─────────────────────────────────────────────────────────────────


class ExplorerLoop(EmanationLoop):
    """One explorer run: a topic, a desk, and a session that works, commits, parks, and ends."""

    def __init__(
            self,
            *,
            info: EmanationInfo,
            topic: str,
            branch: str,
            desk: Path,
            project_home: Path,
            ghost_home: Path | None = None,
            config: ExplorerConfig | None = None,
            journal: DoloresJournal | None = None,
            ask_ref: DshSessionRef | None = None,
            multi_task: bool = True,
    ) -> None:
        self._info = info
        self._topic = (topic or "").strip() or info.name
        self._branch = branch
        self._desk = Path(desk)
        self._project_home = Path(project_home)
        self._ghost_home = Path(ghost_home) if ghost_home is not None else None
        self._config = config or ExplorerConfig()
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
        self._task: str = ""
        self._ask_ref: DshSessionRef | None = ask_ref
        self._pending_ref: DshSessionRef | None = None
        self._fork_anchor: DshSessionAnchor | None = None
        self._ask_coord = ""
        self._answer_coord = ""
        self._reply: tuple[str, str] | None = None
        self._commit_note: tuple[str, str] | None = None
        self._committed = False
        self._in_task = False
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
    def topic(self) -> str:
        return self._topic

    @property
    def branch(self) -> str:
        return self._branch

    @property
    def desk(self) -> Path:
        return self._desk

    @property
    def parked(self) -> bool:
        return self._parked

    def state_notice(self) -> str:
        if self._closed:
            return ""
        phase = "idled · parked" if self._parked else "progress"
        where = f" @ {self._answer_coord}" if self._answer_coord else ""
        return (
            f"{phase}{where} — {self._topic}; desk {self._desk}; "
            f"line {self._branch}, {self._line_commits()} commit(s)"
        )

    @property
    def session(self) -> EmanationSession:
        if self._session is None:
            raise AttributeError(f"{self.unique_name} has no open session")
        return self._session

    def validate_against(self, module: EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")
        if not isinstance(module, ExplorerModule):
            raise TypeError("an explorer loop runs only in an explorer module")

    # ── more tasks ───────────────────────────────────────────────────────────

    def feed(self, task: str, ask_ref: DshSessionRef | None = None) -> bool:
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
        if not isinstance(module, ExplorerModule):
            raise TypeError("an explorer loop runs only in an explorer module")
        self._fork_anchor = anchor
        self._desk.mkdir(parents=True, exist_ok=True)
        control = await self._open_line(module)
        channels = self._channels(module, control)
        session = await module.new_emanation_session(
            name=self._info.name,
            description=(
                f"explorer for {self._topic} — line {self._branch}, "
                f"{self._total} commit(s), desk {self._desk}"
            ),
            reminder=self._reminder_paragraphs(),
            anchor=anchor,
            # The desk is the sandbox cwd (the one write root). No workspace attach: the desk is
            # a per-topic directory and registering it would grow the dsh panel by one workspace
            # per explorer. Reads remain unfenced, so the whole project is still visible.
            writable=self._desk,
            main_commands=self._main_commands(control, output),
            channels=channels,
            epoch_context={"explorer_motive": self._motive_messages},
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
                            if pair[0] == _MESSAGEBOX_HINT:
                                await self._messagebox_turn(session, pair[1])
                                continue
                        self._task, self._ask_ref = pair
                        await self._one_task(session, control, output)
                        if not self._multi_task:
                            return
                finally:
                    await self._settle(session)
        finally:
            self._closed = True
            self._session = None

    async def _park(self, session: EmanationSession) -> tuple | None:
        """Wait for the next direction, a visible message, or a quiet timeout.

        Idling drains the inbox by default: unread inbox messages are pulled out and carried
        to the message-box turn as inputs, not left for a `read` call.
        """
        drained = self._drain_inbox(session)
        if drained is not None and (drained.messages or drained.others):
            return (_MESSAGEBOX_HINT, drained)
        getter = asyncio.ensure_future(self._inbox.get())
        hint: asyncio.Future | None = None
        deadline = time.monotonic() + self._config.idle_timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                if hint is None or hint.done():
                    hint = asyncio.ensure_future(
                        session.wait_messagebox_hint(min(_PARK_PROBE, remaining))
                    )
                await asyncio.wait(
                    {getter, hint},
                    timeout=min(_PARK_PROBE, remaining),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if getter.done():
                    return getter.result()
                if hint.done():
                    message = hint.result()
                    hint = None
                    if message is not None:
                        drained = self._drain_inbox(session)
                        if drained is not None and (drained.messages or drained.others):
                            drained = drained._replace(hint=message)
                            return (_MESSAGEBOX_HINT, drained)
                        return (_MESSAGEBOX_HINT, message)
                if await session.is_busy():
                    deadline = time.monotonic() + self._config.idle_timeout
        finally:
            for task in (getter, hint):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

    @staticmethod
    def _drain_inbox(session: EmanationSession) -> _Inbox | None:
        """Pull the inbox messages and other hinted rooms out of the session, when it can."""
        reader = getattr(session, "read_inbox", None)
        if not callable(reader):
            return None
        try:
            messages, others = reader()
        except Exception:
            return None
        return _Inbox(messages=list(messages), others=list(others))

    async def _messagebox_turn(self, session: EmanationSession, payload) -> None:
        """A parked run was woken by a message: the inbox messages arrive as inputs."""
        try:
            if isinstance(payload, _Inbox):
                drained = payload
            else:
                drained = self._drain_inbox(session)
                if drained is None or not (drained.messages or drained.others):
                    drained = _Inbox(messages=[], others=[], hint=payload if isinstance(payload, Message) else None)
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
            if not inputs:
                return
            await session.inject(inputs)
            await session.steer([Message.new(
                tag="explorer_wake",
                attributes={"reason": "messagebox"},
            ).with_content(
                "A message-box update, not a task: the message(s) are in the inputs above; "
                "each carries its sender's address. Reply with `send(room=<sender>, text__=…)` "
                "if it needs an answer; `wait_next` ends the turn."
            )])
        except Exception:
            self._logger.debug("explorer: messagebox turn failed", exc_info=True)

    async def _settle(self, session: EmanationSession) -> None:
        await settle_session(session, label=f"explorer for {self._topic}")

    def _line_commits(self) -> int:
        return self._total + self._asks + self._commits

    # ── the explicit acts ────────────────────────────────────────────────────

    def _act_state(self) -> EmanationLoopState:
        return EmanationLoopState.progress if self._in_task else EmanationLoopState.idled

    def _act_attributes(self, *, coord: str = "") -> dict[str, str]:
        attributes = {
            "owner": EXPLORER_OWNER,
            "line": self._branch,
            "topic": self._topic,
            "scope": str(self._desk),
            "mailbox": _emanation_address(self._info.kind, self._info.name),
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
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return "[explorer] reply needs a one-line title"
        self._reply = (title, (body or "").strip())
        if not self._in_task:
            output(self._pending_output())
        return f"[explorer] pending recorded: {title}"

    def _pending_output(self) -> EmanationOutput:
        reply = self._reply
        assert reply is not None
        title, body = reply
        return self.new_output(
            EmanationLoopState.idled,
            Message.new(
                tag="explorer_pending",
                attributes={**self._act_attributes(), "waiting": "ego"},
            ).with_messages(
                Message.new(tag="title").with_content(title),
                *([Message.new(tag="body").with_content(body)] if body else []),
            ),
        )

    async def record_commit(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
            title: str,
            body: str = "",
    ) -> str:
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return "[explorer] commit needs a title"
        self._pending_ref = await self._cut_ref()
        if self._pending_ref is None:
            return "[explorer] commit skipped: no new span since the last record"
        note = commit_note(title, body)
        async with control:
            ref = await control.commit(note, op="explore", metadata=self._replay_metadata())
        if ref is None:
            return "[explorer] commit skipped: the line refused the write"
        self._committed = True
        self._commit_note = (title, (body or "").strip())
        self._committed_turn = self._pending_ref.end_turn
        self._commits += 1
        index = await control.branch_index()
        self._answer_coord = f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"
        if not self._in_task:
            output(self._commit_output())
        return f"[explorer] committed at `{self._answer_coord}`"

    def _commit_output(self) -> EmanationOutput:
        note = self._commit_note
        assert note is not None
        title, body = note
        return self.new_output(
            self._act_state(),
            Message.new(
                tag="explorer_committed",
                attributes=self._act_attributes(coord=self._answer_coord),
            ).with_messages(
                Message.new(tag="title").with_content(title),
                *([Message.new(tag="body").with_content(body)] if body else []),
                Message.new(tag="coord").with_content(self._answer_coord),
            ),
        )

    def _main_commands(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> Callable[[Any], None]:
        def _install(channel: Any) -> None:
            @channel.build.command()
            async def reply(title: str, text__: str = "") -> str:
                """Ask the ego — a pending question; the task stays open and the loop waits.

                A turn ends with exactly one of `commit` or `reply`; the final assistant message
                is never read as either.

                :param title: one line naming what you need decided.
                :param text__: the context the ego needs to answer.
                """
                return self.record_reply(output, title, text__)

            @channel.build.command()
            async def commit(title: str, text__: str = "") -> str:
                """Record this research on the line — the deliverable.

                The note is what the ego receives at the turn's end. A turn ends with exactly one
                of `commit` or `reply`; `commit` closes the task.

                :param title: one line naming the record.
                :param text__: the research worth reading later.
                """
                return await self.record_commit(control, output, title, text__)

        return _install

    # ── one task ─────────────────────────────────────────────────────────────

    def _ask_anchor(self) -> DshSessionRef | None:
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
                tag="explorer_task_committed",
                attributes={
                    "owner": EXPLORER_OWNER,
                    "line": self._branch,
                    "topic": self._topic,
                    "scope": str(self._desk),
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
        self._reply = None
        self._commit_note = None
        self._committed = False
        self._answer_coord = ""
        self._in_task = True
        try:
            await self._commit_task(control, output)
            await session.inject([self._task_message()])
            for attempt in range(self._config.max_nudges + 1):
                result: DshRunResult = await session.steer([self._wake_message()])
                self._turn_number = result.turn
                if self._committed:
                    output(self._commit_output())
                    return
                if self._reply is not None:
                    output(self._pending_output())
                    return
                if attempt < self._config.max_nudges:
                    await session.inject([self._nudge_message()])
            # The loop closes with no explicit act: check once, and fall back to an automatic
            # commit whose note is drawn from the direction, so the ask never stays unanswered.
            title, body = _split_first_line(self._task)
            await self.record_commit(control, output, title or "direction", body)
            if self._committed:
                output(self._commit_output())
                return
            self._emit_incomplete(output)
        finally:
            self._in_task = False

    def _task_message(self) -> Message:
        return Message.new(
            tag="explorer_direction",
            attributes={
                "from": "ego",
                "owner": EXPLORER_OWNER,
                "line": self._branch,
                "coord": self._ask_coord,
                "scope": str(self._desk),
                "mailbox": _emanation_address(self._info.kind, self._info.name),
                "commits": str(self._line_commits()),
            },
        ).with_content(self._task)

    def _wake_message(self) -> Message:
        return Message.new(tag="explorer_wake").with_content(
            "continue — the direction is in the inputs above"
        )

    def _nudge_message(self) -> Message:
        missing = []
        if self._reply is None:
            missing.append("reply")
        if not self._committed:
            missing.append("commit")
        return Message.new(
            tag="explorer_nudge",
            attributes={"missing": ",".join(missing)},
        ).with_content(
            "This turn closed with neither a commit nor a reply: "
            + " and ".join(missing)
            + " missing. A turn ends with exactly one of them — `commit` when the research is "
            "delivered, `reply` when the ego must answer something. Call the missing one; use "
            "wait_next only after it."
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
                tag="explorer_incomplete",
                attributes={
                    "owner": EXPLORER_OWNER,
                    "line": self._branch,
                    "topic": self._topic,
                    "scope": str(self._desk),
                    "missing": ",".join(missing),
                    "commits": str(self._line_commits()),
                },
            ).with_content(
                "the task ended without " + " and ".join(missing)
                + "; the ask stays on the line without an answer"
            ),
        ))

    # ── the line ─────────────────────────────────────────────────────────────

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
        return self._pending_ref

    async def _open_line(self, module: "ExplorerModule") -> MementoControl:
        control = module.mementos.control(
            EXPLORER_OWNER,
            self._branch,
            or_create=True,
            read=self._read_commit(module.connection),
            commit_anchor=self._commit_anchor,
            logger=module.logger,
        )
        async with control:
            await control.ensure_branch(
                description=self._topic,
                metatype="explorer",
                metadata=self._scope_metadata(),
            )
        self._total, self._latest = await control.branch_stats()
        return control

    def _scope_metadata(self) -> dict[str, str]:
        return {
            "workspace": str(self._desk),
            "scope_root": EXPLORER_OWNER,
            "scope_key": self._info.name,
        }

    def _replay_metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "emanation": {
                "kind": self._info.kind,
                "name": self._info.name,
                "target": str(self._desk),
            },
            "topic": self._topic,
            "commits": self._line_commits(),
        }
        if self._fork_anchor is not None:
            metadata["fork"] = self._fork_anchor.model_dump(mode="json")
        return metadata

    @staticmethod
    def _read_commit(connection: DshConnection) -> Callable[[Any], Awaitable[str]]:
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

    def _channels(self, module: "ExplorerModule", control: MementoControl) -> list[Channel]:
        channels: list[Channel] = []
        if self._journal is not None:
            channels.append(build_journal_channel(self._journal))
        channels.append(module.ground_channel(self._desk))
        channels.append(control.as_channel(
            cross_owner=True,
            commit=False,
            chat=False,
            branch_admin=False,
            latest_title=True,
            description=(
                f"History of this research line — line `{self._branch}` of owner "
                f"`{EXPLORER_OWNER}`, {self._total} commit(s)"
                f"{f', latest {self._latest}' if self._latest else ''}. Read any owner or "
                "branch here; writing this line is the explorer's `commit` act alone."
            ),
        ))
        return channels

    # ── the words ────────────────────────────────────────────────────────────

    def _motive_messages(self) -> list[Message]:
        marks = []
        if self._ask_coord:
            marks.append(f"ask `{self._ask_coord}`")
        if self._answer_coord:
            marks.append(f"answer `{self._answer_coord}`")
        committed = f"; last {', '.join(marks)}" if marks else ""
        mailbox = _emanation_address(self._info.kind, self._info.name)
        text = (
            f"line: `{self._branch}` (owner `{EXPLORER_OWNER}`), "
            f"{self._line_commits()} commit(s){committed}\n"
            f"about: {self._topic}\n"
            f"desk: {self._desk}\n"
            f"mailbox: {mailbox}"
        )
        return [Message.new(
            tag="explorer_motive",
            attributes={
                "name": self._branch,
                "about": self._topic,
                "path": str(self._desk),
                "branch": self._branch,
                "mailbox": mailbox,
                "commits": str(self._line_commits()),
            },
        ).with_content(text)]

    def _reminder_paragraphs(self) -> list[str]:
        """The explorer's own paragraphs — the frame is the transport's, written once."""
        journal = ", and `journal` (the shared temporal face)" if self._journal is not None else ""
        body = (
            "Body: the `messagebox` read/send face is visible; `ground` (the desk's field) and "
            "`memento` (this line's history)"
            + journal
            + " are gated — mount one before using it."
        )
        paragraphs = [
            (
                f"Line: `{self._branch}` (owner `{EXPLORER_OWNER}`); the ego reads it through "
                "memento. The line's notice carries its name and latest commit; this round's "
                "direction is a `task` commit on the line. Earlier rounds live on that line and "
                "on the desk, not in this conversation."
            ),
            (
                "Desk: the ground you stand in. Reads reach the whole project; writes stop at "
                "the desk. Keep material here — short-lived notes and persistent artifacts — "
                "and edit its `GROUND.md` freely; it is the face your next session wakes in."
            ),
            body,
            (
                "A direction arrives as an <inputs> message; an <explorer_wake> message only "
                "opens the turn. Anything else in this conversation is a human speaking to us, "
                "not a direction from the ego."
            ),
            (
                "A turn has two explicit acts; neither is the final assistant message, and a turn "
                "ends with exactly one of them:\n"
                "- `commit(title, text__)`: the deliverable — it writes this line, and its note is "
                "what the ego receives at the turn's end. It closes the turn.\n"
                "- `reply(title, text__)`: a pending question — it does not touch the line; the "
                "round stays open and the loop waits for the ego's answer.\n"
                "If the loop nudges us, neither was called: call the one this turn needed. "
                "wait_next ends the turn; it does not substitute for commit or reply."
            ),
            (
                "A message from the ego arrives on the messagebox account as a "
                "<messagebox_message> input carrying its sender's address; reply with "
                "`send(room=<sender>, text__=…)` when it needs an answer. It is a message, not "
                "a direction."
            ),
        ]
        paragraphs.append(
            "We may receive further directions while this run is parked. If none comes, the run "
            "ends and this conversation is archived; the line and the desk, not this "
            "conversation, are the memory across rounds."
        )
        return paragraphs

    def _park_text(self) -> str:
        marks = []
        if self._ask_coord:
            marks.append(f"ask `{self._ask_coord}`")
        if self._answer_coord:
            marks.append(f"answer `{self._answer_coord}`")
        where = ", ".join(marks) if marks else "no record this round"
        return (
            f"[explorer] direction done; `{self._branch}` — {where}, line "
            f"{self._line_commits()} commit(s). Parked for up to "
            f"{self._config.idle_timeout:g}s — call `explore` with the same name to continue; "
            "if nobody comes, this run ends and its conversation is archived."
        )

    def _take_nowait(self) -> tuple[str, DshSessionRef | None] | None:
        try:
            return self._inbox.get_nowait()
        except asyncio.QueueEmpty:
            return None


# ── the module ───────────────────────────────────────────────────────────────


class ExplorerModule(AbsEmanationModule[ExplorerLoop]):
    """The explorer kind's custody: one live loop per topic, a desk, and the pointer surface."""

    def __init__(
            self,
            *,
            meta: EmanationMeta,
            connection: DshConnection,
            context: DoloresContext,
            mementos: DoloresMementoManager,
            journal: DoloresJournal | None = None,
            config: ExplorerConfig | None = None,
            ego_state: "EgoState | None" = None,
            container: object | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(
            meta=meta, connection=connection, context=context, logger=logger,
            container=container,
        )
        self._mementos = mementos
        self._journal = journal
        self._config = config or ExplorerConfig()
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
    def mementos(self) -> DoloresMementoManager:
        return self._mementos

    @property
    def journal(self) -> DoloresJournal | None:
        return self._journal

    @property
    def config(self) -> ExplorerConfig:
        return self._config

    @property
    def ego_state(self) -> "EgoState | None":
        return self._ego_state

    # ── topic rules ──────────────────────────────────────────────────────────

    def validate_topic(self, topic: str) -> str:
        return topic_name(topic)

    def live_for(self, name: str) -> ExplorerLoop | None:
        """A run on this topic — queued or running; both can take another task."""
        for bucket in (self._running_loops, self._pending_loops):
            loop = bucket.get(name)
            if isinstance(loop, ExplorerLoop):
                return loop
        return None

    # ── the line and its desk ────────────────────────────────────────────────

    async def create_line(self, name: str, description: str = "") -> tuple[str, Path]:
        """Create the line and its desk when absent; write the desk's default GROUND.md."""
        branch_name = topic_name(name)
        control = self.mementos.control(
            EXPLORER_OWNER, branch_name, or_create=True, logger=self._logger,
        )
        async with control:
            branch = await control.ensure_branch(
                description=(description or branch_name).strip() or branch_name,
                metatype="explorer",
                metadata={
                    "scope_root": EXPLORER_OWNER,
                    "scope_key": branch_name,
                },
            )
        desk = branch.path / "ground"
        desk.mkdir(parents=True, exist_ok=True)
        ground = desk / "GROUND.md"
        if not ground.is_file():
            ground.write_text(EXPLORER_DESK_GROUND, encoding="utf-8")
        return branch.ref.name, desk

    async def create(self, name: str, description: str) -> str:
        """Create a research line — its memento branch, description and desk."""
        try:
            branch_name = topic_name(name)
        except ValueError as error:
            return f"[explorer] {error}"
        text = (description or "").strip()
        if not text:
            return "[explorer] the description must not be empty"
        try:
            branch, desk = await self.create_line(name, text)
        except Exception as error:
            return f"[explorer] could not create `{branch_name}`: {error}"
        return (
            f"[explorer] line `{branch}`: {text}; desk `{desk}`; "
            f"mailbox `{self.mailbox_address(branch)}`"
        )

    async def _line_info(self, branch_name: str) -> tuple[str, Path] | None:
        """The existing line's description and desk, or None when there is no active line."""
        memento = self._mementos.get(EXPLORER_OWNER, or_create=True)
        branch = await memento.aget_branch(branch_name, archived=False)
        if branch is None:
            return None
        return (branch.meta().description or branch_name), branch.path / "ground"

    # ── the ego's verbs ──────────────────────────────────────────────────────

    def task_ref(self) -> DshSessionRef | None:
        """The ego turn proposing this task — the ask's readable span."""
        state = self._ego_state
        if state is not None and state.session_id:
            turn = state.turn_in_flight or state.turn
            if turn and turn > 0:
                return DshSessionRef(
                    session_id=state.session_id,
                    start_turn=max(turn - 1, 0),
                    end_turn=turn,
                )
        return None

    async def explore(self, name: str, direction: str) -> str:
        """Fork a session loop for the line when none is alive, or feed the live one."""
        try:
            branch_name = topic_name(name)
        except ValueError as error:
            return f"[explorer] {error}"
        text = (direction or "").strip()
        if not text:
            return "[explorer] the direction must not be empty"
        live = self.live_for(branch_name)
        if live is not None:
            if not live.feed(text, ask_ref=self.task_ref()):
                return f"[explorer] `{live.unique_name}` is closing; call `explore` again after it ends"
            where = "woke it from its park" if live.parked else "it will run after the current round"
            return (
                f"[explorer] fed `{live.unique_name}`; {where}; line `{live.branch}`; "
                f"desk `{live.desk}`"
            )
        line = await self._line_info(branch_name)
        if line is None:
            return (
                f"[explorer] no line `{branch_name}` — call `create(name, description)` first"
            )
        description, desk = line
        desk.mkdir(parents=True, exist_ok=True)
        info = self.meta.new_info(
            branch_name,
            description=f"explorer: {description} — line {branch_name}",
        )
        loop = ExplorerLoop(
            info=info,
            topic=description,
            branch=branch_name,
            desk=desk,
            project_home=self._ctx.project_home,
            ghost_home=self._ctx.ghost_home,
            config=self._config,
            journal=self._journal,
        )
        loop.feed(text, ask_ref=self.task_ref())
        receipt = await self.add(loop)
        return (
            f"{receipt}; line `{branch_name}`; desk `{desk}`; "
            f"mailbox `{self.mailbox_address(branch_name)}`"
        )

    async def archive(self, topic: str) -> str:
        """Close the line; the desk stays readable under the branch directory."""
        try:
            name = self.validate_topic(topic)
        except ValueError as error:
            return f"[explorer] {error}"
        desk: Path | None = None
        live = self.live_for(name)
        if live is not None:
            desk = live.desk
            try:
                await self.stop(name, "the research line was archived")
            except Exception as error:
                return f"[explorer] could not stop `{live.unique_name}`: {error}"
        memento = self._mementos.get(EXPLORER_OWNER, or_create=True)
        try:
            async with memento:
                known = {ref.name for _, ref in await memento.alist_branch_entries()}
                if name not in known:
                    return f"[explorer] no line `{name}`; nothing to archive"
                branch = await memento.aget_branch(name)
                if branch is not None:
                    desk = branch.path / "ground"
                await memento.async_archive_branch(name)
        except Exception as error:
            self._logger.warning("explorer: archiving the line %s failed", name, exc_info=True)
            return f"[explorer] archive failed for `{name}`: {error}"
        where = f"; the desk stays at `{desk}`" if desk is not None else ""
        return f"[explorer] archived `{name}`{where}"

    # ── the pointer surface ──────────────────────────────────────────────────

    def mailbox_address(self, name: str) -> str:
        return _emanation_address(self.meta.kind(), name)

    def _branch_dir(self, ref) -> Path:
        """The branch's own directory — derived from the owner root and the branch id."""
        root = self._mementos.get(EXPLORER_OWNER, or_create=True).root
        return root / "branches" / ref.branch_id

    async def _ref_for(
            self,
            index: int,
            ref,
            active: bool,
            branch: "AioBranch | None",
    ) -> EmanationRef:
        metadata = branch.meta().metadata if branch is not None else {}
        branch_dir = branch.path if branch is not None else self._branch_dir(ref)
        desk = branch_dir / "ground"
        commits = await branch.acommits() if branch is not None else []
        last = commits[-1] if commits else None
        coord = f"{index}-{last.seq}" if last is not None else ""
        anchor: dict[str, Any] | None = None
        if last is not None:
            payload = last.metadata or {}
            raw = payload.get("fork") or payload.get("ref")
            if isinstance(raw, dict):
                anchor = raw
        live = self._running_loops.get(ref.name)
        queued = self._pending_loops.get(ref.name)
        if isinstance(live, ExplorerLoop):
            state = "parked" if live.parked else "running"
        elif isinstance(queued, ExplorerLoop):
            state = "queued"
        elif active:
            state = "idle"
        else:
            state = "archived"
        topic = (ref.description or "").strip() or str(metadata.get("scope_key") or ref.name)
        return EmanationRef(
            info=self.meta.new_info(ref.name, description=topic),
            state=state,
            branch=ref.name,
            branch_index=index,
            branch_id=ref.branch_id,
            branch_dir=str(branch_dir),
            workspace=str(desk),
            mailbox=self.mailbox_address(ref.name),
            coord=coord,
            anchor=anchor,
        )

    async def ref(self, topic: str) -> EmanationRef | None:
        """One topic's pointer — the durable coordinates of a line, live or archived."""
        try:
            name = self.validate_topic(topic)
        except ValueError:
            return None
        memento = self._mementos.get(EXPLORER_OWNER, or_create=True)
        branch = await memento.aget_branch(name, archived=True)
        if branch is None:
            return None
        total, rows = await memento.alist_branch_catalog(limit=None)
        for index, ref, active in rows:
            if ref.branch_id == branch.ref.branch_id:
                return await self._ref_for(index, ref, active, branch)
        return None

    async def refs(self, limit: int = 12) -> list[EmanationRef]:
        """Every topic line, archived included — the pull-only pointer list.

        The catalog is creation-ordered; the display wants the newest rows, so the page is
        sliced from the tail. ``limit <= 0`` means the whole catalog (the caller asked for it).
        """
        memento = self._mementos.get(EXPLORER_OWNER, or_create=True)
        total, rows = await memento.alist_branch_catalog(limit=None)
        if limit and limit > 0 and len(rows) > limit:
            rows = rows[-limit:]
        refs: list[EmanationRef] = []
        for index, ref, active in rows:
            branch = await memento.aget_branch_by_index(index)
            try:
                refs.append(await self._ref_for(index, ref, active, branch))
            except Exception:
                self._logger.warning(
                    "explorer: cannot read the pointer for %s", ref.name, exc_info=True,
                )
        live = {
            name
            for bucket in (self._running_loops, self._pending_loops)
            for name in bucket
        }
        refs.sort(key=lambda item: (item.info.name not in live, -item.branch_index))
        return refs

    async def describe_explorers(self, limit: int = 12) -> str:
        """The `meta` command's body — one row per topic, no notice cost."""
        memento = self._mementos.get(EXPLORER_OWNER, or_create=True)
        total, rows = await memento.alist_branch_catalog(limit=None)
        if not rows:
            return "no explorer line yet — call `create(name, description)` then `explore(name, direction)`"
        refs = await self.refs(limit=limit)
        lines = [f"explorers (owner `{EXPLORER_OWNER}`) — {total} line(s):"]
        for ref in refs:
            anchor = ""
            if ref.anchor:
                session = str(ref.anchor.get("session_id") or "")[:8]
                turn = ref.anchor.get("turn") or ref.anchor.get("end_turn") or ""
                if session:
                    anchor = f" · fork {session}/t{turn}"
            last = f" · last {ref.coord}" if ref.coord else ""
            lines.append(
                f"  {ref.state}  explorer/{ref.info.name} · line `{ref.branch}` "
                f"#{ref.branch_index} · dir {ref.branch_dir} · desk {ref.workspace} · "
                f"mailbox {ref.mailbox}{last}{anchor}"
            )
        if total > len(refs):
            lines.append(f"  … {total - len(refs)} more (pass limit=…)")
        return "\n".join(lines)

    # ── the channel ──────────────────────────────────────────────────────────

    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        @channel.build.command()
        async def create(name: str, description: str) -> str:
            """Create a research line — a name, a description, and its desk.

            A line is one long-lived research subject: `name` is its memento branch and its
            address, `description` is its one-line label. Call `create` once, then use
            `explore(name, direction)` for every round. The desk is `<branch>/ground`.

            :param name: the line's name; spaces become dashes.
            :param description: one line on what this research line is for.
            """
            return await self.create(name, description)

        @channel.build.command()
        async def explore(name: str, text__: str) -> str:
            """Give a research line its next direction; fork a loop if none is alive.

            Each call with no live loop forks a new session loop from your next step edge;
            while a loop is alive the direction is fed to it. The direction is only a
            direction — shared context is inherited from you, do not restate it. The body
            writes only its desk; it reads the whole project. Its answer is a commit on the
            line and arrives as an output, never as this receipt.

            The direction is the tag's own text (`<explore name="...">where to go</explore>`),
            not an attribute.

            :param name: the line's name, as `create` named it.
            :param text__: the direction — a line or two on where this round should go.
            """
            return await self.explore(name, text__)

        @channel.build.command()
        async def archive(name: str) -> str:
            """Close a research line — the explicit ending.

            The live run is stopped and the line is archived; the desk stays on disk under the
            branch directory, so the material is not lost. Nothing forces it: an idle line is
            simply history, and `meta` lists what has been touched.

            :param name: the line's name, the same address `create` takes.
            """
            return await self.archive(name)

        @channel.build.command()
        async def meta(limit: int = 12) -> str:
            """List every explorer line — the pull-only pointer surface.

            One row per topic: state, address, memento line and branch ordinal, branch directory,
            desk, message-box account, latest coordinate and fork anchor. The notice does not
            carry any of this; call `meta` when you need a desk or want to review the line.

            :param limit: at most how many newest lines to list.
            """
            return await self.describe_explorers(limit)

        return channel

    # ── body channels ────────────────────────────────────────────────────────

    def _emanation_session_kwargs(self) -> dict[str, Any]:
        """The desk is the session's workspace; its default face is the desk template."""
        return {"workspace_ground_template": EXPLORER_DESK_TEMPLATE}

    def ground_channel(self, desk: Path) -> Channel:
        from ghoshell_moss.channels.ground_channel import new_ground_channel

        return new_ground_channel(
            desk,
            boundary=self._ctx.ghost_home,
            name="ground",
            description=(
                f"The desk's cognitive field ({desk}) — `render` draws the face of a position "
                "under it."
            ),
            template=EXPLORER_DESK_TEMPLATE,
        )

# ── the declaration ──────────────────────────────────────────────────────────


class ExplorerEmanation(EmanationMeta):
    """A research line with a desk of its own — one topic, one memento line, one workspace."""

    default_child: bool = Field(
        default=True,
        description=(
            "Load this kind at boot and keep its channel in the default child set. A kind "
            "without it is listed in the notice until `load`."
        ),
    )
    description: str = Field(
        default=(
            "A research line with a desk of its own — a topic, a memento line, and a workspace "
            "under the ghost home. It reads the whole project and writes only its desk; its "
            "answer is a commit on the line."
        ),
        description="Why/when the ego should use this kind.",
    )
    ego_instruction: str = Field(
        default=(
            "## Explorer (research with a desk)\n"
            "\n"
            "`create(name, description)` opens a research line — its memento branch and its "
            "desk. `explore(name, direction)` gives it a direction: when no loop is alive on "
            "the line it forks a session loop from your next step edge; when a loop is alive "
            "the direction is fed to it. `archive(name)` closes the line; the desk stays. "
            "`meta(limit=12)` is the pull-only pointer surface.\n"
            "\n"
            "A direction is only a direction — shared context is inherited by the fork, do not "
            "restate it. The body reads the whole project and writes only its desk. On its "
            "`memento` channel the line's name and latest commit (the direction) are in the "
            "notice. The mailbox account is `emanation/explorer/<name>`: a message sent to "
            "that inbox arrives as an input when the loop idles; reply with "
            "`send(room=<sender>)`.\n"
            "\n"
            "The desk is durable — its files and its `GROUND.md` survive every session, and "
            "the run's epoch renders the desk ground as its opening face. Keep material on "
            "the desk rather than in the conversation.\n"
            "\n"
            "The line is the research record across sessions; read it through memento (owner "
            "`explorer`). A turn ends with exactly one explicit act: `commit(title, text__)` is "
            "the deliverable; `reply(title, text__)` is a pending question the next `explore` "
            "answers. If neither is called the loop nudges, and finally commits a note drawn "
            "from the direction.\n"
            "\n"
            "The desk and the line are long-lived. Do not archive a line because one round is "
            "done; archive only when the subject is closed for good."
        ),
        description="How to use this kind's channel.",
    )

    def factory(self, container) -> ExplorerModule:
        from ghoshell_moss.contracts.logger import get_moss_logger
        from ghoshell_moss.ghosts.dolores._ego import EgoState
        from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

        store = container.force_fetch(DoloresConfigStore)
        return ExplorerModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
            mementos=container.force_fetch(DoloresMementoManager),
            journal=container.force_fetch(DoloresJournal),
            config=store.get_or_create(ExplorerConfig()),
            ego_state=container.get(EgoState),
            container=container,
            logger=get_moss_logger(),
        )


explorer = ExplorerEmanation()
