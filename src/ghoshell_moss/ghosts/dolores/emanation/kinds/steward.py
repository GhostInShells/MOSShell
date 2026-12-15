"""The steward kind — one ego delegate per ground field.

A **field** is a directory that carries a `GROUND.md` and is worth long-term care: its ground, its
files, its history. The steward is the ego's delegate for that field — it reads it, answers about
it, and edits it when the ego asks. It has no goal of its own, which is why it is not an agent.

Three objects, in the shape every kind has:

- **field** — the domain. Identity = the directory relative to its home (the same arithmetic a
  worker's scope uses), so a copied project or a moved ghost home keeps the same line.
- **session** — one dsh session, opened by the first `ask`, closed by the ttl. Never resumed: a
  wake re-reads the epoch (the field's ground plus the line's commits), which is what keeps a
  steward's understanding current instead of warm and stale.
- **line** — the field's memento branch (owner `steward`), the record of who changed what.

**Authorization is liveness.** A field is delegated exactly while a steward for it exists — the
line on the branch list *is* the delegation — and it returns to the ego on `retire`. There is no
lease and no permission table, because the ego is the only scheduler and two writers cannot be
started at once.

The steward is driven; it never drives itself. Whatever needs to wake it at a time belongs on the
driver side (the ego's own timetable), not to the steward.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection, DshSessionAnchor, DshSessionRef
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
from ghoshell_moss.ghosts.dolores.emanation.scope import (
    branch_name,
    instance_name,
    normalize_scope,
    scope_conflict,
    scope_key,
    scope_metadata,
)
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager, MementoControl
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_moss.ghosts.dolores.journal.contract import DoloresJournal

__all__ = [
    "STEWARD_OWNER",
    "StewardConfig",
    "StewardEmanation",
    "StewardLoop",
    "StewardModule",
    "field_branch",
    "field_instance",
    "normalize_field",
]

STEWARD_OWNER = "steward"
"""Memento owner that holds every steward line."""

_FIELD_PREFIX = "steward field: "
"""The line's description prefix. The scope key follows it, so the branch list is invertible."""

_TITLE_LIMIT = 80


# ── field identity ───────────────────────────────────────────────────────────


def normalize_field(raw: str, project_home: Path, ghost_home: Path | None = None) -> Path:
    """Resolve a field address: the project home first, then the ghost home.

    A ghost field is addressed the way a reader says it — ``journal/``, not the full path — so a
    relative path that does not exist under the project is retried under the ghost home. The
    result is only a path; existence and eligibility are checked by the module.
    """
    path = normalize_scope(raw, project_home)
    if path.exists() or ghost_home is None:
        return path
    alternative = normalize_scope(raw, ghost_home)
    return alternative if alternative.exists() else path


def field_branch(field: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """The field's line name — stable across runs, host copies, and moved homes."""
    return branch_name(STEWARD_OWNER, field, project_home, ghost_home)


def field_instance(field: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """The live instance's address half — also the label the ego reads in notices."""
    return instance_name(field, project_home, ghost_home)


# ── the words ────────────────────────────────────────────────────────────────


@dataclass
class Said:
    """One thing the steward said to the ego — a title and its body."""

    title: str
    body: str


def note_text(title: str, body: str) -> str:
    """A line commit's note: the title, then the body when there is one."""
    text = title.strip()
    if body.strip():
        text = f"{text}\n\n{body.strip()}"
    return text


# ── config ───────────────────────────────────────────────────────────────────


class StewardConfig(ConfigType):
    """The steward kind's knobs — how long a session lives, and how deep it thinks."""

    owner: str = Field(default=STEWARD_OWNER, description="Memento owner of every steward line.")
    ttl: float = Field(
        default=1800.0,
        description="Seconds a session stays open after its last turn. A new ask resets it.",
    )
    effort: str = Field(default="high", description="Thinking depth; empty inherits the ego's.")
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
        description="Text that replaces a compacted surface; empty uses the session's own.",
    )
    max_nudges: int = Field(
        default=1,
        description="How many times a turn may be nudged for its missing act before giving up.",
    )
    automation_min_interval: float = Field(
        default=60.0,
        description=(
            "Seconds between two asks an automation may drive on one field. A runaway loop "
            "must not be able to spend the day's budget in a minute."
        ),
    )

    @classmethod
    def conf_name(cls) -> str:
        return "steward"


# ── the run ──────────────────────────────────────────────────────────────────


class StewardLoop(EmanationLoop):
    """One steward session, from the first ask to the ttl.

    The loop owns what a run holds: the line, the transport, and the queue of asks that arrives
    while it is open. It ends when nothing has been asked for `ttl` seconds — a session is a
    warm window, not an identity; the line is the identity.
    """

    def __init__(
            self,
            *,
            info: EmanationInfo,
            field: Path,
            project_home: Path,
            ghost_home: Path | None,
            config: StewardConfig,
            ttl: float | None = None,
            first: str,
    ) -> None:
        self._info = info
        self._field = field
        self._project_home = Path(project_home)
        self._ghost_home = ghost_home
        self._config = config
        self._ttl = config.ttl if ttl is None else float(ttl)
        self._run_id = f"{info.unique_name}#{uuid.uuid4().hex[:8]}"
        self._branch = field_branch(field, self._project_home, ghost_home)
        self._asks: asyncio.Queue[str] = asyncio.Queue()
        self._asks.put_nowait(first)
        self._session: EmanationSession | None = None
        self._control: MementoControl | None = None
        self._connection: DshConnection | None = None
        self._closed = False
        self._working = False
        self._turn_number: int = 0
        self._committed_turn = 0
        self._pending_ref: DshSessionRef | None = None
        self._total = 0
        self._latest = ""
        # One turn's explicit acts. `answer` speaks and leaves no anchor; `commit` writes the
        # line and speaks. Neither is read out of the final assistant message.
        self._journal: DoloresJournal | None = None
        self._answer: Said | None = None
        self._commit_note: Said | None = None
        self._committed = False
        self._coord = ""

    # ── identity ─────────────────────────────────────────────────────────────

    @property
    def id(self) -> str:
        return self._run_id

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def field(self) -> Path:
        return self._field

    @property
    def branch(self) -> str:
        return self._branch

    def state_notice(self) -> str:
        if self._closed:
            return ""
        phase = "progress" if self._working else "idled"
        return f"{phase} — {self._field}; line {self._branch}, {self._line_commits()} commit(s)"

    @property
    def session(self) -> EmanationSession:
        if self._session is None:
            raise AttributeError(f"{self.unique_name} has no open session")
        return self._session

    def validate_against(self, module: EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")
        if not isinstance(module, StewardModule):
            raise TypeError("a steward loop runs only in a steward module")
        module.validate_field(self._field)

    # ── feeding ──────────────────────────────────────────────────────────────

    def feed(self, text: str) -> None:
        """Hand one ask to the open session. Returns at once: the loop drives the turn."""
        self._asks.put_nowait(text)

    def _line_commits(self) -> int:
        return self._total

    # ── the run ──────────────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, StewardModule):
            raise TypeError("a steward loop runs only in a steward module")
        self._journal = module.journal
        control = await self._open_line(module)
        channels = self._channels(module, control)
        session = await module.new_emanation_session(
            name=self._info.name,
            description=(
                f"steward of {scope_key(self._field, self._project_home, self._ghost_home)} — "
                f"line {self._branch}, {self._line_commits()} commit(s)"
            ),
            reminder=self.reminder_paragraphs(),
            anchor=anchor,
            # The field is the sandbox cwd (the one write root) and the workspace this session is
            # attached to — a steward is the one kind that owns a dsh panel workspace.
            workspace=self._field,
            writable=self._field,
            main_commands=self._main_commands(control, output),
            channels=channels,
            epoch_context={"steward_field": self._motive_messages},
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
                        text = await self._next_ask()
                        if text is None:
                            return
                        await self._one_ask(text, output)
                finally:
                    # The ttl expiring is the run ending, and a run that ends puts its
                    # conversation away: the next ask builds a new session either way.
                    await self._settle(session)
        finally:
            self._closed = True
            self._session = None

    async def _next_ask(self) -> str | None:
        """Wait for the next ask, or for the ttl. The clock only runs while nothing is in flight."""
        try:
            return await asyncio.wait_for(self._asks.get(), timeout=self._ttl)
        except TimeoutError:
            return None

    async def _one_ask(self, text: str, output: Callable[[EmanationOutput], None]) -> None:
        """Deliver one ask as a moment, then drive turns until the steward closes it."""
        session = self._session
        assert session is not None
        self._answer = None
        self._commit_note = None
        self._committed = False
        self._working = True
        try:
            await session.inject([self._ask_message(text)])
            for attempt in range(self._config.max_nudges + 1):
                result = await session.steer([self._wake_message()])
                self._turn_number = result.turn or 0
                if self._committed:
                    output(self._commit_output())
                    return
                if self._answer is not None:
                    output(self._answer_output())
                    return
                if attempt < self._config.max_nudges:
                    await session.inject([self._nudge_message()])
            output(self.new_output(
                EmanationLoopState.idled,
                Message.new(tag="steward_incomplete").with_content(
                    "This turn closed with neither an answer nor a commit; nothing reached the "
                    "ego. The next ask opens a fresh turn."
                ),
            ))
        finally:
            self._working = False

    # ── acts ─────────────────────────────────────────────────────────────────

    def answer(self, output: Any, title: str, body: str = "") -> str:
        """Say something without touching the line — a read answer leaves no anchor."""
        clean = (title or "").strip()[:_TITLE_LIMIT]
        if not clean:
            return "[steward] answer needs a one-line title"
        self._answer = Said(title=clean, body=(body or "").strip())
        if not self._working:
            # Between asks, a human is talking to us: speak now instead of at the turn's end.
            output(self._answer_output())
        return "[steward] answered"

    async def commit(
            self,
            control: MementoControl,
            output: Any,
            title: str,
            body: str = "",
    ) -> str:
        """Record a change to the field on its line — and say so.

        Only when the field's files were actually edited: a read that changed nothing must not
        leave an anchor behind, or the line fills with noise and stops being a history.
        """
        clean = (title or "").strip()[:_TITLE_LIMIT]
        if not clean:
            return "[steward] commit needs a title"
        self._pending_ref = await self._cut_ref()
        if self._pending_ref is None:
            return "[steward] commit skipped: no new span since the last record"
        async with control:
            ref = await control.commit(
                note_text(clean, body), op="maintain", metadata=self._metadata(),
            )
        if ref is None:
            return "[steward] commit skipped: the line refused the write"
        self._committed = True
        self._commit_note = Said(title=clean, body=(body or "").strip())
        self._committed_turn = self._pending_ref.end_turn
        index = await control.branch_index()
        self._coord = f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"
        if not self._working:
            output(self._commit_output())
        return f"[steward] committed at `{self._coord}`"

    def _answer_output(self) -> EmanationOutput:
        said = self._answer
        assert said is not None
        return self.new_output(
            EmanationLoopState.idled,
            Message.new(
                tag="steward_answer",
                attributes={"from": "steward", "field": str(self._field), "line": self._branch},
            ).with_messages(
                Message.new(tag="title").with_content(said.title),
                *([Message.new(tag="body").with_content(said.body)] if said.body else []),
            ),
        )

    def _commit_output(self) -> EmanationOutput:
        said = self._commit_note
        assert said is not None
        return self.new_output(
            EmanationLoopState.idled,
            Message.new(
                tag="steward_committed",
                attributes={
                    "from": "steward",
                    "field": str(self._field),
                    "line": self._branch,
                    "coord": self._coord,
                    "commits": str(self._line_commits()),
                },
            ).with_messages(
                Message.new(tag="title").with_content(said.title),
                *([Message.new(tag="body").with_content(said.body)] if said.body else []),
                Message.new(tag="coord").with_content(self._coord),
            ),
        )

    def _main_commands(self, control: MementoControl, output: Any) -> Any:
        """The two explicit acts, mounted on the body's main channel."""

        def _install(channel: Any) -> None:
            @channel.build.command()
            async def answer(title: str, text__: str = "") -> str:
                """Say something to the ego — a read answer. It leaves no anchor on the line.

                A turn ends with exactly one of `answer` or `commit`. Use `answer` when you read
                the field and it did not change; the final assistant message is never read as one.

                The body is the tag's own text (`<answer title="...">body</answer>`), not an
                attribute: prose carries quotes and angle brackets often enough that escaping it
                by hand is a trap.

                :param title: one line naming what you found or decided.
                :param text__: the details worth reading now.
                """
                return self.answer(output, title, text__)

            @channel.build.command()
            async def commit(title: str, text__: str = "") -> str:
                """Record a change you made to the field — the line is the field's history.

                Call this only when you edited files inside the field. The note is what the ego
                receives, at the turn's end. A turn ends with exactly one of `answer` or `commit`.

                The body is the tag's own text (`<commit title="...">body</commit>`), not an
                attribute, for the same reason as `answer`.

                :param title: one line naming the change.
                :param text__: what changed and what it means.
                """
                return await self.commit(control, output, title, text__)

        return _install

    # ── the words ────────────────────────────────────────────────────────────

    def _ask_message(self, text: str) -> Message:
        return Message.new(
            tag="steward_ask",
            attributes={"from": "ego", "field": str(self._field), "line": self._branch},
        ).with_content(text)

    def _wake_message(self) -> Message:
        return Message.new(tag="steward_wake").with_content(
            "continue — the ego's ask is in the inputs above"
        )

    def _nudge_message(self) -> Message:
        return Message.new(tag="steward_nudge").with_content(
            "This turn closed with neither an answer nor a commit. A turn ends with exactly one "
            "of them — `answer` when nothing in the field changed, `commit` when you edited it. "
            "Call the missing one; use wait_next only after it."
        )

    def reminder_paragraphs(self) -> list[str]:
        """What only a steward can say; the session writes the frame around it.

        Public-internal: called when the run builds its session, and read by the tests so the
        words a steward is given can be checked without a live dsh.
        """
        latest = f", latest `{self._latest}`" if self._latest else ""
        return [
            (
                f"Field: `{self._field}` (line `{self._branch}`, owner `{self._config.owner}`, "
                f"{self._line_commits()} commit(s)). The ego reads that line through the memento "
                "channel with this owner; this body's `memento` child reads any owner and branch. "
                f"The line is written by your `commit` act alone. Earlier rounds are not in this "
                "conversation — they are on the line."
            ),
            (
                "We keep this field: its `GROUND.md` is the standing knowledge, and the files "
                "beside it are the domain. Facts about a directory live in that directory — "
                "never in a copy beside the trajectory."
            ),
            (
                "Body: gated children; mount one before using it — `ground` (this field's face), "
                f"`memento` (this line's history{latest})"
                + (", and `journal` (the shared temporal face)." if self._journal else ".")
            ),
            (
                "An ask arrives as an <inputs> moment; a <steward_wake> message only opens the "
                "turn. Anything else in this conversation is a human speaking to us, not the ego."
            ),
            (
                "A turn ends with exactly one explicit act; neither is the final assistant "
                "message:\n"
                "- `answer(title, text__)`: what you found or decided — no anchor, nothing changed.\n"
                "- `commit(title, text__)`: you edited files in this field — it writes the line and "
                "its note is what the ego receives. Use it only for real edits."
            ),
            (
                f"After the last ask the session stays open for {self._ttl:g}s, then it "
                "ends. The line, not this conversation, is what survives."
            ),
        ]

    def _motive_messages(self) -> list[Message]:
        """Epoch bucket: re-delivered after every compaction, so the field cannot be lost."""
        key = scope_key(self._field, self._project_home, self._ghost_home)
        return [Message.new(
            tag="steward_field",
            attributes={"path": str(self._field), "key": key, "branch": self._branch},
        ).with_content(
            f"field: {key}\n"
            f"path: {self._field}\n"
            f"line: `{self._branch}` (owner `{self._config.owner}`), "
            f"{self._line_commits()} commit(s)\n"
            "The field's GROUND.md is the standing knowledge; the ground channel renders it."
        )]

    # ── the line ─────────────────────────────────────────────────────────────

    async def _open_line(self, module: StewardModule) -> MementoControl:
        control = module.mementos.control(
            self._config.owner,
            self._branch,
            or_create=True,
            commit_anchor=self._commit_anchor,
            logger=module.logger,
        )
        async with control:
            await control.ensure_branch(
                description=f"{_FIELD_PREFIX}"
                f"{scope_key(self._field, self._project_home, self._ghost_home)}",
                metatype=STEWARD_OWNER,
                metadata=self._metadata(ttl=self._ttl),
            )
        self._total, self._latest = await control.branch_stats()
        return control

    def _metadata(self, *, ttl: float | None = None) -> dict[str, str]:
        data = scope_metadata(self._field, self._project_home, self._ghost_home)
        if ttl is not None:
            data["ttl"] = f"{ttl:g}"
        return data

    async def _commit_anchor(self) -> DshSessionRef | None:
        """The control's anchor hook — pure: the anchor is cut before the write block."""
        return self._pending_ref

    async def _settle(self, session: EmanationSession) -> None:
        """The run's last act: put its conversation away — ``settle_session``, one doctrine."""
        await settle_session(session, label=f"steward of {self._field}")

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

    # ── body channels ────────────────────────────────────────────────────────

    def _channels(self, module: StewardModule, control: MementoControl) -> list[Channel]:
        channels: list[Channel] = []
        if module.journal is not None:
            from ghoshell_moss.ghosts.dolores.channels.journal_channel import build_journal_channel

            channels.append(build_journal_channel(module.journal))
        channels.append(module.ground_channel(self._field))
        channels.append(control.as_channel(
            cross_owner=True,
            commit=False,
            chat=False,
            branch_admin=False,
            description=(
                f"History of this field — line `{self._branch}` of owner "
                f"`{self._config.owner}`, {self._total} commit(s)"
                f"{f', latest {self._latest}' if self._latest else ''}. Read any owner or branch "
                "here; writing this line is the steward's `commit` act alone."
            ),
        ))
        return channels


# ── the module ───────────────────────────────────────────────────────────────


AUTOMATION_FILENAME = "automation.py"
"""The one file a field may carry beside its line — the ego's own timetable for it."""


class AutomationContext:
    """The whole surface an automation gets — and the reason it cannot do harm.

    This is an API surface, not a sandbox: passing a narrow object does not stop Python from
    opening a file. What it does is leave every verb but one out, so the honest reading of an
    automation is "something that can cause work", never "something that can do it".
    """

    def __init__(
            self,
            module: StewardModule,
            key: str,
            field: Path,
            logger: logging.Logger,
    ) -> None:
        self._module = module
        self._key = key
        self._field = field
        self._logger = logger

    @property
    def key(self) -> str:
        """The field's portable identity — what `ask` takes."""
        return self._key

    @property
    def field(self) -> Path:
        """The field's directory. Reading is the whole point; writing would make a second writer."""
        return self._field

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    def now(self) -> float:
        return time.time()

    async def ask(self, text: str) -> str:
        """Send one message to this field's steward — the same verb the ego uses."""
        return await self._module.automation_ask(self._key, text)


@dataclass
class AutomationSlot:
    """One field's automation: the file's signature, its task, and how it last failed."""

    key: str
    field: Path
    source: Path | None = None
    mtime: float = 0.0
    task: asyncio.Task | None = None
    error: str = ""
    last_fire: float = 0.0

    @property
    def state(self) -> str:
        if self.source is None:
            return "off"
        if self.error:
            return "error"
        return "on"


@dataclass
class FieldRecord:
    """One governed field — what the branch list says, kept as the module's registry."""

    key: str
    path: Path
    branch: str
    ttl: float
    index: int = 0


class StewardModule(AbsEmanationModule[StewardLoop]):
    """The steward kind's custody: which fields are governed, and the three verbs."""

    def __init__(
            self,
            *,
            meta: EmanationMeta,
            connection: DshConnection,
            context: DoloresContext,
            mementos: DoloresMementoManager,
            journal: DoloresJournal | None = None,
            config: StewardConfig | None = None,
            container: object | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(
            meta=meta, connection=connection, context=context, logger=logger,
            container=container,
        )
        self._mementos = mementos
        self._journal = journal
        self._config = config or StewardConfig()
        self._fields: dict[str, FieldRecord] = {}
        self._loaded = False
        # Every field's automation, keyed by field key: created when the module opens, cleared
        # when it closes. One slot per field, so a broken one costs only its own field.
        self._automations: dict[str, AutomationSlot] = {}
        self._last_automation_ask: dict[str, float] = {}
        self._discard_output_hook: Callable[[], None] | None = None
        # ``_open`` runs before the base marks the module running, so automation reloads cannot
        # ask ``is_running``: they ask this, which is true exactly while the hooks are installed.
        self._automations_ready = False

    # ── what other hands read ────────────────────────────────────────────────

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
    def config(self) -> StewardConfig:
        return self._config

    @property
    def mementos(self) -> DoloresMementoManager:
        return self._mementos

    # ── the registry ─────────────────────────────────────────────────────────

    async def ensure_loaded(self) -> None:
        """Read the governed fields from the branch list — the line is the delegation.

        Public-internal: the module loads on its first verb, and another kind asks it to load
        before querying :meth:`governs` (a worker checking a directory before it enters).
        """
        if self._loaded:
            return
        self._loaded = True
        memento = self._mementos.get(self._config.owner, or_create=True)
        try:
            entries = await memento.alist_branch_entries()
        except Exception:
            self._logger.exception("steward: cannot read the branch list")
            return
        for index, ref in entries:
            try:
                branch = await memento.aget_branch(ref.name)
            except Exception:
                self._logger.warning("steward: branch %s unreadable", ref.name, exc_info=True)
                continue
            data = branch.meta().metadata if branch is not None else {}
            workspace = data.get("workspace")
            key = data.get("scope_key") or _field_from_description(ref.description)
            if not workspace or not key:
                continue
            ttl = _float(data.get("ttl"), self._config.ttl)
            self._fields[key] = FieldRecord(
                key=key, path=Path(workspace).resolve(), branch=ref.name, ttl=ttl, index=index,
            )

    def governed(self) -> list[Path]:
        """Every field with a steward — the hard check another kind asks before it enters."""
        return [record.path for record in self._fields.values()]

    def governs(self, path: Path) -> FieldRecord | None:
        for record in self._fields.values():
            if scope_conflict(record.path, path):
                return record
        return None

    def validate_field(self, field: Path) -> None:
        """What a field may be. Meaning, not permissions: a field is a directory somebody
        meant to keep — not the project root, not the whole ghost home, not a bare path.

        A missing ``GROUND.md`` is a debt, not a refusal: a newly established field often has
        its face still owed, and the first `ask` is where it gets written. The receipt says so.
        """
        if not field.is_dir():
            raise ValueError(f"field {field} is not a directory")
        project_home = Path(self._ctx.project_home).resolve()
        if field == project_home:
            raise ValueError("the project root cannot be one field — name the field you mean")
        ghost_home = Path(self._ctx.ghost_home).resolve()
        if field == ghost_home:
            raise ValueError("the whole ghost home cannot be one field — name the field you mean")
        other = self.governs(field)
        if other is not None and other.path != field:
            raise ValueError(
                f"{field} overlaps `{other.path}`, which already has a steward; "
                "one governor per subtree — retire that one first"
            )

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def _open(self) -> None:
        """Load the field registry, then every automation that belongs to it.

        The module is entered with its channel, and the steward channel is a sustain child, so
        this is the ghost's boot for automations. A broken file costs its own field.
        """
        await self.ensure_loaded()
        self._discard_output_hook = self.on_output(self._on_own_output)
        self._automations_ready = True

    async def __aenter__(self) -> Self:
        """Load automations *after* the base marks the module running.

        Their first act is usually an `ask`, and an ask has to be able to admit a run — starting
        them inside ``_open`` would race the flag that says this module may accept one.
        """
        module = await super().__aenter__()
        try:
            await self._load_automations()
        except Exception:
            self._logger.exception("steward: loading automations failed")
        return module

    async def _close(self) -> None:
        self._automations_ready = False
        discard, self._discard_output_hook = self._discard_output_hook, None
        if discard is not None:
            discard()
        await self._unload_automations()

    # ── automation ───────────────────────────────────────────────────────────

    async def _load_automations(self) -> None:
        for record in list(self._fields.values()):
            self._automations.setdefault(
                record.key, AutomationSlot(key=record.key, field=record.path),
            )
            await self.refresh_automation(record.key)

    async def _unload_automations(self) -> None:
        for slot in list(self._automations.values()):
            await self._unload_one(slot)
        self._automations.clear()
        self._last_automation_ask.clear()

    async def _automation_path(self, record: FieldRecord) -> Path | None:
        """Where a field's automation would live — the directory its line owns."""
        try:
            control = self._mementos.control(
                self._config.owner, record.branch, or_create=False, logger=self._logger,
            )
            return (await control.branch_path()) / AUTOMATION_FILENAME
        except Exception:
            self._logger.warning(
                "steward: cannot resolve the line directory of %s", record.key, exc_info=True,
            )
            return None

    async def refresh_automation(self, key: str) -> None:
        """Reconcile one field's automation with what is on disk — by signature, not by clock.

        Public-internal: the module calls it when it opens, after a run's turn, and on retire;
        the tests call it directly to prove a rewritten file is picked up.

        Called when the module opens, when a field is retired, and after every turn that field's
        run publishes. So a steward that edits its own `automation.py` sees the change take
        effect at the end of that turn, with no polling and no restart.
        """
        slot = self._automations.get(key)
        record = self._fields.get(key)
        if slot is None or record is None or not self._automations_ready:
            return
        source = await self._automation_path(record)
        if source is None or not source.is_file():
            await self._unload_one(slot)
            slot.source, slot.mtime, slot.last_fire = None, 0.0, 0.0
            return
        try:
            mtime = source.stat().st_mtime
        except OSError:
            return
        if slot.source == source and abs(mtime - slot.mtime) < 1e-6:
            return
        await self._unload_one(slot)
        await self._start_automation(slot, source, mtime)

    async def _start_automation(self, slot: AutomationSlot, source: Path, mtime: float) -> None:
        slot.source, slot.mtime = source, mtime
        try:
            # Compiling is a disk read and an exec: never on the loop.
            main = await asyncio.to_thread(_load_automation_main, source)
        except Exception as error:
            slot.error = f"{type(error).__name__}: {error}"
            self._logger.exception("steward: automation for %s did not compile", slot.key)
            return
        ctx = AutomationContext(
            self, slot.key, slot.field, logging.getLogger(f"moss.steward.automation.{slot.key}"),
        )
        try:
            task = asyncio.create_task(main(ctx), name=f"steward-automation[{slot.key}]")
        except Exception as error:
            slot.error = f"{type(error).__name__}: {error}"
            self._logger.exception("steward: automation for %s did not start", slot.key)
            return
        slot.error = ""
        slot.task = task
        task.add_done_callback(lambda done, s=slot: self._automation_done(s, done))
        self._logger.info("steward: automation for %s started (%s)", slot.key, source)

    def _automation_done(self, slot: AutomationSlot, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if slot.task is not task:
            # A replaced or unloaded automation: the outcome is still retrieved here, so it can
            # never surface later as "exception was never retrieved".
            return
        slot.task = None
        if error is not None:
            slot.error = f"{type(error).__name__}: {error}"
            self._logger.error("steward: automation for %s ended with %r", slot.key, error)

    async def _unload_one(self, slot: AutomationSlot) -> None:
        task, slot.task = slot.task, None
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.wait({task}, timeout=1.0)

    async def automation_ask(self, key: str, text: str) -> str:
        """An automation's one verb: the same `ask` the ego makes, rate-limited per field."""
        now = time.monotonic()
        last = self._last_automation_ask.get(key, 0.0)
        interval = self._config.automation_min_interval
        if interval > 0 and now - last < interval:
            return (
                f"[steward] ask refused: this field's automation may ask again in "
                f"{interval - (now - last):.0f}s"
            )
        record = self._fields.get(key)
        if record is None:
            return f"[steward] no steward on {key}"
        self._last_automation_ask[key] = now
        slot = self._automations.get(key)
        if slot is not None:
            slot.last_fire = time.time()
        return await self.ask(str(record.path), text)

    def _on_own_output(self, output: EmanationOutput) -> None:
        """A run's turn just ended: its field's automation may have been rewritten in it."""
        if not output.messages or not self._automations_ready:
            return
        attributes = getattr(output.messages[0].meta, "attributes", None) or {}
        field = attributes.get("field")
        if not field:
            return
        for key, record in self._fields.items():
            if str(record.path) == field:
                asyncio.create_task(
                    self.refresh_automation(key), name=f"steward-automation-refresh[{key}]",
                )
                return

    # ── the verbs ────────────────────────────────────────────────────────────

    async def establish(self, field: str, ttl: float | None = None) -> str:
        """Govern one field: mint its line and delegate it. No session opens here.

        The field's face may still be owed — the receipt says whether ``GROUND.md`` is there.
        Building the field is ordinary work: the next `ask` says what to do, in natural
        language, and the run already sees why (it forked from the ego turn that established it).
        """
        await self.ensure_loaded()
        try:
            path = normalize_field(field, self._ctx.project_home, self._ctx.ghost_home)
            self.validate_field(path)
        except (ValueError, OSError) as error:
            return f"[steward] {error}"
        key = scope_key(path, self._ctx.project_home, self._ctx.ghost_home)
        known = self._fields.get(key)
        if known is not None:
            return (
                f"[steward] {key} already has a steward (line `{known.branch}`); "
                "`ask` it, or `retire` it first"
            )
        live = self._live_for(path)
        if live is not None:
            return f"[steward] {key} already has a live steward `{live.unique_name}`"
        branch = field_branch(path, self._ctx.project_home, self._ctx.ghost_home)
        value = self._config.ttl if ttl is None else float(ttl)
        if value <= 0:
            return "[steward] ttl must be positive"
        control = self._mementos.control(self._config.owner, branch, or_create=True, logger=self._logger)
        try:
            async with control:
                await control.ensure_branch(
                    description=f"{_FIELD_PREFIX}{key}",
                    metatype=STEWARD_OWNER,
                    metadata={
                        **scope_metadata(path, self._ctx.project_home, self._ctx.ghost_home),
                        "ttl": f"{value:g}",
                    },
                )
        except Exception as error:
            self._logger.warning("steward: creating the line %s failed", branch, exc_info=True)
            return f"[steward] could not create the line for {key}: {error}"
        self._fields[key] = FieldRecord(key=key, path=path, branch=branch, ttl=value)
        owed = "" if (path / "GROUND.md").is_file() else " No GROUND.md yet — the first ask owes one."
        return (
            f"[steward] {key} is delegated — line `{branch}`, ttl {value:g}s.{owed} "
            "No session is open until the first `ask`."
        )

    async def retire(self, field: str) -> str:
        """Take the field back: stop the live run, archive the line. The delegation ends here."""
        await self.ensure_loaded()
        try:
            path = normalize_field(field, self._ctx.project_home, self._ctx.ghost_home)
        except (ValueError, OSError) as error:
            return f"[steward] {error}"
        key = scope_key(path, self._ctx.project_home, self._ctx.ghost_home)
        record = self._fields.get(key)
        if record is None:
            return f"[steward] no steward on {key}; nothing to retire"
        slot = self._automations.get(key)
        if slot is not None:
            await self._unload_one(slot)
            self._automations.pop(key, None)
        live = self._live_for(record.path)
        if live is not None:
            try:
                await self.stop(live.info.name, "the field was retired")
            except Exception as error:
                return f"[steward] could not stop `{live.unique_name}`: {error}"
        try:
            memento = self._mementos.get(self._config.owner, or_create=True)
            async with memento:
                await memento.async_archive_branch(record.branch)
        except Exception as error:
            self._logger.warning("steward: archiving %s failed", record.branch, exc_info=True)
            return f"[steward] could not archive `{record.branch}`: {error}"
        self._fields.pop(key, None)
        return f"[steward] retired {key} — line `{record.branch}` archived; the field is the ego's again"

    async def ask(self, field: str, text: str) -> str:
        """Send one message to the field's steward, starting a session if none is open."""
        await self.ensure_loaded()
        try:
            path = normalize_field(field, self._ctx.project_home, self._ctx.ghost_home)
        except (ValueError, OSError) as error:
            return f"[steward] {error}"
        key = scope_key(path, self._ctx.project_home, self._ctx.ghost_home)
        record = self._fields.get(key)
        if record is None:
            return f"[steward] no steward on {key} — `create` it first"
        body = (text or "").strip()
        if not body:
            return "[steward] ask needs a message"
        live = self._live_for(record.path)
        if live is not None:
            live.feed(body)
            return f"[steward] delivered to `{live.unique_name}`"
        info = self.meta.new_info(
            field_instance(record.path, self._ctx.project_home, self._ctx.ghost_home),
            description=f"steward of {key}",
        )
        loop = StewardLoop(
            info=info,
            field=record.path,
            project_home=self._ctx.project_home,
            ghost_home=self._ctx.ghost_home,
            config=self._config,
            ttl=record.ttl,
            first=body,
        )
        receipt = await self.add(loop)
        return f"{receipt}; line `{record.branch}`"

    def _live_for(self, field: Path) -> StewardLoop | None:
        for bucket in (self.running_loops(), self.pending_loops()):
            for loop in bucket.values():
                if isinstance(loop, StewardLoop) and loop.field == field:
                    return loop
        return None

    # ── the face ─────────────────────────────────────────────────────────────

    async def describe_fields(self, limit: int = 12) -> str:
        """The warm face: every governed field, live first, with when its line last moved."""
        await self.ensure_loaded()
        if not self._fields:
            return "no field yet"
        live = {
            loop.field for bucket in (self.running_loops(), self.pending_loops())
            for loop in bucket.values() if isinstance(loop, StewardLoop)
        }
        rows = sorted(self._fields.values(), key=lambda record: (record.path not in live, -record.index))
        lines = [f"fields (owner `{self._config.owner}`):"]
        for record in rows[:limit]:
            state = "running" if record.path in live else "idle   "
            owed = "" if (record.path / "GROUND.md").is_file() else "  · no ground yet"
            slot = self._automations.get(record.key)
            automation = ""
            if slot is not None:
                automation = f"  · automation {slot.state}"
                if slot.state == "error":
                    automation += f": {slot.error[:60]}"
            lines.append(
                f"  {state}  {record.key}  · ttl {record.ttl:g}s  #{record.index}{owed}{automation}"
            )
        if len(rows) > limit:
            lines.append(f"  … {len(rows) - limit} more")
        return "\n".join(lines)

    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        async def _notices() -> dict[str, str | None]:
            fragments: dict[str, str | None] = dict(self.loop_states())
            try:
                fragments["fields"] = await self.describe_fields()
            except Exception:
                self._logger.exception("steward: cannot read the fields")
                fragments["fields"] = None
            return fragments

        channel.build.named_notices(_notices)

        @channel.build.command()
        async def establish(field: str, ttl: float | None = None) -> str:
            """Delegate one field to a dedicated steward — say what it is, not what to do.

            No session opens here: the first `ask` is what starts one, and that ask is ordinary
            natural language. A field whose `GROUND.md` is not written yet is still a field (the
            receipt says so); writing it is the first ask's job. While a steward governs a field,
            a worker may not enter it, and the field is the steward's until `retire`.

            :param field: the directory — a project subtree or a ghost-home field (e.g. `journal/`).
            :param ttl: seconds its session stays open after the last turn; empty uses the default.
            """
            return await self.establish(field, ttl)

        @channel.build.command()
        async def retire(field: str) -> str:
            """Take a field back — the live run stops and the line is archived.

            The domain returns to you; a later `create` starts a new line, because archiving
            releases the name. Retiring is a heavy act: ttl expiry only closes a session.

            :param field: the directory, the same address `create` takes.
            """
            return await self.retire(field)

        @channel.build.command()
        async def ask(field: str, text__: str) -> str:
            """Say one thing to a field's steward — it answers on the field's line.

            The reply arrives as an output (`steward_answer` or `steward_committed`), never as
            this command's return value. The session stays open until its ttl expires.

            The message is the tag's own text (`<ask field="...">what you want</ask>`), not an
            attribute: it is prose, and prose belongs in a CDATA body rather than in an escaped
            attribute.

            :param field: the directory, the same address `create` takes.
            :param text__: what you want — written for a mind that already sees the field's ground.
            """
            return await self.ask(field, text__)

        return channel

    # ── body channels ────────────────────────────────────────────────────────

    def ground_channel(self, field: Path) -> Channel:
        from ghoshell_moss.channels.ground_channel import new_ground_channel

        return new_ground_channel(
            field,
            name="ground",
            description=(
                f"The cognitive face of this field ({field}) — `render` draws it cold, the way a "
                "reader walking up from this directory sees it."
            ),
        )


def _load_automation_main(source: Path) -> Callable[[AutomationContext], Any]:
    """Compile one `automation.py` and hand back its entry point — in a worker thread.

    The contract is one function: ``async def main(ctx)``. No lifecycle object, no aenter/aexit —
    an automation that needs cleanup does it in a ``finally``, because cancellation is how it
    ends. A file that cannot be loaded raises; the module records the error and moves on.
    """
    name = f"moss_steward_automation_{source.parent.name.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main = getattr(module, "main", None)
    if not callable(main):
        raise TypeError(f"{source} must define `async def main(ctx)`")
    return main


def _field_from_description(description: str) -> str:
    if not description.startswith(_FIELD_PREFIX):
        return ""
    return description[len(_FIELD_PREFIX):].strip()


def _float(raw: str | None, default: float) -> float:
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


# ── the declaration ──────────────────────────────────────────────────────────


class StewardEmanation(EmanationMeta):
    """One delegate per ground field — a directory with a GROUND.md, held long-term."""

    default_child: bool = Field(
        default=True,
        description=(
            "Load this kind at boot and keep its channel in the default child set. A kind "
            "without it is listed in the notice until `load`."
        ),
    )
    description: str = Field(
        default=(
            "A delegate for one ground field: it reads the field, answers about it, and keeps "
            "its GROUND.md and files current. Use it for a directory you intend to maintain "
            "over time, not for a task."
        ),
        description="Why/when the ego should use this kind.",
    )
    ego_instruction: str = Field(
        default=(
            "## Steward (one delegate per field)\n"
            "\n"
            "`create(field)` delegates a directory that carries a `GROUND.md`. No session opens "
            "until the first `ask`; the session then stays open for its ttl after each turn and "
            "dies quietly. `retire(field)` takes the field back and archives its line.\n"
            "\n"
            "**Authorization is liveness**: a field is the steward's while its line is on the "
            "branch list. While it is, a worker may not enter that directory — and you should "
            "not edit it by hand either. If you mean to keep touching a directory yourself, do "
            "not create a steward for it.\n"
            "\n"
            "`ask(field, text__)` is the only way in. The steward answers in one of two acts: "
            "`answer` (a read — nothing changed, nothing is written to the line) or `commit` "
            "(it edited the field; the line records it and its note reaches you). What it says "
            "arrives as an output, never as the command's receipt.\n"
            "\n"
            "A steward re-reads its field from the epoch on every session: the ground plus the "
            "line's commits. That is why a session is cheap to let die — warmth buys nothing "
            "but a stale understanding. Wake one when you need it, not to keep it alive."
        ),
        description="How to use this kind's channel.",
    )

    def factory(self, container) -> StewardModule:
        from ghoshell_moss.contracts.logger import get_moss_logger
        from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

        store = container.force_fetch(DoloresConfigStore)
        journal: DoloresJournal | None
        with contextlib.suppress(Exception):
            journal = container.force_fetch(DoloresJournal)
        return StewardModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
            mementos=container.force_fetch(DoloresMementoManager),
            journal=journal if "journal" in locals() else None,
            config=store.get_or_create(StewardConfig()),
            container=container,
            logger=get_moss_logger(),
        )


steward = StewardEmanation()
