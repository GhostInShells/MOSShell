"""Explorer — a research mind with a desk of its own.

The explorer is the emanation for a question that needs more than one turn of the ego's
attention but is not a code change. It is deliberately not a worker with a different prompt:

- **a line** — one memento branch per topic, owned by ``explorer``. The line is the research
  record: every session start writes a ``rebuild`` marker, and the explorer's own ``commit``
  writes the answers. The next session on the same topic continues the same line.
- **a desk** — the workspace is ``<branch dir>/ground`` under the ghost home, not a project
  directory. The body may write there and nowhere else; it reads the whole project as usual.
  The desk is what makes exploration durable: files, drafts and the desk's own ``GROUND.md``
  survive every session, and the session's workspace ground renders that face into its epoch.
- **a message box** — an account at ``emanation/explorer/<name>``, a visible direct child of
  the body (the ``messagebox`` read/send face; the channel's own instruction is the manual).
  It is the one channel: the ghost leaves a direction in the account's inbox, peer lines and
  the ghost send their messages the same way, and a waiting run wakes on the message-box hint.
- **a simple loop** — run a turn when a message arrives, check what it left, wait for the next
  message, and write one final commit for any uncommitted span before the run ends. A turn
  neither has to commit nor reply; an interrupted turn goes back to waiting.

The subject is the **line** — a research line with a desk — not a worker process and not a
project directory. ``create(name, description)`` opens a line; ``explore(name, direction)``
sends a direction as a message to the line's inbox and forks a loop when none is alive;
``archive(name)`` closes the line (the desk stays); ``meta()`` is the pull-only pointer surface:
every line's branch address, branch directory, desk, latest coordinate and message-box account.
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
from ghoshell_moss.ghosts.dolores.emanation.task import EmanationTasks, PROMPT_CACHE_TTL_SECONDS
from ghoshell_moss.ghosts.dolores.journal.contract import DoloresJournal
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager, MementoControl
from ghoshell_moss.ghosts.dolores.mementos.anchor import CommitAnchor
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

_ANCHOR_META_KEY = "anchor"
"""Branch-metadata key holding the line's fork anchor: `owner/coord`, `""`, or absent."""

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


def rebuild_note(branch: str, session_id: str) -> str:
    """The marker commit written when a new session starts on a line — a trajectory point."""
    first = f"session rebuilt — {branch}"
    body = (
        f"a new session `{session_id}` opened on this line; earlier sessions are the anchors "
        "before this one"
        if session_id else
        "a new session opened on this line"
    )
    return f"{first}\n\n{body}"


def commit_note(title: str, body: str) -> str:
    title = (title or "").strip()[:_TITLE_LIMIT]
    body = (body or "").strip()
    return f"{title}\n\n{body}" if body else title


def _session_state_text(info: Any, *, fallback: str) -> str:
    """One short state phrase from the transport's own ``SessionState``."""
    running = bool(getattr(info, "running", False))
    pending = bool(getattr(info, "hasPending", False))
    if running:
        state = "running"
    elif pending:
        state = "pending"
    else:
        state = "waiting" if fallback == "waiting" else "idle"
    turn = getattr(info, "turn", None)
    if turn:
        state = f"{state} · turn {turn}"
    return state


# ── config ───────────────────────────────────────────────────────────────────


class ExplorerConfig(ConfigType):
    """The explorer kind's defaults — session-level knobs the kind itself chooses."""

    idle_timeout: float = Field(
        default=300.0,
        description="The default TTL: how long a waiting run stays parked for the next message.",
    )
    provider: str = Field(
        default="",
        description="Model provider route for the run; empty inherits the ego's selection at fork.",
    )
    model: str = Field(
        default="",
        description="Model id for the run; empty inherits the ego's selection at fork.",
    )
    effort: str = Field(
        default="",
        description="Thinking depth for the run; empty uses the selected model's own default.",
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
    """One explorer run: a topic, a desk, and a session that waits, works, and concludes."""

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
            provider: str = "",
            model: str = "",
            effort: str = "",
            ttl: float | None = None,
            warm_interval: float = PROMPT_CACHE_TTL_SECONDS,
    ) -> None:
        self._info = info
        self._topic = (topic or "").strip() or info.name
        self._branch = branch
        self._desk = Path(desk)
        self._project_home = Path(project_home)
        self._ghost_home = Path(ghost_home) if ghost_home is not None else None
        self._config = config or ExplorerConfig()
        self._ttl = float(self._config.idle_timeout if ttl is None else ttl)
        if self._ttl <= 0:
            raise ValueError("explorer: ttl must be positive")
        self._warm_interval = float(warm_interval)
        self._park_deadline: float | None = None
        self._tasks: EmanationTasks | None = None
        self._logger = logging.getLogger("moss.emanation.explorer")
        self._journal = journal
        explicit_provider = (provider or "").strip()
        explicit_model = (model or "").strip()
        if bool(explicit_provider) != bool(explicit_model):
            raise ValueError("explorer: provider and model must be provided together")
        if explicit_provider and explicit_model:
            # An explicit model pin owns this run's selection: an omitted effort means the
            # target model's default, never the kind config's stale effort (e.g. Astra has none).
            self._provider = explicit_provider
            self._model = explicit_model
            self._effort = (effort or "").strip()
        else:
            self._provider = self._config.provider
            self._model = self._config.model
            self._effort = (effort or "").strip() or self._config.effort
        if bool(self._provider) != bool(self._model):
            raise ValueError("explorer: provider and model must be provided together")
        self._run_id = f"{info.unique_name}#{uuid.uuid4().hex[:8]}"
        self._session: EmanationSession | None = None
        self._connection: DshConnection | None = None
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

    @property
    def ttl(self) -> float:
        """The wait TTL in seconds — public-internal: the channel notice and tests read it."""
        return self._ttl

    def running_session(self) -> EmanationSession | None:
        """Public-internal: the live transport while this run holds it open, else None.

        Callers: the module's named notice (session state) and tests. The abstract ``session``
        property stays the loop's own accessor and raises when closed.
        """
        return self._session

    async def select_model(self, provider: str = "", model: str = "", effort: str = "") -> None:
        """Apply a per-session model selection (and/or effort) to this run's next request."""
        provider = (provider or "").strip()
        model = (model or "").strip()
        effort = (effort or "").strip()
        if (provider == "") != (model == ""):
            raise ValueError("explorer: provider and model must be provided together")
        if provider != "":
            self._provider = provider
            self._model = model
            self._effort = effort
            if self._session is not None:
                await self._session.set_model(provider, model, effort)
        elif effort != "":
            self._effort = effort
            if self._session is not None:
                await self._session.set_effort(effort)

    def set_ttl(self, ttl: float) -> None:
        """Set the wait TTL (seconds); when already parked, the current deadline moves with it."""
        value = float(ttl)
        if value <= 0:
            raise ValueError("explorer: ttl must be positive")
        self._ttl = value
        if self._parked:
            self._park_deadline = time.monotonic() + value

    def state_notice(self) -> str:
        if self._closed:
            return ""
        return "waiting" if self._parked else "running"

    async def notice(self) -> str:
        """The concise named notice — ``name: description (state)``, session state last."""
        if self._closed:
            return ""
        state = "waiting" if self._parked else "running"
        session = self._session
        if session is not None:
            try:
                info = await session.state()
                state = _session_state_text(info, fallback=state)
            except Exception:
                self._logger.debug("explorer: session state unavailable", exc_info=True)
        return f"{self._info.name}: {self._topic} ({state})"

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

    # ── the run ──────────────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, ExplorerModule):
            raise TypeError("an explorer loop runs only in an explorer module")
        self._desk.mkdir(parents=True, exist_ok=True)
        control = await self._open_line(module)
        anchor = await self._line_anchor(control, anchor, logger=module.logger)
        self._fork_anchor = anchor
        channels = self._channels(module, control)
        # The line's own memento face — the epoch face a rebuilt session wakes into. Scope is
        # this owner and this line only; the desk's ground rides separately as workspace_ground,
        # so the memento view renders no ground child (the control carries no ground_dir).
        memento_face: list[Message] = []

        async def _refresh_memento_face() -> None:
            face = await control.aview()
            memento_face[:] = [face] if face is not None else []

        await _refresh_memento_face()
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
            epoch_context={
                "explorer_motive": self._motive_messages,
                "memento": lambda: list(memento_face),
            },
            epoch_refreshers=[_refresh_memento_face],
            provider=self._provider,
            model=self._model,
            effort=self._effort,
            turn_timeout=self._config.turn_timeout,
            compact_after_turns=self._config.compact_after_turns,
            compact_notice=self._config.compact_notice,
        )
        self._session = session
        self._connection = module.connection
        if self._connection is not None and self._tasks is None:
            self._tasks = EmanationTasks(self._connection, logger=self._logger)
        try:
            async with session:
                try:
                    await self._rebuild_commit(control, output)
                    while True:
                        # 等待态 — a quiet run waits for the next message-box wake.
                        output(self.new_output(EmanationLoopState.idled, self._park_text()))
                        self._parked = True
                        try:
                            payload = await self._park(session)
                        finally:
                            self._parked = False
                        if payload is None:
                            return
                        # 运行态 -> 检查态: one turn driven by the wake, then back to waiting.
                        await self._run_turn(session, payload)
                finally:
                    try:
                        await self._final_commit(control, output)
                    except Exception:
                        self._logger.warning(
                            "explorer: final commit failed for %s", self.unique_name,
                            exc_info=True,
                        )
                    await self._settle(session)
        finally:
            self._closed = True
            self._session = None

    async def _park(self, session: EmanationSession) -> _Inbox | Message | None:
        """Wait for the next message — a visible message-box update, or a quiet timeout.

        Idling drains the inbox first: unread inbox messages are pulled out and carried to the
        turn as inputs, not left for a `read` call.
        """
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
                        # A stale hint: nothing is unread anymore — keep waiting.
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
                "explorer: warm ping failed for %s", self.unique_name, exc_info=True,
            )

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

    def _turn_inputs(self, payload: _Inbox | Message) -> list[Message]:
        """Turn one message-box wake into the inputs the next step reads."""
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
        """运行态: one turn driven by the wake. 检查态: whatever its end, the next is waiting.

        A cancelled or interrupted turn is just the end of this turn — there is no retry and no
        commit check; the loop goes back to waiting for the next message.
        """
        from ghoshell_moss.ghosts.dolores.emanation.session import EmanationForeignTurnError

        # The fallback title/body of a final commit belongs to this turn's drained messages;
        # never let a previous message (for example the opening direction) stand in for it.
        self._last_message = ""
        inputs = self._turn_inputs(payload)
        if not inputs:
            return
        await session.inject(inputs)
        try:
            result: DshRunResult = await session.steer([self._wake_message()])
        except EmanationForeignTurnError:
            self._logger.info(
                "explorer %s: a foreign turn ended; going back to wait", self.unique_name,
            )
            return
        self._turn_number = result.turn

    async def _settle(self, session: EmanationSession) -> None:
        await settle_session(session, label=f"explorer for {self._topic}")

    def _line_commits(self) -> int:
        return self._total + self._commits

    # ── the explicit acts ────────────────────────────────────────────────────

    def _act_attributes(self, *, coord: str = "") -> dict[str, str]:
        attributes = {
            "owner": EXPLORER_OWNER,
            "line": self._branch,
            "topic": self._topic,
            "scope": str(self._desk),
            "mailbox": _emanation_address(self._info.kind, self._info.name),
            "commits": str(self._line_commits()),
        }
        if coord:
            attributes["coord"] = coord
        return attributes

    async def _coord(self, control: MementoControl, ref) -> str:
        index = await control.branch_index()
        return f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"

    async def record_commit(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
            title: str,
            body: str = "",
    ) -> str:
        """Write one explorer anchor on the line and announce it immediately."""
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return "[explorer] commit needs a title"
        ref = await self._cut_ref()
        if ref is None:
            return "[explorer] commit skipped: no new span since the last record"
        note = commit_note(title, body)
        written = await control.commit(
            note, op="explore", anchor=ref, metadata=self._replay_metadata(),
        )
        if written is None:
            return "[explorer] commit skipped: the line refused the write"
        self._committed_turn = ref.end_turn
        self._commits += 1
        coord = await self._coord(control, written)
        self._answer_coord = coord
        output(self._commit_output(title, body, coord))
        return f"[explorer] committed at `{coord}`"

    def _commit_output(self, title: str, body: str, coord: str) -> EmanationOutput:
        return self.new_output(
            EmanationLoopState.progress,
            Message.new(
                tag="explorer_committed",
                attributes=self._act_attributes(coord=coord),
            ).with_messages(
                Message.new(tag="title").with_content(title),
                *([Message.new(tag="body").with_content(body)] if body else []),
                Message.new(tag="coord").with_content(coord),
            ),
        )

    def _main_commands(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> Callable[[Any], None]:
        def _install(channel: Any) -> None:
            @channel.build.command()
            async def commit(title: str, text__: str = "") -> str:
                """Record this research on the line — the deliverable.

                May be called in any turn, and takes effect immediately as a new anchor on the
                line. It is not required every turn: the loop writes a final commit for any
                uncommitted span when the run ends.

                :param title: one line naming the record.
                :param text__: the research worth reading later.
                """
                return await self.record_commit(control, output, title, text__)

        return _install

    # ── the trajectory points ────────────────────────────────────────────────

    def _fork_ref(self) -> DshSessionRef | None:
        """The ego span this session forked from — the rebuild commit's anchor."""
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

    async def _rebuild_commit(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        """Mark the session boundary on the line — every new session writes one rebuild commit."""
        session = self._session
        session_id = (session.session_id if session is not None else None) or ""
        anchor = self._fork_ref()
        if anchor is None:
            return
        note = rebuild_note(self._branch, session_id)
        ref = await control.commit(
            note, op="rebuild", anchor=anchor, metadata=self._replay_metadata(),
        )
        if ref is None:
            return
        self._commits += 1
        coord = await self._coord(control, ref)
        self._answer_coord = coord
        output(self.new_output(
            EmanationLoopState.progress,
            Message.new(
                tag="explorer_rebuilt",
                attributes=self._act_attributes(coord=coord),
            ).with_content(f"session rebuilt at `{coord}`"),
        ))

    async def _final_commit(
            self,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        """Loop final: commit any uncommitted span; a span already committed is not repeated."""
        ref = await self._cut_ref()
        if ref is None:
            return
        title, body = _split_first_line(self._last_message)
        title = title or "session end"
        note = commit_note(title, body)
        written = await control.commit(
            note, op="explore", anchor=ref, metadata=self._replay_metadata(),
        )
        if written is None:
            return
        self._committed_turn = ref.end_turn
        self._commits += 1
        coord = await self._coord(control, written)
        self._answer_coord = coord
        output(self._commit_output(title, body, coord))

    def _wake_message(self) -> Message:
        # Reminder only — the operational guidance lives once in the session reminder, not
        # repeated as a concrete instruction in every wake's input.
        return Message.new(tag="explorer_wake").with_content(
            "A message-box update — new messages are in the inputs above."
        )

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

    async def _open_line(self, module: "ExplorerModule") -> MementoControl:
        # The module holds the explorer owner's write block for its lifetime, so a line write
        # here (and every commit below) runs inside it and never opens a block of its own.
        control = module.mementos.control(
            EXPLORER_OWNER,
            self._branch,
            or_create=True,
            read=self._read_commit(module.connection),
            logger=module.logger,
        )
        await control.ensure_branch(
            description=self._topic,
            metatype="explorer",
            metadata=self._scope_metadata(),
        )
        self._total, self._latest = await control.branch_stats()
        return control

    async def _line_anchor(
            self,
            control: MementoControl,
            fallback: DshSessionAnchor | None,
            *,
            logger: logging.Logger | None = None,
    ) -> DshSessionAnchor | None:
        """The line's own fork anchor, when `create` recorded one.

        Three-valued, as stored in the branch metadata: absent (``None``) keeps the default —
        fork from the ego at the next step edge; ``""`` starts a fresh session and lets the new
        session be its own anchor; ``owner/coord`` resolves to that memento commit's session
        anchor.
        """
        log = logger or logging.getLogger(__name__)
        try:
            metadata = (await control.branch_meta()).metadata or {}
        except Exception:
            return fallback
        raw = metadata.get(_ANCHOR_META_KEY)
        if raw is None:
            return fallback
        if raw == "":
            return None
        view = await control.resolve_anchor(raw) if isinstance(raw, str) else None
        if view is None:
            log.warning(
                "explorer %s: line anchor %r does not resolve — falling back to the ego edge",
                self.unique_name, raw,
            )
            return fallback
        anchor = CommitAnchor.of(view)
        if anchor is None:
            log.warning(
                "explorer %s: line anchor %r carries no session anchor — falling back to the ego edge",
                self.unique_name, raw,
            )
            return fallback
        return anchor.session_anchor()

    def _scope_metadata(self) -> dict[str, str]:
        return {
            "workspace": str(self._desk),
            "scope_root": EXPLORER_OWNER,
            "scope_key": self._info.name,
        }

    def _replay_metadata(self) -> dict[str, Any]:
        return {
            "emanation": {
                "kind": self._info.kind,
                "name": self._info.name,
                "target": str(self._desk),
            },
            "topic": self._topic,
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
        committed = f"; last `{self._answer_coord}`" if self._answer_coord else ""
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
            "Body: the `messagebox` read/send face is visible; `ground` (the desk's field), "
            "`memento` (the line's history channel)"
            + journal
            + " are gated — mount one before using it."
        )
        paragraphs = [
            (
                f"Line: `{self._branch}` (owner `{EXPLORER_OWNER}`); the ego reads it through "
                "memento. The epoch's `<memento>` face carries this line's recent commits and "
                "folded past; mount the `memento` channel for deeper reads (`read`, `history`). "
                "The line's notice carries its name and latest commit; every new session writes "
                "a `rebuild` marker on it. Earlier rounds live on that line and on the desk, "
                "not in this conversation."
            ),
            (
                "Desk: the ground you stand in. Reads reach the whole project; writes stop at "
                "the desk. Keep material here — short-lived notes and persistent artifacts — "
                "and edit its `GROUND.md` freely; it is the face your next session wakes in."
            ),
            body,
            (
                "Messages arrive on the messagebox account as `<messagebox_message>` inputs, "
                "each carrying its sender's address (the ego is `ghost/<name>`); a "
                "`<messagebox_hint>` input names other rooms with unread messages — read them "
                "with the messagebox face. Answer with `send(room=<sender>, text__=…)` when a "
                "message needs one. Do not poll or sleep to wait: end the turn with `wait_next` "
                "— the loop waits for the next message and wakes you with it."
            ),
            (
                "`commit(title, text__=…)` records a span on the line whenever there is a record "
                "to leave — it takes effect immediately. It is not required every turn: the loop "
                "writes one final commit for any uncommitted span when the run ends. The line "
                "and the desk, not this conversation, are the memory across rounds."
            ),
        ]
        paragraphs.append(
            "We may receive further messages while this run is waiting. If none comes, the run "
            "ends and this conversation is archived; the line and the desk remain."
        )
        return paragraphs

    def _park_text(self) -> str:
        where = f"; last `{self._answer_coord}`" if self._answer_coord else ""
        return (
            f"[explorer] waiting on `{self._branch}` — {self._line_commits()} commit(s){where}. "
            f"Waiting up to {self._ttl:g}s for the next message; if none comes, "
            "this run ends and its conversation is archived."
        )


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
        self._owner_memento = None

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def _open(self) -> None:
        """Take the explorer owner's write block for this module's lifetime.

        One owner has one writer: every line of every explorer loop writes through this block,
        so concurrent runs share one writer queue instead of racing for the write gate.
        """
        owner = self._mementos.get(EXPLORER_OWNER, or_create=True)
        await owner.__aenter__()
        self._owner_memento = owner

    async def _close(self) -> None:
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

    async def create_line(
            self, name: str, description: str = "", anchor: str | None = None,
    ) -> tuple[str, Path]:
        """Create the line and its desk when absent; write the desk's default GROUND.md."""
        branch_name = topic_name(name)
        control = self.mementos.control(
            EXPLORER_OWNER, branch_name, or_create=True, logger=self._logger,
        )
        metadata: dict[str, Any] = {
            "scope_root": EXPLORER_OWNER,
            "scope_key": branch_name,
        }
        if anchor is not None:
            metadata[_ANCHOR_META_KEY] = anchor
        branch = await control.ensure_branch(
            description=(description or branch_name).strip() or branch_name,
            metatype="explorer",
            metadata=metadata,
        )
        desk = branch.path / "ground"
        desk.mkdir(parents=True, exist_ok=True)
        ground = desk / "GROUND.md"
        if not ground.is_file():
            ground.write_text(EXPLORER_DESK_GROUND, encoding="utf-8")
        return branch.ref.name, desk

    async def create(self, name: str, description: str, anchor: str | None = None) -> str:
        """Create a research line — its memento branch, description and desk."""
        try:
            branch_name = topic_name(name)
        except ValueError as error:
            return f"[explorer] {error}"
        text = (description or "").strip()
        if not text:
            return "[explorer] the description must not be empty"
        if anchor is not None and anchor != "":
            control = self.mementos.control(
                EXPLORER_OWNER, branch_name, or_create=True, logger=self._logger,
            )
            try:
                view = await control.resolve_anchor(anchor)
            except FileNotFoundError as error:
                return f"[explorer] anchor `{anchor}` does not resolve: {error}"
            if view is None:
                return f"[explorer] anchor `{anchor}` does not resolve to a memento commit"
            if CommitAnchor.of(view) is None:
                return f"[explorer] commit `{anchor}` carries no session anchor"
        try:
            branch, desk = await self.create_line(name, text, anchor=anchor)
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

    def _message_bus(self):
        container = self._container
        if container is None:
            return None
        try:
            from ghoshell_moss.core.blueprint.message_bus import MessageBus

            return container.get(MessageBus)
        except Exception:
            return None

    async def _send_direction(self, branch_name: str, text: str) -> str:
        """Leave a direction on the line's message-box inbox, as a message from the ghost."""
        bus = self._message_bus()
        if bus is None:
            return "no message bus is mounted — the direction was not sent"
        try:
            # Resolving the recipient's account ensures its inbox exists before the first send.
            recipient = self.mailbox_address(branch_name)
            bus.account(recipient)
            box = bus.account(f"ghost/{self._ctx.name}")
            message = box.send(recipient, text)
        except Exception as error:
            return f"could not send the direction: {error}"
        return f"sent #{message.seq} to `{message.room}`"

    async def explore(
            self,
            name: str,
            direction: str,
            provider: str = "",
            model: str = "",
            effort: str = "",
            ttl: float | None = None,
    ) -> str:
        """Send a direction to the line's inbox; fork a session loop when none is alive."""
        try:
            branch_name = topic_name(name)
        except ValueError as error:
            return f"[explorer] {error}"
        text = (direction or "").strip()
        if not text:
            return "[explorer] the direction must not be empty"
        provider = (provider or "").strip()
        model = (model or "").strip()
        effort = (effort or "").strip()
        if (provider == "") != (model == ""):
            return "[explorer] provider and model must be provided together"
        if ttl is not None and ttl <= 0:
            return "[explorer] ttl must be positive"
        line = await self._line_info(branch_name)
        if line is None:
            return (
                f"[explorer] no line `{branch_name}` — call `create(name, description)` first"
            )
        live = self.live_for(branch_name)
        if live is not None:
            if provider or effort:
                try:
                    await live.select_model(provider, model, effort)
                except Exception as error:
                    return f"[explorer] could not select the model for `{branch_name}`: {error}"
            if ttl is not None:
                live.set_ttl(ttl)
            sent = await self._send_direction(branch_name, text)
            where = "it will wake from its wait" if live.parked else "it will read it at its next wait"
            return (
                f"[explorer] {sent}; {where}; line `{live.branch}`; desk `{live.desk}`"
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
            provider=provider,
            model=model,
            effort=effort,
            ttl=ttl,
        )
        receipt = await self.add(loop)
        sent = await self._send_direction(branch_name, text)
        return (
            f"{receipt}; {sent}; line `{branch_name}`; desk `{desk}`; "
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
        anchor: DshSessionAnchor | None = None
        if last is not None:
            commit_anchor = CommitAnchor.of(last)
            if commit_anchor is not None:
                anchor = commit_anchor.session_anchor()
        live = self._running_loops.get(ref.name)
        queued = self._pending_loops.get(ref.name)
        if isinstance(live, ExplorerLoop):
            state = "waiting" if live.parked else "running"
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
            if ref.anchor is not None:
                session = ref.anchor.session_id[:8]
                turn = ref.anchor.turn if ref.anchor.turn is not None else ""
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
        async def _notices() -> dict[str, str | None]:
            # `name: description (state)` — the state is the live session's own, read through
            # the loop's session handle; a queued loop keeps the module's "queued".
            states: dict[str, str | None] = dict(self.loop_states())
            for name, loop in self.running_loops().items():
                if not isinstance(loop, ExplorerLoop):
                    continue
                try:
                    text = await loop.notice()
                except Exception:
                    text = ""
                if text:
                    states[name] = text
            return states

        channel.build.named_notices(_notices)

        @channel.build.command()
        async def create(name: str, description: str, anchor: str | None = None) -> str:
            """Create a research line — a name, a description, and its desk.

            A line is one long-lived research subject: `name` is its memento branch and its
            address, `description` is its one-line label. Call `create` once, then use
            `explore(name, direction)` for every round. The desk is `<branch>/ground`.

            `anchor` names where the line's sessions fork from — the same anchor coordinate
            the memento channel accepts:
            - `owner/coord` (e.g. `ego/1-518`): fork from that memento commit's session;
            - `""`: start a fresh session — the new session itself is the anchor;
            - omitted: fork from your next step edge (the default).

            :param name: the line's name; spaces become dashes.
            :param description: one line on what this research line is for.
            :param anchor: optional fork anchor — `owner/coord`, `""`, or omitted.
            """
            return await self.create(name, description, anchor)

        @channel.build.command()
        async def explore(
                name: str,
                text__: str,
                provider: str = "",
                model: str = "",
                effort: str = "",
                ttl: float | None = None,
        ) -> str:
            """Give a research line its next direction; fork a loop if none is alive.

            Each call with no live loop forks a new session loop from your next step edge;
            while a loop is alive the direction arrives at its next wait. The direction is
            sent as a message from the ghost to the explorer's message-box inbox and is only
            a direction — shared context is inherited from you, do not restate it. The body
            writes only its desk; it reads the whole project. Its answers arrive as commits
            on the line, never as this receipt.

            Optional `provider` and `model` pin this run/session to a model route (both
            together); empty inherits your current selection at fork time. `effort` empty
            uses the selected model's own default (models without effort options need none).
            `ttl` overrides the run's wait TTL (seconds): how long it stays parked for the
            next message; when a live run is already parked, the deadline is extended. While
            a wait outlasts the provider's cache window (4.5 min), the run sends one minimal
            off-record ping per window so the next turn still hits a warm prefix.

            The direction is the tag's own text (`<explore name="...">where to go</explore>`),
            not an attribute.

            :param name: the line's name, as `create` named it.
            :param text__: the direction — a line or two on where this round should go.
            :param provider: optional provider route for the explorer session.
            :param model: optional model id for the explorer session.
            :param effort: optional thinking depth; empty uses the model default.
            :param ttl: optional wait TTL in seconds; empty uses the kind default.
            """
            return await self.explore(name, text__, provider, model, effort, ttl)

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
            "`create(name, description, anchor=None)` opens a research line — its memento "
            "branch and its desk. `anchor` is the line's fork source: `owner/coord` (a "
            "memento anchor of any owner), `\"\"` for a fresh session (the new session is its "
            "own anchor), or omitted to fork from your next step edge. `explore(name, "
            "direction)` sends a direction to the line: when no loop is alive on the line it "
            "forks a session loop, then leaves the direction as a message in the explorer's "
            "message-box inbox; when a loop is alive the direction is delivered to it. "
            "Optional `provider` and `model` pin this run's model route; empty inherits your "
            "current selection. `archive(name)` closes the line; the desk stays. "
            "`meta(limit=12)` is the pull-only pointer surface.\n"
            "\n"
            "A direction is only a direction — shared context is inherited by the fork, do not "
            "restate it. The body reads the whole project and writes only its desk. To leave "
            "it a message, use `send('explorer/<name>', ...)` on the emanations channel — "
            "answers and questions come back the same way, not through the line.\n"
            "\n"
            "Every new session on a line writes a `rebuild` commit marking the session "
            "boundary. `commit(title, text__)` is the explorer's own record on the line; the "
            "loop writes a final commit for any uncommitted span when the run ends.\n"
            "\n"
            "The desk is durable — its files and its `GROUND.md` survive every session, and "
            "the run's epoch renders the desk ground as its opening face. Keep material on "
            "the desk rather than in the conversation.\n"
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
