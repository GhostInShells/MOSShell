"""One dsh session as an emanation's body — the transport ``EmanationSession`` promises.

An emanation is a separate self: its own shell (channels and command runtime), its own shell
trajectory and moments observer, and one dsh session driven by an outer loop. This layer owns the
transport only — create / inject / steer / answer tool calls / compact / archive. Commit and
compaction *policy* belong to the loop; here there is one compact RPC and one automatic fallback.

Lifecycle, and the order is load-bearing:

    body (shell → trajectory → observer)  →  dsh session  →  turns  →  close

Exiting revokes the emanation identity: with no record the session is no longer an emanation, and
its next step runs as a bypass session (read-only, stamped). Putting it away — archiving the
conversation and releasing its live handle — is a separate act the loop decides on.

One shot per object, by design: a run creates a session, and the object never re-enters after
``__aexit__``. Continuity across runs is the line's, never the session's.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from ghoshell_moss.core.blueprint.moment import BaseMomentsObserver, Moment, Observer
from ghoshell_moss.core.blueprint.shell_trajectory import MShellContextFacade, MShellTrajectory
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel, new_shell_main_channel
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.shell import MOSShell
from ghoshell_moss.core.ctml import new_ctml_shell
from ghoshell_moss.core.ctml.shell.ctml_main import inject_system_primitives
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    DshConnection,
    DshRunResult,
    DshSession,
    DshSessionAnchor,
    RequestHeader,
    SessionEvent,
    ToolCallEvent,
    model_from_event,
)
from ghoshell_moss.ghosts.dolores import DoloresContext
from .sessions import omega_title
from ghoshell_moss.ghosts.dolores.position import SessionPosition
from ghoshell_moss.message import Message

from .blueprint import EmanationInfo, EmanationSession

__all__ = [
    "DshEmanationSession",
    "EmanationForeignTurnError",
    "EmanationInfo",
    "EmanationName",
]

EmanationName = str

_EMANATION_API = "/moss-api/ghost/dolores/emanation"
_CREATE_ROUTE = f"{_EMANATION_API}/create"
_INJECT_ROUTE = f"{_EMANATION_API}/inject"
_COMPACT_ROUTE = f"{_EMANATION_API}/compact"
_CLOSE_ROUTE = f"{_EMANATION_API}/close"
_ARCHIVE_ROUTE = f"{_EMANATION_API}/archive"
_SELECT_ROUTE = f"{_EMANATION_API}/select"
_TOOL_RESULT_ROUTE = "/moss-api/ghost/dolores/tool-result"


# The skeleton tools an emanation may speak. They are the ego's names with the semantics this
# session gives them: interpret is blocking, wait_next/react close the turn. The menu is the
# ego's own (see the plugin's egoTools) — it is part of the request prefix, so a narrowed menu
# would lose the shared prefix cache; a call outside this set is answered with an error rather
# than left hanging.
_EMANATION_TOOLS = frozenset({
    "moss_interpret",
    "moss_reply_first",
    "moss_react",
    "moss_observe",
    "moss_wait_next",
    "moss_shell_status",
    "moss_channel_facade",
    "moss_shell_clear",
    "moss_reasoning",
    "moss_emanation_task_response",
})

# One turn is a bounded wait: a broken plugin must surface as a timeout, not as a session that
# never returns. The loop above may override it.
DEFAULT_TURN_TIMEOUT = 600.0


class EmanationForeignTurnError(RuntimeError):
    """A steer settled on a turn this prompt did not open — refuse to commit its answer."""


def _run_opened_by(events: list[SessionEvent], text: str) -> bool:
    """Whether the turn's own input contains this prompt.

    dsh's run() settles on the first turn/end it sees; when someone else was speaking into the
    session, that turn belongs to them. The prompt's own user/message is the only proof of
    ownership the wire offers today (session/prompt does not return a message id).
    """
    needle = " ".join(text.split())[:80]
    if not needle:
        return True
    for event in events:
        try:
            if event.meta.type != "user/message":
                continue
            blocks = (event.data or {}).get("content") or []
            content = " ".join(
                str(block.get("text") or "") for block in blocks if isinstance(block, dict)
            )
        except Exception:  # an unreadable event is simply not our proof
            continue
        if needle in " ".join(content.split()):
            return True
    return False


def _content_payload(content: dict | Any) -> dict[str, Any]:
    """MOSS content → dsh wire content; images keep their base64 under the wire field name."""
    if isinstance(content, dict) and content.get("type") == "image":
        source = content.get("source") or {}
        return {
            "type": "image",
            "mediaType": source.get("media_type"),
            "data": source.get("data", ""),
        }
    return content


def _message_blocks(message: Message) -> list[dict[str, Any]]:
    return [_content_payload(content) for content in message.as_contents(with_meta=True)]


def _moment_payload(moment: Moment, moment_id: str) -> dict[str, Any]:
    """moment → wire content of the three slots: context + inputs + percepts.

    This is the same mapping ``DoloresEgo`` performs for the ego's enter/tool-result paths. It is
    duplicated here until the shared wire module lands; the invariant is the one written on the
    plugin side — **no delivery path may drop a slot**.
    """
    context_msg = moment.as_moment_message(
        always_return=False,
        with_moment_id=False,
        with_percepts=False,
        with_inputs=False,
        with_hint=False,
        attributes={"moment_id": moment_id},
    )
    inputs = [msg for msg in moment.inputs_messages(with_command_executing=False) if not msg.is_empty()]
    inputs_msg = Message.new(tag="inputs").with_messages(*inputs) if inputs else None
    role_blocks: list[Message] = []
    for role, bucket in moment.percepts.items():
        delivered = [
            msg for messages in bucket.values() for msg in messages if not msg.is_empty()
        ]
        if delivered:
            role_blocks.append(Message.new(tag=role).with_messages(*delivered))
    percepts_msg = Message.new(tag="percepts").with_messages(*role_blocks) if role_blocks else None
    return {
        "context": _message_blocks(context_msg) if context_msg is not None else [],
        "inputs": _message_blocks(inputs_msg) if inputs_msg is not None else [],
        "percepts": _message_blocks(percepts_msg) if percepts_msg is not None else [],
        "moment_id": moment_id,
    }


class _Body:
    """The emanation's own body: shell → trajectory → observer.

    Started before the dsh session. The trajectory requires a running shell; the epoch's baseline
    is the full facade, and the facade is delivered by the epoch frame (not by the instruction).
    The three-loop is absent on purpose: one attention owns this shell, so the loop above is a
    plain stream and every tool call executes inline.
    """

    def __init__(
            self,
            name: str,
            *,
            main_channel: PrimeChannel | None = None,
            max_moments: int = 10,
            epoch_context: dict[str, Callable[[], list[Message]]] | None = None,
            parent_container: object | None = None,
            logger: logging.Logger | None = None,
            session_ledger: object | None = None,
    ) -> None:
        self._name = name
        self._main_channel = main_channel
        self._max_moments = max_moments
        self._epoch_context = dict(epoch_context or {})
        self._parent_container = parent_container
        self._logger = logger or logging.getLogger(__name__)
        self._shell: Any = None
        self._trajectory: MShellTrajectory | None = None
        self._observer: BaseMomentsObserver | None = None
        self._disposers: list[Callable[[], None]] = []

    async def __aenter__(self) -> _Body:
        try:
            self._shell = new_ctml_shell(
                self._name,
                parent_container=self._parent_container,
                main_channel=self._main_channel,
                experimental=False,
            )
            await self._shell.__aenter__()
            await self._shell.refresh_metas(timeout=5.0)
            self._trajectory = MShellTrajectory(self._shell)
            await self._trajectory.__aenter__()
            self._observer = BaseMomentsObserver(self._max_moments, logger=self._logger)
            self._wire()
            # Providers first, epoch second: the first frame must already carry the loop's
            # motive, not only the frames after a compaction.
            for key, provider in self._epoch_context.items():
                self._observer.with_epoch_context(key, provider)
            self._observer.new_epoch()
        except BaseException:
            # A partially started body must not leak its shell: the stack only calls __aexit__
            # for contexts it entered.
            await self.__aexit__(None, None, None)
            raise
        return self

    def _wire(self) -> None:
        """observer ↔ trajectory — the same wiring ``mindflow_in_shell`` performs for the ego.

        The frame is the single source of shell events: each moment creation drains the
        trajectory and folds events/status/facade-delta into ``previous``, while the channel
        dynamic context rides its own bucket. Nothing else adds shell echoes, so there is no
        duplicate.
        """
        observer = self._observer
        trajectory = self._trajectory

        def fold(moment: Moment) -> None:
            frame = trajectory.pop_frame()
            if moment.previous is not None:
                moment.previous.add_echoes(frame.project(with_dynamic=False), frame.need_observe)
                moment.with_dynamic_context(
                    "ShellTrajectoryDynamicContext", frame.dynamic_context_messages()
                )

        self._disposers.append(observer.on_moment_created(fold))
        self._disposers.append(
            trajectory.when_need_observe(
                lambda _event: observer.add_echoes([], need_observe=True)
            )
        )
        self._disposers.append(observer.on_epoch_creating(lambda _epoch: trajectory.new_epoch()))
        # Every body's epoch carries its own facade baseline — even an empty one. A fork
        # inherits the ego's older facade in its prefix; without a fresh baseline the epoch
        # would be the only place the body stands, and the inherited facade would read as
        # still mounted.
        self._disposers.append(
            observer.with_epoch_baseline(
                "facade", lambda: trajectory.epoch_start_point(refresh=False)
            )
        )

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        for dispose in self._disposers:
            with contextlib.suppress(Exception):
                dispose()
        self._disposers.clear()
        if self._trajectory is not None:
            with contextlib.suppress(Exception):
                await self._trajectory.__aexit__(exc_type, exc_val, exc_tb)
            self._trajectory = None
        if self._shell is not None:
            with contextlib.suppress(Exception):
                await self._shell.__aexit__(exc_type, exc_val, exc_tb)
            self._shell = None
        self._observer = None

    @property
    def shell(self) -> Any:
        return self._shell

    @property
    def facade(self) -> MShellContextFacade:
        return self._trajectory.facade

    @property
    def observer(self) -> BaseMomentsObserver:
        return self._observer

    def epoch_payload(self) -> tuple[int, list[dict[str, Any]]]:
        """The current epoch as wire blocks — ``<cognition_epoch>`` (context buckets + baseline).

        Memory is not here: it is a shared, session-level face and travels beside the epoch in
        the same frame. The caller composes the two.
        """
        epoch = self._observer.epoch
        children: list[Message] = []
        # Bucket order is not semantic: the container declares them siblings, so the render uses
        # a stable sort rather than registration order.
        for key in sorted(epoch.context):
            children.extend(epoch.context[key])
        if epoch.baseline:
            baseline = [
                Message.new(tag=key).with_content(value)
                for key, value in epoch.baseline.items()
                if value
            ]
            if baseline:
                children.append(Message.new(tag="baseline").with_messages(*baseline))
        if not children:
            return epoch.index, []
        container = Message.new(
            tag="cognition_epoch", attributes={"index": str(epoch.index)}
        ).with_messages(*children)
        return epoch.index, _message_blocks(container)

    async def interpret(self, ctml: str) -> list[Message]:
        """Run one complete CTML unit and block until every command has finished.

        ``kind='clear'``: this call owns the shell — anything left running from an earlier turn
        is cancelled first. ``wait_stopped`` ends the parsing/interpreting pass; ``wait_until_idle``
        is what waits for the command tasks themselves (``wait_stopped`` does not promise that).
        """
        shell = self._shell
        interpreter = await shell.interpreter(kind="clear", clear_after_exit=False)
        interpretation = interpreter.interpretation()
        async with interpreter:
            await interpreter.interpret(ctml)
            await interpreter.wait_stopped()
        await shell.wait_until_idle()
        return interpretation.as_messages()

    async def wait_idle(self) -> None:
        await self._shell.wait_until_idle()


class _ToolPump:
    """Answer the session's tool calls inline — the emanation's whole action loop.

    The session event dispatcher awaits handlers in order, so this handler must never await the
    execution itself: it starts a task and returns. The interpreter is serial per turn by
    construction (one blocking call at a time); the pump adds no second lock.
    """

    def __init__(
            self,
            *,
            connection: DshConnection,
            session: DshSession,
            session_id: str,
            body: _Body,
            emanation: DshEmanationSession,
            excluded: frozenset[str],
            logger: logging.Logger,
    ) -> None:
        self._connection = connection
        self._session = session
        self._session_id = session_id
        self._body = body
        self._emanation = emanation
        self._excluded = excluded
        self._logger = logger
        self._dispose: Callable[[], None] | None = None
        self._tasks: set[asyncio.Task] = set()
        # One shell, one interpretation: parallel tool calls in a step are serialized here rather
        # than cancelling each other's interpreter with ``kind='clear'``.
        self._lock = asyncio.Lock()

    def start(self) -> None:
        self._dispose = self._session.on_session_event("*", self._on_event)

    async def stop(self) -> None:
        if self._dispose is not None:
            self._dispose()
            self._dispose = None
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    async def _on_event(self, event: SessionEvent) -> None:
        if event.meta.type != "tool/call":
            return
        call = model_from_event(ToolCallEvent, event)
        if call is None or call.name not in _EMANATION_TOOLS:
            return
        task = asyncio.create_task(self._dispatch(call), name=f"emanation-tool-{call.callId}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _dispatch(self, call: ToolCallEvent) -> None:
        try:
            async with self._lock:
                value, cancel = await self._handle(call)
        except Exception as exc:
            self._logger.exception("emanation tool %s failed", call.name)
            value, cancel = f"{call.name} failed: {exc}", False
        payload = {
            "callId": call.callId,
            "result": value,
            "cancel": cancel,
            "turn": call.turn,
            "sessionId": self._session_id,
        }
        try:
            await self._connection.call(_TOOL_RESULT_ROUTE, payload)
        except Exception:
            # The turn may have ended already; the plugin settles its own pending calls then.
            self._logger.warning(
                "emanation tool-result dropped (call %s, session %s)", call.callId, self._session_id
            )

    async def _handle(self, call: ToolCallEvent) -> tuple[Any, bool]:
        if call.name in self._excluded:
            # Disabled, not hidden: the tool stays on the surface and answers with a refusal.
            return f"{call.name} is disabled for an emanation", False
        args = json.loads(call.arguments or "{}") if call.arguments else {}
        if call.name == "moss_interpret":
            await self._body.interpret(str(args.get("ctml", "")))
            return await self._observe(), False
        if call.name == "moss_reply_first":
            # An emanation has no quick-reply list (it lives on the ego's ghost notice): a line of
            # its own is ordinary moss_interpret with <say>.
            return "no quick-reply list in an emanation session — use moss_interpret", False
        if call.name == "moss_reasoning":
            effort = str(args.get("effort", ""))
            await self._emanation.set_effort(effort)
            return {"effort": effort}, False
        if call.name == "moss_emanation_task_response":
            # On the ego this tool exists so the menu stays identical across off-record calls;
            # an emanation never has a pending task request to answer on its own turn.
            return "no pending emanation-task request in this session", False
        if call.name == "moss_react":
            await self._body.interpret(str(args.get("ctml", "")))
            return "reacted", True
        if call.name == "moss_wait_next":
            await self._body.wait_idle()
            return "yielded", True
        if call.name == "moss_observe":
            if args.get("interrupt") is True:
                await self._body.shell.clear()
            await self._body.wait_idle()
            return await self._observe(), False
        if call.name == "moss_shell_status":
            return self._body.facade.status().description(), False
        if call.name == "moss_channel_facade":
            return await self._channel_facade(args), False
        if call.name == "moss_shell_clear":
            await self._body.shell.clear()
            return "cleared the shell: every channel runtime reset, interpretation stopped", False
        return f"tool {call.name!r} is not mounted in this session", False

    async def _channel_facade(self, args: dict[str, Any]) -> str:
        # Fresh metas first: a proxy group's membership can change under a parked body (a
        # channel handed in or out), and the facade must answer with the shell as it is now.
        await self._emanation.refresh_shell_metas()
        path = str(args.get("channel_path", ""))
        recursive = args.get("recursive", True) is not False
        facade = self._body.facade
        if not recursive:
            text = facade.get_channel_full_facade(path)
            return text or f"no such channel: {path!r}"
        lines = [
            f"{channel_path}: {meta.description or '(no desc)'}"
            for channel_path, meta in facade.channel_metas(available_only=True).items()
            if channel_path.startswith(path)
        ]
        return "\n".join(lines) or f"no channel under {path!r}"

    async def _observe(self) -> dict[str, str]:
        # Fresh metas before signing the moment: a dynamic channel tree (e.g. a mesh proxy
        # group's membership) can change under a parked body, and this moment's facade delta
        # must be the shell as it is now — the same rule as the ego's _observe_metas.
        await self._emanation.refresh_shell_metas()
        moment = self._body.observer.observe()
        moment_ref = f"{self._body.observer.epoch.index}-{moment.index}"
        try:
            # Inject before answering the tool: the next step must read the observation.
            await self._emanation._inject_frame(moment=moment, moment_id=moment_ref)
        except Exception:
            self._logger.exception("emanation moment injection failed (session %s)", self._session_id)
        return {"moment_ref": moment_ref}


class DshEmanationSession(EmanationSession):
    """A dsh session for one emanation run — create, inject, steer, compact, close.

    The body is started and torn down here; the session is one run's transport. The loop
    owns commit and compact policy; this layer only exposes the compact RPC. A session is
    one-shot: the loop creates a new one per run.
    """

    def __init__(
            self,
            connection: DshConnection,
            *,
            info: EmanationInfo,
            # The ghost's own context. The instruction is read when the session is created and the
            # memory at every epoch boundary, so the run always sees the current face.
            ctx: DoloresContext,
            # The body's own paragraphs — the kind's part of the session position. The session
            # builds the ``SessionPosition`` (role, coordinates, scope, tools) and renders the
            # ``<session-position>`` container; a kind never writes the frame around itself.
            position_paragraphs: Sequence[str] | None = None,
            # The dsh workspace this session is grouped under (attach). None — the default —
            # touches no workspace registry record: the session stays ungrouped.
            workspace: Path | None = None,
            # The workspace assigned to this session: its cwd and the directory the kind's
            # session-position names as the place writes belong. None means the run carries a
            # read-only marker instead (a soft convention, like the workspace — the sandbox does
            # not enforce either).
            writable: Path | None = None,
            # The directory the session stands in (cwd / workspace ground); None falls back to
            # `writable`, then the project home.
            cwd: Path | None = None,
            # The body's primary verbs (e.g. reply / commit), applied to the main channel after
            # the system primitives. Not gated: they are why the body exists, not organs.
            main_commands: Callable[[PrimeChannel], None] | None = None,
            anchor: DshSessionAnchor | None = None,
            # This session's model route. Empty provider/model = inherit the ego's current
            # selection at fork time; both must be set together to pin another model. Empty
            # effort = the selected model's own default (or none, for a model without effort
            # options such as a custom Astra provider).
            provider: str = "",
            model: str = "",
            effort: str = "",
            # Per-turn safety; the loop owns the overall task budget.
            turn_timeout: float | None = None,
            # Ego tools this session may see but must not call. Refused, not unmounted.
            exclude_tools: list[str] | None = None,
            # Compaction fallback: force a surface rebuild after this many turns. None disables
            # the automatic trigger; ``compact`` stays callable by the loop.
            compact_after_turns: int | None = None,
            compact_notice: str = "",
            # The title the human sees for this session (dsh web session list). Empty = the
            # default `Δ <kind>/<name>` form.
            title: str = "",
            # This body's organs. Mounted as gated virtual children of the main channel: the
            # model sees the catalog and opens the one it needs, so an emanation starts thin.
            channels: list[Channel] | None = None,
            # Buckets re-delivered at every epoch boundary. The loop's motive lives here: a
            # compaction may drop the conversation, never why this run exists.
            epoch_context: dict[str, Callable[[], list[Message]]] | None = None,
            # Async providers that refresh an epoch bucket before every epoch opens (the
            # session's own workspace_ground is one; a kind's rendered memento view is another).
            # Sync epoch_context providers can only hand back what a refresher last rendered.
            epoch_refreshers: Sequence[Callable[[], Awaitable[None]]] | None = None,
            # A default face for a workspace with no GROUND.md of its own — the kind's desk.
            # A desk that writes its own GROUND.md overrides it.
            workspace_ground_template: str | None = None,
            # A minimal body carries the session position and its own (empty) facade baseline:
            # no memory snapshot, no workspace ground, no messagebox subscription.
            minimal: bool = False,
            # The ghost's IoC container: the body shell is a child, so the in-space channels
            # (messagebox, memento, ground) resolve the same services the ego does.
            parent_container: object | None = None,
            logger: logging.Logger | None = None,
            session_ledger: object | None = None,
    ) -> None:
        """
        :param connection: the connection this emanation lives on.
        :param info: the identity of this session — its address and its description.
        :param ctx: the ghost's context; instruction and memory are read from it at their boundaries.
        :param position_paragraphs: the kind's own paragraphs for the session position.
        :param workspace: the dsh workspace to attach this session to; None keeps it ungrouped.
        :param writable: the assigned workspace (cwd) — None means the run carries a read-only
            marker in its session-position, with the cwd falling back to the ghost's project home.
        :param main_commands: a builder for the body's primary verbs, applied to the main channel.
        :param anchor: the coordinate to fork from; None starts an empty conversation.
        :param provider: model provider route to pin for this session; empty inherits the ego.
        :param model: model id to pin for this session; empty inherits the ego.
        :param effort: fixed thinking depth for this session; empty uses the model's default.
        :param exclude_tools: inherited ego tools to refuse when called.
        :param compact_after_turns: the fallback turn budget for an automatic compaction.
        :param compact_notice: the notice that replaces the compacted surface.
        :param channels: organs exposed as gated children of the body's main channel.
        :param epoch_context: epoch buckets registered before the first frame and kept across
            every compaction.
        :param epoch_refreshers: async refreshers run before every epoch opens — the session's
            workspace_ground plus whatever a kind renders asynchronously.
        :param workspace_ground_template: a default face for a workspace with no GROUND.md of
            its own; a desk that writes GROUND.md overrides it.
        """
        self._connection = connection
        self._info = info
        self._ctx = ctx
        self._workspace = Path(workspace) if workspace is not None else None
        self._writable = Path(writable) if writable is not None else None
        # The session cwd: an explicit stand (read-only recall sits in its target directory),
        # else the assigned workspace, else the project home.
        if cwd is not None:
            self._cwd = Path(cwd)
        elif self._writable is not None:
            self._cwd = self._writable
        else:
            self._cwd = Path(ctx.project_home)
        self._main_commands = main_commands
        self._anchor = anchor
        self._provider = (provider or "").strip()
        self._model = (model or "").strip()
        if (self._provider == "") != (self._model == ""):
            raise ValueError("emanation session: provider and model must be provided together")
        self._effort = (effort or "").strip()
        # The model identity behind the `model` named notice: what the session declares / pinned
        # at create until the first request/header arrives, then what it actually requested with.
        # Memory only — the notice is read on every meta refresh, so it must never do I/O.
        if self._provider and self._model:
            self._model_identity: tuple[str, str, str] | None = (
                self._provider, self._model, self._effort,
            )
        elif self._effort:
            self._model_identity = ("", "", self._effort)
        else:
            self._model_identity = None
        self._turn_timeout = turn_timeout
        self._excluded = frozenset(exclude_tools or ())
        self._title = (title or "").strip()
        # The session position is built once from data this object already holds: the protocol
        # owns the container and the coordinates, the kind owns only its paragraphs. It is the
        # first block of the epoch opening frame (before memory) and is re-delivered verbatim on
        # every epoch rebuild. ``session_id`` is filled once dsh has minted the session.
        self._position = SessionPosition(
            address=f"emanation/{info.kind}/{info.name}",
            title=self.title,
            cwd=str(self._cwd),
            writable=str(self._writable) if self._writable is not None else "",
            fork=anchor.describe() if anchor is not None else "",
            excluded=sorted(self._excluded),
            paragraphs=list(position_paragraphs or ()),
        )
        self._compact_after_turns = compact_after_turns
        self._compact_notice = compact_notice
        self._last_compact_turn = 0
        self._compacting = False
        self._minimal = minimal
        self._channels = list(channels or ())
        self._epoch_context = dict(epoch_context or {})
        self._epoch_refreshers: list[Callable[[], Awaitable[None]]] = list(epoch_refreshers or ())
        # The workspace's field, rendered at every epoch opening. It is session-level, not a
        # kind's: every body stands somewhere, and the face of that place is the same question
        # for all of them. The provider is sync because the observer's epoch hooks are sync;
        # the async render happens before the body opens and on every compaction.
        self._workspace_ground: list[Message] = []
        self._workspace_ground_template = workspace_ground_template
        self._parent_container = parent_container
        self._session_ledger = session_ledger
        self._archived = False
        # Idle message-box hint: the box's thread-safe callback sets this loop's event; the
        # loop's park consumes it. `archive` rooms never set it.
        self._messagebox_box: object | None = None
        self._messagebox_address = ""
        self._messagebox_dispose: Callable[[], None] | None = None
        self._messagebox_event: asyncio.Event | None = None
        self._messagebox_room = ""
        self._messagebox_level = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._logger = logger or logging.getLogger(__name__)
        self._stack = contextlib.AsyncExitStack()
        self._body: _Body | None = None
        self._session: DshSession | None = None
        self._session_id: str | None = None
        self._token: str | None = None
        self._pump: _ToolPump | None = None
        self._inject_index = 0
        self._running = False

    # ── read surface ──────────────────────────────────────────────────

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def ctx(self) -> DoloresContext:
        return self._ctx

    @property
    def anchor(self) -> DshSessionAnchor | None:
        return self._anchor

    @property
    def session_position(self) -> SessionPosition:
        """Where this session stands — the structured position carried by its epoch frames."""
        return self._position

    @property
    def title(self) -> str:
        """The dsh session's title — the kind's given title wins over the default form."""
        if self._title:
            return self._title
        return super().title

    def excluded_tools(self) -> list[str]:
        return sorted(self._excluded)

    @property
    def shell(self) -> MOSShell[PrimeChannel]:
        return self._require_body().shell

    @property
    def observer(self) -> Observer:
        return self._require_body().observer

    @property
    def session(self) -> DshSession:
        return self._require_session()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def thinking_token(self) -> str | None:
        return self._token

    @property
    def model_identity(self) -> tuple[str, str, str] | None:
        """(provider, model, effort) — the declared/pinned value or the last request/header.

        The source of the `model` named notice on this body's main channel, shared with the ego's
        root. In memory only: meta refresh reads it on every call, so it must never touch I/O.
        """
        return self._model_identity

    # ── lifecycle ─────────────────────────────────────────────────────

    def build_main_channel(self) -> PrimeChannel:
        """Build this body's root channel: CTML primitives plus gated organs.

        Public-internal: called by ``__aenter__`` and readable by tests without a live dsh.
        The root stays thin — a channel passed here is declared as a **virtual** child, and
        ``gate=True`` keeps every one of them closed until the model mounts it. The catalog
        (name + description) is in the facade's notice, so the model knows what it can open.
        """
        # The message-box read face is a direct child: its notice is the in-turn surface for
        # new messages, and the idle hint only has to wake the run. The other organs stay
        # gated — the body starts thin, and the model mounts what it needs.
        visible = [] if self._minimal else [
            channel for channel in self._channels if channel.name() == "messagebox"
        ]
        organs = [channel for channel in self._channels if channel.name() != "messagebox"]
        main = new_shell_main_channel(
            description=f"the body of {self._info.unique_name}",
            gate=bool(organs),
        )
        # Emanations get the primitives minus `exec`: exec spawns processes and reaches the
        # IoC container, so it would be a back door around the session's own sandbox/writable
        # boundary (and around the read-only rule) — it belongs to the ego's body only.
        inject_system_primitives(main, with_exec=False)
        # The `model` named notice — the same sentence the ego's root carries (one shared
        # formatter), so a body always knows which brain and thinking depth it is running on.
        # It changes on effort-only switches too, where DSH itself sends no model-changed line.
        from ghoshell_moss.ghosts.dolores.model_channel import identity_text

        main.build.named_notices(lambda: {"model": identity_text(self._model_identity)})
        if self._main_commands is not None:
            self._main_commands(main)
        if visible:
            main.import_channels(*visible)
        if organs:
            children: dict[str, Channel] = {}
            for channel in organs:
                name = channel.name()
                if name in children:
                    raise ValueError(f"duplicate channel name {name!r} in one emanation body")
                children[name] = channel
            main.build.virtual_children(lambda: dict(children))
        return main

    async def _refresh_workspace_ground(self) -> None:
        """Render the session's place into the epoch bucket — sync provider, async fill.

        The observer's epoch hooks are synchronous, so the face is rendered here and the
        provider only hands over the cached messages. Registering the key even when the render
        is empty keeps the bucket's identity stable: a later compaction can fill it without
        rebuilding the body.
        """
        from .ground import render_workspace_ground

        self._workspace_ground = await render_workspace_ground(
            self._cwd,
            self._ctx,
            template=self._workspace_ground_template,
            logger=self._logger,
        )
        self._epoch_context["workspace_ground"] = lambda: list(self._workspace_ground)

    async def _refresh_epoch_context(self) -> None:
        """Refresh every async epoch bucket before an epoch opens.

        The one lifecycle point: called on session open and on every compaction, right before
        the observer snapshots the epoch. A failure keeps the previous face — a missing bucket
        is never a failed session.
        """
        if self._minimal:
            return
        await self._refresh_workspace_ground()
        for refresh in self._epoch_refreshers:
            try:
                await refresh()
            except Exception:
                self._logger.exception(
                    "emanation: epoch refresher failed for %s — keeping the previous face",
                    self._info.unique_name,
                )

    async def __aenter__(self) -> DshEmanationSession:
        if self._running:
            return self
        self._running = True
        await self._stack.__aenter__()
        if not self._minimal:
            self.open_messagebox()
        try:
            # Every async epoch bucket is part of the first frame too: render before the body
            # starts so the opening epoch already carries the place and whatever the kind
            # renders; a render failure is a missing bucket, never a failed session.
            await self._refresh_epoch_context()
            self._body = _Body(
                self._info.unique_name,
                main_channel=self.build_main_channel(),
                epoch_context=self._epoch_context,
                parent_container=self._parent_container,
                logger=self._logger,
            )
            await self._stack.enter_async_context(self._body)
            result = await self._connection.call(
                _CREATE_ROUTE, self.create_payload(self._instruction())
            )
            self._session_id = str(result["sessionId"])
            self._position.session_id = self._session_id
            self._token = result.get("thinkingToken")
            if self._session_ledger is not None:
                try:
                    self._session_ledger.record_open(
                        session_id=self._session_id,
                        kind=self._info.kind,
                        name=self._info.name,
                        title=self.title,
                        cwd=str(self._cwd),
                    )
                except Exception:
                    self._logger.warning("emanation session ledger: record_open failed", exc_info=True)
            self._session = self._connection.attach_session(self._session_id, self._logger)
            await self._stack.enter_async_context(self._session)
            # Model identity: ``request/header`` is the observed truth (provider / model / effort)
            # — the same source the ego's notice reads, and the one that reconciles a pin or a
            # ``moss_reasoning`` declaration once the next request lands.
            self._session.on_session_event("request/header", self.observe_request_header)
            # Per-turn meta refresh: the shell's channel tree may have changed while the run was
            # parked (e.g. a mesh proxy group gained or lost a node channel).
            self._session.on_session_event("turn/start", self.refresh_on_turn_start)
            self._pump = _ToolPump(
                connection=self._connection,
                session=self._session,
                session_id=self._session_id,
                body=self._body,
                emanation=self,
                excluded=self._excluded,
                logger=self._logger,
            )
            self._pump.start()
            # The session-level frame is built here, not by the caller: the session position
            # opens the frame, ahead of memory and the epoch.
            await self._inject_session_frame()
        except BaseException:
            self._running = False
            session_id, token = self._session_id, self._token
            with contextlib.suppress(Exception):
                await self._stack.__aexit__(None, None, None)
            self._body = None
            self._session = None
            self._session_id = None
            self._token = None
            if session_id is not None:
                # The open failed after the session was minted. Revoke the identity so the
                # half-open conversation cannot answer as an emanation; its log stays readable.
                await self._revoke(session_id, token)
            raise
        self._logger.info(
            "emanation session %s opened (dsh session %s)", self._info.unique_name, self._session_id
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._messagebox_dispose is not None:
            with contextlib.suppress(Exception):
                self._messagebox_dispose()
            self._messagebox_dispose = None
        self._messagebox_box = None
        self._messagebox_event = None
        self._loop = None
        if self._pump is not None:
            with contextlib.suppress(Exception):
                await self._pump.stop()
            self._pump = None
        session_id, token = self._session_id, self._token
        self._session_id = None
        self._session = None
        self._token = None
        self._running = False
        with contextlib.suppress(Exception):
            await self._stack.__aexit__(exc_type, exc_val, exc_tb)
        self._body = None
        if session_id is not None:
            # The gate closes: the identity is revoked, nothing else. The conversation keeps its
            # log and its live agent; with no record it is no longer an emanation, so its next
            # step takes the plugin's bypass branch (read-only, stamped). Archiving is a separate
            # act, and whether to take it is the loop's business — not this bracket's.
            await self._revoke(session_id, token)
            if self._session_ledger is not None and not self._archived:
                try:
                    self._session_ledger.mark_closed(session_id)
                except Exception:
                    pass
            self._logger.info("emanation session %s closed", self._info.unique_name)

    async def _revoke(self, session_id: str, token: str | None) -> None:
        """Drop the emanation identity. Idempotent: an already-revoked id is not an error."""
        with contextlib.suppress(Exception):
            await self._connection.call(
                _CLOSE_ROUTE, {"sessionId": session_id, "thinkingToken": token},
            )

    async def archive(self) -> None:
        """Put this conversation away — hide it and release its live handle.

        A one-way act on the session; whether to take it is decided by the loop. Re-entering
        afterwards is a fresh session, never this one. The tool pump stops first: archiving tears
        the agent down, and a pump reading a torn-down session is a race with no reader.
        """
        if self._session_id is None:
            return
        if self._pump is not None:
            with contextlib.suppress(Exception):
                await self._pump.stop()
            self._pump = None
        omega = omega_title(self.title)
        rename = getattr(self._connection, "rename_session", None)
        if callable(rename):
            try:
                await rename(self._session_id, omega)
            except Exception:
                self._logger.warning(
                    "emanation session %s: Ω rename failed", self._session_id, exc_info=True,
                )
        await self._connection.call(
            _ARCHIVE_ROUTE, {"sessionId": self._session_id, "thinkingToken": self._token},
        )
        self._archived = True
        if self._session_ledger is not None:
            try:
                self._session_ledger.mark_archived(self._session_id, omega=omega)
            except Exception:
                pass

    def open_messagebox(self) -> None:
        """Subscribe to this account's message-box updates for the idle hint.

        Public-internal: ``__aenter__`` calls it; a test or a transport that needs the hint
        without a dsh may call it directly. Calling it twice is harmless — the second call
        replaces the subscription.
        """
        container = self._parent_container
        if container is None:
            return
        try:
            from ghoshell_moss.core.blueprint.message_bus import MessageBus

            bus = container.get(MessageBus)
            if bus is None:
                return
            self._messagebox_address = f"emanation/{self._info.kind}/{self._info.name}"
            box = bus.account(self._messagebox_address)
            self._messagebox_box = box
            self._messagebox_event = asyncio.Event()
            self._loop = asyncio.get_running_loop()
            self._messagebox_dispose = box.on_update(self._on_messagebox_update)
        except Exception:
            self._logger.debug("emanation: messagebox hint unavailable", exc_info=True)

    def _on_messagebox_update(self, message: object) -> None:
        """A box update, on the sender's thread: filter the tier and wake the loop."""
        box = self._messagebox_box
        loop = self._loop
        event = self._messagebox_event
        if box is None or loop is None or event is None:
            return
        try:
            room = getattr(message, "room", "")
            view = box.view(room)
            if view is None or view.notice_level in ("archive", "silent"):
                return
            if view.unread <= 0:
                # A system message (or a room already read): nothing raised unread, so this is
                # not a wake — system/* lifecycle lines land silently and are read on the next
                # real unread (D17 messagebox contract).
                return
            self._messagebox_room = room
            self._messagebox_level = view.notice_level
            loop.call_soon_threadsafe(event.set)
        except Exception:
            self._logger.debug("emanation: messagebox hint ignored", exc_info=True)

    def read_inbox(self) -> tuple[list[Message], list[str]]:
        """Drain this account's inbox after its cursor; list other hinted rooms with unread.

        Public-internal: the emanation loop calls it when it idles or wakes on a message-box
        hint, so the inbox messages arrive as turn inputs without a `read` call. The cursor
        advances with the read (same read model as the `messagebox` channel).
        """
        box = self._messagebox_box
        address = self._messagebox_address
        if box is None or not address:
            return [], []
        from ghoshell_moss.core.blueprint.message_bus import inbox_address

        messages: list[Message] = []
        try:
            while True:
                page = box.read(address, limit=100)  # type: ignore[attr-defined]
                if not page:
                    break
                messages.extend(page)
                if len(page) < 100:
                    break
        except Exception:
            self._logger.debug("emanation: reading the inbox failed", exc_info=True)
        others: list[str] = []
        try:
            inbox = inbox_address(address)
            for view in box.views():  # type: ignore[attr-defined]
                if view.room != inbox and view.unread > 0 and view.notice_level == "hint":
                    others.append(view.room)
        except Exception:
            self._logger.debug("emanation: listing hinted rooms failed", exc_info=True)
        return messages, others

    async def wait_messagebox_hint(self, timeout: float) -> Message | None:
        """Wait for a visible message-box update; ``None`` on timeout.

        The notice level is the filter: ``archive`` and ``silent`` never wake, ``hint``
        does. The returned
        message is the hint to inject; the body reads the actual message from its
        ``messagebox`` channel and decides how to answer.
        """
        event = self._messagebox_event
        if event is None:
            return None
        try:
            await asyncio.wait_for(event.wait(), timeout=max(0.0, timeout))
        except asyncio.TimeoutError:
            return None
        event.clear()
        room = self._messagebox_room or "unknown room"
        level = self._messagebox_level or "hint"
        return Message.new(
            tag="messagebox_hint",
            attributes={"room": room, "level": level},
        ).with_content(
            f"A new message arrived in `{room}` (notice: {level}). Read the `messagebox` "
            "channel; if it needs you, reply with `send`. This is a message, not a task — "
            "`wait_next` ends the turn."
        )

    async def is_busy(self) -> bool:
        """Whether someone is mid-turn (or queued) in this conversation right now.

        Answered by the kernel, not by the last event seen. An unreadable state answers True:
        a conversation that cannot be checked is not one to put away under its speaker.
        """
        session = self._session
        if session is None:
            return False
        try:
            state = await session.session_state()
        except Exception:
            self._logger.warning(
                "emanation session %s: state unreadable", self._info.unique_name, exc_info=True,
            )
            return True
        return bool(getattr(state, "running", False) or getattr(state, "hasPending", False))

    # ── verbs ─────────────────────────────────────────────────────────

    async def inject(self, messages: list[Message]) -> None:
        """Queue messages at the session's pre-step — the public input surface.

        No moment protocol leaks here: the session builds the frame from the messages. The
        session-level frame (position + memory + epoch) is the session's own concern; the
        caller only hands it the input that should reach the next step.
        """
        self._require_session()
        self._inject_index += 1
        moment_id = f"{self._require_body().observer.epoch.index}-{self._inject_index}"
        moment = Moment(id=moment_id, index=self._inject_index)
        moment.with_inputs("inputs", list(messages))
        await self._inject_frame(moment=moment, moment_id=moment_id)

    async def _inject_session_frame(self, *, reason: str = "") -> None:
        """Build and queue the session-level frame: position → memory → epoch.

        Called only by the session itself: once when the session opens (including a fork) and
        once after each compaction rebuild. The session position is the first block of the
        opening, ahead of memory, and travels with the same epoch index.
        """
        epoch_index, epoch = self._require_body().epoch_payload()
        await self._inject_frame(
            memory=self._memory_snapshot(),
            position=_message_blocks(self._position.as_message()),
            epoch=epoch,
            epoch_index=epoch_index,
            notices=[reason] if reason else None,
        )

    def _memory_snapshot(self) -> list[Message]:
        if self._minimal:
            return []
        return list(self._ctx.memories())

    async def compact(self, *, cut_turn: int, notice: str) -> None:
        """Replace the session surface up to ``cut_turn`` with ``notice`` — the compact RPC.

        A caller may invoke it, but the automatic trigger and the surface rebuild are the
        session's own fallback (see ``_maybe_compact``). This method performs the replacement
        only; it does not re-inject the epoch.
        """
        self._require_session()
        await self._connection.call(_COMPACT_ROUTE, {
            "sessionId": self._session_id,
            "thinkingToken": self._token,
            "cut_turn": cut_turn,
            "notice": notice,
        })

    async def _maybe_compact(self, turn: int) -> None:
        """Compaction fallback: rebuild the surface after ``compact_after_turns`` turns.

        A missing threshold disables the automatic trigger; an explicit ``compact`` call still
        works. The check is bounded (one attempt per window, never a retry storm).
        """
        if self._compact_after_turns is None or self._compacting:
            return
        if turn - self._last_compact_turn < self._compact_after_turns:
            return
        await self._compact(turn)

    async def _rebuild_surface(self, turn: int, notice: str, *, reason: str) -> bool:
        """Replace the surface up to ``turn`` with ``notice`` and open a fresh epoch.

        Shared by the automatic compaction and the model-driven fold: one guard flag, one
        failure policy (the old surface stays a working surface; the failure is logged and the
        session continues), and the epoch frame re-injected so the place and the kind's buckets
        are fresh. Returns whether the rebuild succeeded.
        """
        self._compacting = True
        ok = False
        try:
            await self.compact(cut_turn=turn, notice=notice)
            # The surface is gone; the place and the kind's rendered buckets may have changed
            # under it. Refresh them before the new epoch snapshots them, so a rebuild cannot
            # keep a stale face.
            await self._refresh_epoch_context()
            # A new epoch makes the emanation's own frame the latest one again.
            self._require_body().observer.new_epoch()
            await self._inject_session_frame(reason=reason)
            ok = True
        except Exception:
            self._logger.exception(
                "emanation session %s %s failed at turn %s; continuing on the old surface",
                self._info.unique_name, reason, turn,
            )
        finally:
            self._last_compact_turn = turn
            self._compacting = False
        return ok

    async def _compact(self, turn: int) -> None:
        notice = self._compact_notice or (
            "The conversation before this point was compacted. The shared memory and the "
            "epoch below are the surface you keep."
        )
        if await self._rebuild_surface(turn, notice, reason="compacted"):
            self._logger.info(
                "emanation session %s compacted at turn %s", self._info.unique_name, turn,
            )

    async def fold(self, *, cut_turn: int, notice: str) -> None:
        """Replace the surface up to ``cut_turn`` with a note and open a fresh epoch.

        The model-driven fold (a kind's ``commit(op="replan")``): like the automatic compaction,
        but the notice is the run's own note and the caller picks the cut. The epoch frame
        (position, memory, epoch buckets) is re-injected so the next turn starts from the note.
        """
        self._require_session()
        await self._rebuild_surface(cut_turn, notice, reason="replan")

    async def cancel(self) -> None:
        """Cancel the current dsh turn, keep the session alive."""
        await self._require_session().cancel()

    async def _inject_frame(
            self,
            moment: Moment | None = None,
            *,
            moment_id: str = "",
            memory: list[Message] | None = None,
            position: list[dict[str, Any]] | None = None,
            epoch: list[dict[str, Any]] | None = None,
            epoch_index: int | None = None,
            notices: list[str] | None = None,
    ) -> None:
        """Internal transport: queue one frame at the session's pre-step."""
        self._require_session()
        if moment is not None and not moment_id:
            moment_id = f"{self._require_body().observer.epoch.index}-{moment.index}"
        payload: dict[str, Any] = {
            "sessionId": self._session_id,
            "thinkingToken": self._token,
            "moment": _moment_payload(moment, moment_id) if moment is not None else None,
            "memory": _flatten(memory),
            "position": position or None,
            "epoch": epoch or None,
            "epochIndex": epoch_index,
            "notices": [notice for notice in (notices or []) if notice],
        }
        await self._connection.call(_INJECT_ROUTE, payload)

    async def steer(
            self,
            messages: list[Message],
            *,
            timeout: float | None = None,
    ) -> DshRunResult:
        """Drive exactly one dsh turn and return what it produced.

        The caller injects the frame first; this only sends the input that opens the turn.
        """
        session = self._require_session()
        text = "\n".join(
            msg.to_content_string() for msg in messages if not msg.is_empty()
        ).strip()
        if not text:
            raise ValueError("steer needs at least one non-empty message")
        # One step is one per-step injection, not one new turn. dsh's queue (followup) only
        # opens a turn; `steer` lands in the next-step slot and wakes the driver — that is the
        # per-step-start semantics the thread needs. A live turn is stale work (the loop is
        # serial), so cancel it first; cancel is a no-op on an idle agent, and dsh's own
        # waking-after-abort rule resolves the race between the abort and this steer.
        try:
            await session.cancel()
        except Exception:
            self._logger.warning(
                "emanation session %s could not cancel its stale turn before steer",
                self._info.unique_name, exc_info=True,
            )
        result = await session.run(text, mode="steer", timeout=timeout or self._turn_timeout)
        if not _run_opened_by(result.events, text):
            raise EmanationForeignTurnError(
                f"emanation session {self._info.unique_name}: turn {result.turn} was not opened "
                f"by this prompt — another writer spoke into the session"
            )
        # Compaction is part of the session's surface governance: check after the turn, before
        # the next prompt would be written.
        await self._maybe_compact(result.turn)
        return result

    async def observe_request_header(self, event: SessionEvent) -> None:
        """request/header 回调 — 用真实请求配置校准模型身份, 供 main channel 的 ``model`` notice 读.

        Public-internal: the session event subscription calls it; readable by tests without a
        live dsh.
        """
        header = model_from_event(RequestHeader, event)
        if header is None:
            return
        config = header.header.config
        self._set_model_identity(config.provider, config.model, config.reasoningEffort or "")

    async def refresh_shell_metas(self) -> None:
        """Refresh the body shell's channel metas — before each observe, and once per turn.

        Public-internal: ``_ToolPump._observe`` and the ``turn/start`` subscription call it;
        readable by tests without a live dsh. A refresh failure is logged and never sinks the
        turn.
        """
        body = self._body
        if body is None:
            return
        shell = body.shell
        if shell is None:
            return
        try:
            await shell.refresh_metas(timeout=5.0)
        except Exception:
            self._logger.warning(
                "emanation session %s: shell meta refresh failed",
                self._info.unique_name, exc_info=True,
            )

    async def refresh_on_turn_start(self, event: SessionEvent) -> None:
        """turn/start callback — per-turn refresh so each turn opens on the current channel tree.

        Public-internal: the session event subscription calls it; readable by tests without a
        live dsh.
        """
        await self.refresh_shell_metas()

    def _set_model_identity(self, provider: str, model: str, effort: str) -> None:
        """The single mutation point for the notice's identity — declaration and observation alike."""
        observed = (provider or "", model or "", effort or "")
        if observed != self._model_identity:
            self._model_identity = observed

    async def set_effort(self, effort: str) -> None:
        """Declare a new thinking depth for the rest of this session (`moss_reasoning`).

        Uses the plugin's emanation-only selection route (``selectForNextRequest``): it takes
        effect on the next request without touching the human's global default. The declaration
        moves the notice immediately; ``request/header`` later reconciles it.
        """
        self._effort = (effort or "").strip()
        current = self._model_identity or ("", "", "")
        self._set_model_identity(current[0], current[1], self._effort)
        self._require_session()
        await self._connection.call(_SELECT_ROUTE, {
            "sessionId": self._session_id,
            "thinkingToken": self._token,
            "effort": self._effort,
        })

    async def set_model(self, provider: str, model: str, effort: str = "") -> None:
        """Pin this session's model route (and optional effort) for its next request.

        The same emanation-only ``selectForNextRequest`` route is used — never the DSH
        ``session/selectModel`` write path that also saves a deployment default. Passing an
        empty effort lets the target model choose its own default (or no effort at all).
        """
        provider = (provider or "").strip()
        model = (model or "").strip()
        if not provider or not model:
            raise ValueError("set_model: provider and model are both required")
        self._provider = provider
        self._model = model
        self._effort = (effort or "").strip()
        self._set_model_identity(self._provider, self._model, self._effort)
        self._require_session()
        await self._connection.call(_SELECT_ROUTE, {
            "sessionId": self._session_id,
            "thinkingToken": self._token,
            "provider": self._provider,
            "model": self._model,
            "effort": self._effort,
        })

    # ── payloads ──────────────────────────────────────────────────────

    def _instruction(self) -> str:
        """The ego's instruction, verbatim — the fork's prefix must stay byte-identical.

        ``ctx.instruction()`` already carries the CTML meta grammar (it is the first section of
        the ghost's system prompt); appending a shell's ``meta_instruction()`` here duplicated
        17k characters and broke the shared prefix from the first section on.
        """
        return self._ctx.instruction()

    def create_payload(self, instruction: str) -> dict[str, Any]:
        """The create RPC body. Public-internal: called by ``__aenter__``, read by the tests so
        what the session will ask dsh for is checkable without a live connection."""
        payload: dict[str, Any] = {
            # The session cwd (the assigned workspace, when one is set) — the create payload has
            # no separate writable field.
            "project_home": str(self._cwd),
            "project_name": f"emanation:{self._info.unique_name}",
            "title": self.title,
            "instruction": instruction,
            # Every emanation runs unconfined by the dsh sandbox (`danger-full-access`): the OS
            # boundary is the host supervisor's sandbox, and a nested Seatbelt cannot start —
            # dsh's per-session sandbox would only break its tools. The assigned workspace (or
            # the read-only marker) is a convention carried in the session-position.
            "permission": "danger-full-access",
        }
        if self._provider:
            # An explicit per-session model route. Absent provider/model, the fork inherits the
            # ego's selection (provider / model / effort) at create time.
            payload["provider"] = self._provider
            payload["model"] = self._model
        if self._effort:
            # Empty effort means the selected model's own default, not the previous model's
            # depth (a custom Astra route has no effort options at all).
            payload["reasoning_effort"] = self._effort
        if self._workspace is not None:
            # Attach to this dsh workspace (created if absent). dsh validates that the session's
            # cwd equals the workspace path, so this can only name the cwd's own workspace.
            payload["workspace"] = str(self._workspace)
        anchor = self._anchor
        if anchor is not None:
            source: dict[str, Any] = {
                "session_id": anchor.session_id,
                "start_turn": 0,
                "end_turn": anchor.turn or 0,
            }
            if anchor.seq is not None:
                source["end_seq"] = anchor.seq
            payload["source"] = source
        return payload

    # ── internals ─────────────────────────────────────────────────────

    def _require_body(self) -> _Body:
        if self._body is None:
            raise RuntimeError("emanation body is not started — use it as an async context")
        return self._body

    def _require_session(self) -> DshSession:
        if self._session is None:
            raise RuntimeError("emanation session is not started — use it as an async context")
        return self._session

    async def to_anchor(self) -> DshSessionAnchor:
        """Cut a coordinate at the current position, so a later run can fork here."""
        return await self._require_session().anchor()


def _flatten(messages: list[Message] | None) -> list[dict[str, Any]] | None:
    """A list of messages → one flat block list (containers keep their own tags)."""
    if not messages:
        return None
    blocks: list[dict[str, Any]] = []
    for message in messages:
        blocks.extend(_message_blocks(message))
    return blocks or None
