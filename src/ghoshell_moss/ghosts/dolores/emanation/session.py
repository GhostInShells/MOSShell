"""One dsh session as an emanation's body.

An emanation is a separate self: its own shell (channels and command runtime), its own shell
trajectory and moments observer, and one dsh session driven by an outer loop. The session owns
the transport — create / steer / inject / answer tool calls / close. Commit and compaction are
policy, owned by the loop above; this layer only exposes the refs and the compact RPC.

Lifecycle (the order is load-bearing):

    body (shell → trajectory → observer)  →  dsh session  →  turns  →  close

The body starts first: the trajectory requires a running shell, and the epoch's baseline is the
shell facade. A session created before its shell would answer tool calls nobody can execute.

The body lives in this module; it can move out once the shell seam earns a separate module.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ghoshell_moss.core.blueprint.moment import BaseMomentsObserver, Moment, Observer
from ghoshell_moss.core.blueprint.shell_trajectory import MShellContextFacade, MShellTrajectory
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.ctml import new_ctml_shell
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    AssistantMessageEvent,
    DshConnection,
    DshSession,
    DshSessionAnchor,
    SessionEvent,
    TokenUsage,
    ToolCallEvent,
    TurnEnd,
    TurnStart,
    model_from_event,
)
from ghoshell_moss.message import Message

__all__ = [
    "EmanationForeignTurnError",
    "EmanationInfo",
    "EmanationName",
    "EmanationRun",
    "EmanationSession",
]

EmanationName = str

_EMANATION_API = "/moss-api/ghost/dolores/emanation"
_CREATE_ROUTE = f"{_EMANATION_API}/create"
_INJECT_ROUTE = f"{_EMANATION_API}/inject"
_COMPACT_ROUTE = f"{_EMANATION_API}/compact"
_CLOSE_ROUTE = f"{_EMANATION_API}/close"
_TOOL_RESULT_ROUTE = "/moss-api/ghost/dolores/tool-result"

# The tools an emanation may speak. They are the ego's names with the semantics this session
# gives them: interpret is blocking, wait_next/react close the turn. Everything else is not
# mounted, so a call that still arrives is answered with an error rather than left hanging.
_EMANATION_TOOLS = frozenset({
    "moss_interpret",
    "moss_observe",
    "moss_react",
    "moss_wait_next",
    "moss_shell_status",
    "moss_channel_facade",
    "moss_shell_clear",
})

# One turn is a bounded wait: a broken plugin must surface as a timeout, not as a session that
# never returns. The loop above may override it.
DEFAULT_TURN_TIMEOUT = 600.0


class EmanationInfo(BaseModel):
    """What an emanation is, before it has a session — the address the runtime routes by."""

    name: str = Field(
        description="name of the emanation",
    )
    # name + description are the instance-level listing pair; neither may be empty.
    description: str = Field(
        min_length=1,
        description="description of the emanation",
    )
    kind: str = Field(
        description="driver kind of the emanation",
    )

    @property
    def unique_name(self) -> EmanationName:
        return f"{self.kind}/{self.name}"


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


@dataclass
class EmanationRun:
    """What one steer returned — the loop's input for its next decision."""

    session_id: str
    turn: int
    final_response: str
    stop_reason: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    events: list[SessionEvent] = field(default_factory=list)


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
            logger: logging.Logger | None = None,
    ) -> None:
        self._name = name
        self._main_channel = main_channel
        self._max_moments = max_moments
        self._logger = logger or logging.getLogger(__name__)
        self._shell: Any = None
        self._trajectory: MShellTrajectory | None = None
        self._observer: BaseMomentsObserver | None = None
        self._disposers: list[Callable[[], None]] = []

    async def __aenter__(self) -> _Body:
        try:
            self._shell = new_ctml_shell(
                self._name,
                main_channel=self._main_channel,
                experimental=False,
            )
            await self._shell.__aenter__()
            await self._shell.refresh_metas(timeout=5.0)
            self._trajectory = MShellTrajectory(self._shell)
            await self._trajectory.__aenter__()
            self._observer = BaseMomentsObserver(self._max_moments, logger=self._logger)
            self._wire()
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

    def ctml_meta(self) -> str:
        """The CTML grammar this body speaks — for callers whose base prompt does not carry it."""
        meta = self._shell.meta_instruction()
        return meta.strip() if meta else ""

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

    def with_epoch_context(
            self, key: str, provider: Callable[[], list[Message]]
    ) -> Callable[[], None]:
        """Register one epoch context bucket (the loop's reminder/memento go here)."""
        return self._observer.with_epoch_context(key, provider)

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
            emanation: EmanationSession,
            logger: logging.Logger,
    ) -> None:
        self._connection = connection
        self._session = session
        self._session_id = session_id
        self._body = body
        self._emanation = emanation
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
        args = json.loads(call.arguments or "{}") if call.arguments else {}
        if call.name == "moss_interpret":
            await self._body.interpret(str(args.get("ctml", "")))
            return await self._observe(), False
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
            return self._channel_facade(args), False
        if call.name == "moss_shell_clear":
            await self._body.shell.clear()
            return "cleared the shell: every channel runtime reset, interpretation stopped", False
        return f"tool {call.name!r} is not mounted in this session", False

    def _channel_facade(self, args: dict[str, Any]) -> str:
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
        moment = self._body.observer.observe()
        moment_ref = f"{self._body.observer.epoch.index}-{moment.index}"
        try:
            # Inject before answering the tool: the next step must read the observation.
            await self._emanation._inject_frame(moment=moment, moment_id=moment_ref)
        except Exception:
            self._logger.exception("emanation moment injection failed (session %s)", self._session_id)
        return {"moment_ref": moment_ref}


class EmanationSession:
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
            # The loop/meta passes ctx.instruction() here; the session never holds the context.
            instruction: str,
            # The loop/meta passes ctx.project_home (or an explicit workspace); required here.
            workspace: Path,
            # None means a read-only session (the create payload's permission).
            writable: Path | None = None,
            # The emanation's own organ tree. None keeps a bare shell — fine for a kind whose
            # CTML is only its private scratch, wrong for one that must act on channels.
            main_channel: PrimeChannel | None = None,
            anchor: DshSessionAnchor | None = None,
            # The dsh session title. Empty = the instance's unique name. A kind with an owner
            # should pass its own face, e.g. "Δ deep_reasoning/<thread>" — the title is the only
            # session-level label dsh v0.2.0 carries (there is no recap field).
            title: str = "",
            # Thinking depth for this session, when the caller needs a fixed one (e.g. a
            # deep-reasoning thread). Empty = inherit whatever the session was created with.
            effort: str = "",
            # Per-turn safety; the loop owns the overall task budget.
            turn_timeout: float = DEFAULT_TURN_TIMEOUT,
            logger: logging.Logger | None = None,
    ) -> None:
        """
        :param connection: the connection that emanation live on
        :param info: the identity of the emanation session
        :param instruction: the instruction from the ghost
        :param workspace: the readable workspace path
        :param writable: the writable path of the emanation session, /tmp is already included.
        :param main_channel: the emanation's own organs, mounted into its body; None means a
            bare shell with only the ``__main__`` primitives.
        """
        self._connection = connection
        self._info = info
        self._base_instruction = instruction
        self._workspace = Path(workspace)
        self._writable = Path(writable) if writable is not None else None
        self._anchor = anchor
        self._title = title
        self._effort = effort
        self._turn_timeout = turn_timeout
        self._logger = logger or logging.getLogger(__name__)
        self._stack = contextlib.AsyncExitStack()
        self._body: _Body = _Body(
            self._info.unique_name,
            main_channel=main_channel,
            logger=self._logger,
        )
        self._session: DshSession | None = None
        self._session_id: str | None = None
        self._token: str | None = None
        self._pump: _ToolPump | None = None
        self._disposers: list[Callable[[], None]] = []
        self._last_turn = 0
        self._last_final_answer = ""
        self._inject_index = 0
        self._running = False

    # ── read surface ──────────────────────────────────────────────────

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def body(self) -> _Body | None:
        return self._body

    @property
    def shell(self) -> Any:
        return self._body.shell

    @property
    def main_channel(self) -> PrimeChannel:
        """build sub channels before running"""
        return self.shell.main_channel

    @property
    def observer(self) -> Observer:
        return self._body.observer

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def last_turn(self) -> int:
        return self._last_turn

    @property
    def last_final_answer(self) -> str:
        return self._last_final_answer

    def epoch_payload(self) -> tuple[int, list[dict[str, Any]]]:
        return self._body.epoch_payload()

    def with_epoch_context(
            self, key: str, provider: Callable[[], list[Message]]
    ) -> Callable[[], None]:
        return self._body.observer.with_epoch_context(key, provider)

    # ── lifecycle ─────────────────────────────────────────────────────

    async def __aenter__(self) -> EmanationSession:
        if self._running:
            return self
        self._running = True
        await self._stack.__aenter__()
        try:
            await self._stack.enter_async_context(self._body)
            result = await self._connection.call(
                _CREATE_ROUTE, self._create_payload(self._instruction())
            )
            self._session_id = str(result["sessionId"])
            self._token = result.get("thinkingToken")
            self._session = self._connection.attach_session(self._session_id, self._logger)
            await self._stack.enter_async_context(self._session)
            self._disposers.append(self._session.on_session_event("turn/start", self._on_turn_start))
            self._disposers.append(self._session.on_session_event("turn/end", self._on_turn_end))
            self._disposers.append(
                self._session.on_session_event("assistant/message", self._on_assistant_message)
            )
            self._pump = _ToolPump(
                connection=self._connection,
                session=self._session,
                session_id=self._session_id,
                body=self._body,
                emanation=self,
                logger=self._logger,
            )
            self._pump.start()
            if self._effort:
                await self._apply_effort()
        except BaseException:
            self._running = False
            if self._session_id is not None:
                with contextlib.suppress(Exception):
                    await self._connection.call(
                        _CLOSE_ROUTE,
                        {"sessionId": self._session_id, "thinkingToken": self._token},
                    )
            with contextlib.suppress(Exception):
                await self._stack.__aexit__(None, None, None)
            self._body = None
            self._session = None
            self._session_id = None
            self._token = None
            raise
        self._logger.info(
            "emanation session %s opened (dsh session %s)", self._info.unique_name, self._session_id
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._pump is not None:
            with contextlib.suppress(Exception):
                await self._pump.stop()
            self._pump = None
        for dispose in self._disposers:
            with contextlib.suppress(Exception):
                dispose()
        self._disposers.clear()
        if self._session_id is not None:
            with contextlib.suppress(Exception):
                await self._connection.call(
                    _CLOSE_ROUTE,
                    {"sessionId": self._session_id, "thinkingToken": self._token},
                )
            self._logger.info("emanation session %s closed", self._info.unique_name)
        self._session_id = None
        self._session = None
        self._token = None
        self._running = False
        with contextlib.suppress(Exception):
            await self._stack.__aexit__(exc_type, exc_val, exc_tb)
        self._body = None

    # ── verbs ─────────────────────────────────────────────────────────

    async def inject(self, messages: list[Message], *, description: str = "") -> None:
        """Queue messages at the session's pre-step — the public input surface.

        No moment protocol leaks here: the session builds the frame from the messages.
        The loop uses this for inputs; ``inject_epoch`` carries the session-level frame.
        """
        self._require_session()
        self._inject_index += 1
        moment_id = f"{self._body.observer.epoch.index}-{self._inject_index}"
        moment = Moment(id=moment_id, index=self._inject_index)
        moment.with_inputs("inputs", list(messages))
        if description:
            moment.hint = description
        await self._inject_frame(moment=moment, moment_id=moment_id)

    async def inject_epoch(
            self,
            *,
            memory: list[Message] | None = None,
            epoch: list[dict[str, Any]] | None = None,
            epoch_index: int | None = None,
            notices: list[str] | None = None,
    ) -> None:
        """Queue the session-level frame (memory + ``<cognition_epoch>``) at the pre-step."""
        await self._inject_frame(
            memory=memory,
            epoch=epoch,
            epoch_index=epoch_index,
            notices=notices,
        )

    async def compact(self, *, cut_turn: int, notice: str) -> dict[str, Any]:
        """Replace the session surface up to ``cut_turn`` with ``notice`` — the compact RPC.

        The loop decides the cut and refreshes the shared memory before calling this; the
        session only performs the surface replacement.
        """
        self._require_session()
        return await self._connection.call(_COMPACT_ROUTE, {
            "sessionId": self._session_id,
            "thinkingToken": self._token,
            "cut_turn": cut_turn,
            "notice": notice,
        })

    async def cancel(self) -> None:
        """Cancel the current dsh turn, keep the session alive."""
        await self._require_session().cancel()

    async def _inject_frame(
            self,
            moment: Moment | None = None,
            *,
            moment_id: str = "",
            memory: list[Message] | None = None,
            epoch: list[dict[str, Any]] | None = None,
            epoch_index: int | None = None,
            notices: list[str] | None = None,
    ) -> None:
        """Internal transport: queue one frame at the session's pre-step."""
        self._require_session()
        if moment is not None and not moment_id:
            moment_id = f"{self._body.observer.epoch.index}-{moment.index}"
        payload: dict[str, Any] = {
            "sessionId": self._session_id,
            "thinkingToken": self._token,
            "moment": _moment_payload(moment, moment_id) if moment is not None else None,
            "memory": _flatten(memory),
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
    ) -> EmanationRun:
        """Drive exactly one dsh turn and return what it produced.

        The caller injects the frame first; this only sends the input that opens the turn.
        """
        session = self._require_session()
        text = "\n".join(
            msg.to_content_string() for msg in messages if not msg.is_empty()
        ).strip()
        if not text:
            raise ValueError("steer needs at least one non-empty message")
        # A session already mid-turn would swallow this prompt into the *next* turn, and run()
        # would settle on the unfinished turn it saw first — the caller would commit an answer
        # it never asked for. Start from idle and verify the turn afterwards (D26 live run:
        # the whole step log was shifted by one for exactly this reason).
        await session.when_idle()
        result = await session.run(text, mode="queue", timeout=timeout or self._turn_timeout)
        if not _run_opened_by(result.events, text):
            raise EmanationForeignTurnError(
                f"emanation session {self._info.unique_name}: turn {result.turn} was not opened "
                f"by this prompt — another writer spoke into the session"
            )
        session_id = self._session_id or ""
        return EmanationRun(
            session_id=session_id,
            turn=result.turn,
            final_response=result.final_response,
            stop_reason=result.finish_reason,
            usage=self._usage(),
            events=result.events,
        )

    async def _apply_effort(self) -> None:
        """Pin the session's thinking depth. A failure is logged, never fatal: the thread can
        still think at the inherited depth, and the caller sees the session come up."""
        session = self._require_session()
        try:
            selection = await session.model_selection()
            await session.select_model(
                provider=selection.provider,
                model=selection.model,
                reasoning_effort=self._effort,
            )
        except Exception:
            self._logger.warning(
                "emanation session %s could not set effort %r",
                self._info.unique_name, self._effort, exc_info=True,
            )

    async def archive(self) -> None:
        """Archive the dsh session — an explicit act by the ego, never part of ordinary close."""
        session = self._require_session()
        await session.archive_session(stop=True)

    # ── payloads ──────────────────────────────────────────────────────

    def _instruction(self) -> str:
        base = self._base_instruction.strip()
        parts = [base] if base else []
        meta = self._body.ctml_meta()
        if meta:
            parts.append(meta)
        return "\n\n".join(parts)

    def _create_payload(self, instruction: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "project_home": str(self._workspace),
            "project_name": f"emanation:{self._info.unique_name}",
            "title": self._title or self._info.unique_name,
            "instruction": instruction,
            # Approvals never: an emanation runs without a human at the turn boundary. The
            # permission mode still bounds what its tools may write.
            "permission": "workspace-write" if self._writable is not None else "read-only",
        }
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

    def _require_session(self) -> DshSession:
        if self._session is None:
            raise RuntimeError("emanation session is not started — use it as an async context")
        return self._session

    async def _on_turn_start(self, event: SessionEvent) -> None:
        # A turn's final answer is only this turn's: a tool-only turn must not leave the previous
        # turn's text looking like its own (the commit policy above reads this).
        if model_from_event(TurnStart, event) is not None:
            self._last_final_answer = ""

    async def _on_turn_end(self, event: SessionEvent) -> None:
        end = model_from_event(TurnEnd, event)
        if end is not None:
            self._last_turn = max(self._last_turn, end.turn)

    async def _on_assistant_message(self, event: SessionEvent) -> None:
        message = model_from_event(AssistantMessageEvent, event)
        if message is None:
            return
        text = "".join(
            block.text or "" for block in message.message.content if block.type == "text"
        )
        if text.strip():
            self._last_final_answer = text

    def _usage(self) -> TokenUsage:
        if self._session is None:
            return TokenUsage()
        return self._session.token_usage


def _flatten(messages: list[Message] | None) -> list[dict[str, Any]] | None:
    """A list of messages → one flat block list (containers keep their own tags)."""
    if not messages:
        return None
    blocks: list[dict[str, Any]] = []
    for message in messages:
        blocks.extend(_message_blocks(message))
    return blocks or None
