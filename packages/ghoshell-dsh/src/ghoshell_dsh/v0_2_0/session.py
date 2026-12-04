"""
DshSession — the session-level facade that holds one dsh session handle.

How it divides work with DshClient (the global management face): DshClient answers "what does
dsh hold globally", DshSession answers "what can this one session do". Both travel the apiproxy
http surface, but DshSession is bound to a single sessionId and hides that identity along with
the raw rpc parameter objects.

The shielding contract (what makes a facade a facade):
- Parameters are shielded: methods take plain arguments, never Session*Params, and sessionId is
  filled in by the facade — a caller never passes it.
- Return values are not shielded: a verb method returns the pydantic value model already defined
  under types/ (SessionPromptValue and friends), with no second wrapper. The one exception is
  run(), which composes several frames into a DshRunResult (matching the official SDK's
  RunResult).

Two driving levels (matching the official dsh SDK's client.session_prompt / Session.run split):
- Native verbs: prompt() / cancel() are thin pass-throughs to dsh's own verbs (fire-and-return,
  yielding accepted) that do not block on the turn. Right for "fire it and forget it" driving.
- One-turn dialogue: run() is a composed blocking turn (the official SDK's Session.run
  semantics) — send a prompt, wait for this turn's turn/end, and return final_response +
  finish_reason + events. That is what makes a session loopable. cancel() is its symmetric,
  standard interruption: interrupt the running turn so a pending run() settles on turn/end.

Dependency direction (no mutual binding, so governance cannot cycle):
- DshSession holds only DshClient (a leaf) and a sessionId, never a launcher.
- The frame-stream dependency is inverted: the session exposes two entry points,
  accept_host_event (the $events running state) and accept_session_event (session events), and
  an owner registers to feed them one way — the $events stream carries the running state, the
  session/follow stream carries session events.
- Unbinding on exit: closing a session fires its on_exit callbacks, and the owner uses them to
  unbind the feeding entry points, which breaks the reference chain.

Lifecycle:
- async with: __aenter__ starts the consumer task, __aexit__ tears it down; close() may be
  called earlier and is idempotent.
- is_running() -> bool: this object's own activation state (_started and not _closed). It gates
  consumption; it is not dsh's running state.
- close() is idempotent: stop the consumer task → fire the on_exit callbacks (exceptions
  isolated).

State:
- Consumption is gated on is_running() — nothing is listened to before start, so the queue
  cannot explode.
- dsh's running state (from session-status{running}) is consumed by the session, read through
  the running property, and waited on by when_running/when_idle (a status mirror event, not a
  lifecycle state).

Event consumption:
- Linear consumption: accept_host_event / accept_session_event only enqueue (no backpressure —
  append plus Event.set), and the consumer task processes frames one at a time.
- session/event frames are dispatched by event name to the dispatchers on_session_event* has
  registered (blocking consumption, awaiting each handler in turn).
- This module registers token bookkeeping through on_session_event_model (assistant/message
  usage); instruction and surface are pulled through plugin routes (see instruction() /
  surface_messages()).
- close() clears the dispatcher sets and drops the callback references (a consumer that calls
  close() from its own aexit helps the collection along).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, TypeVar

from ghoshell_dsh.blueprint.agent import ChatReply, ForkResult, InjectResult
from ghoshell_dsh.blueprint.anchor import DshSessionAnchor
from ghoshell_dsh.blueprint.models.llm import LlmConfigPatch
from ghoshell_dsh.blueprint.models.session_events import ContentBlock
from ghoshell_dsh.blueprint.models.session_state import SessionPolicy
from ghoshell_dsh.v0_2_0 import wire
from ghoshell_dsh.v0_2_0.client import DshClient
from ghoshell_dsh.v0_2_0.types import sessions
from ghoshell_dsh.v0_2_0.types.session_events import (
    AssistantMessageEvent,
    Message,
    SessionEvent,
    SessionEventModel,
    TokenUsage,
    TurnEnd,
    TurnStart,
)
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

__all__ = ["DshRunResult", "DshSession"]

# After _YIELD_EVERY frames in a row the consumer task sleeps(0.0) on purpose, yielding the
# loop so a long queue cannot starve other tasks.
_YIELD_EVERY = 64

# The plugin's observation routes (aligned with the DOLORES_SESSION_* constants in
# moss-dolores-ghost-plugin.ts — a cross-language contract).
_DOLORES_SESSION_INSTRUCTION = "/moss-api/ghost/dolores/session/instruction"
_DOLORES_SESSION_SURFACE = "/moss-api/ghost/dolores/session/surface"

# Plugin verbs of this package's own: ``ghoshell/anchor`` writes down a coordinate (a pure
# read); ``ghoshell/chatOffRecord`` asks one question on this session's context and writes
# nothing back — neither leaves anything behind inside dsh.
_GHOSHELL_ANCHOR = "ghoshell/anchor"
_GHOSHELL_CHAT_OFF_RECORD = "ghoshell/chatOffRecord"
_GHOSHELL_ARCHIVE_SESSION = "ghoshell/archiveSession"
_GHOSHELL_SESSION_STATE = "ghoshell/sessionState"
_GHOSHELL_WAIT_STATE = "ghoshell/waitState"
_GHOSHELL_INJECT = "ghoshell/inject"
_GHOSHELL_SESSION_POLICY = "ghoshell/sessionPolicy"
_GHOSHELL_SET_SESSION_POLICY = "ghoshell/setSessionPolicy"
_GHOSHELL_FORK_SESSION = "ghoshell/forkSession"
_GHOSHELL_ATTACH_WORKSPACE = "ghoshell/attachWorkspace"

# The on_session_event generic: E binds a concrete model class, so the callback receives a
# strongly typed instance of it.
E = TypeVar("E", bound=SessionEventModel)

# A session's close callback: the owner uses it to unbind the feeding entry points and drop
# references. Synchronous, no arguments.
ExitCallback = Callable[[], None]

# A dispatcher: produced by on_session_event* at registration, it takes the raw SessionEvent
# envelope and either rebuilds it strongly typed or passes it through, and lands in the set
# grouped by event name. What the consumer receives is decided by the registering method (raw
# envelope or typed model).
EventDispatcher = Callable[[SessionEvent], Awaitable[None]]

# The wildcard event name: on_session_event(WILDCARD_EVENT, cb) registers a catch-all — every
# session/event frame is dispatched regardless of name (a whole-stream observation surface, such
# as DoloresRun's _events accumulation and _last_seq advance). Only raw registration is
# meaningful here; on_session_event_model binds a concrete model_cls.event_type() and never sees
# the wildcard.
WILDCARD_EVENT = "*"


class DshRunResult(BaseModel):
    """One run()'s result — matching the official SDK's RunResult (a single turn: prompt → turn
    ends).

    The fields mirror the official dsh Python SDK's ``RunResult`` (see dsh's
    python/sdk/.../api.py), dropping the transport-specific ``notifications`` / ``session_root``
    and keeping the four pieces a loop needs.
    """

    model_config = ConfigDict(extra="allow")

    session_id: str = Field(default="")
    turn: int = Field(
        default=0,
        description="this turn's number — anchored by the turn's first turn/start; 0 = none seen.",
    )
    final_response: str = Field(
        default="", description="the concatenated text blocks of this turn's last assistant/message."
    )
    finish_reason: str = Field(
        default="",
        description="this turn/end's data.reason.kind; an empty string when there was no turn/end.",
    )
    events: list[SessionEvent] = Field(
        default_factory=list, description="the raw events collected inside this turn's span."
    )


def _normalize_content(content: list[sessions.PromptContentPart] | str) -> list[sessions.PromptContentPart]:
    """str → ``[{type:text, text}]``, the same shape as the official SDK's normalize_input; a list
    passes through untouched."""
    if isinstance(content, str):
        return [sessions.PromptContentPart(type="text", text=content)]
    return list(content)


def _final_response(events: list[SessionEvent]) -> str:
    """Concatenate the text blocks of the span's last assistant/message (mirroring the official
    SDK's final_response)."""
    for event in reversed(events):
        message = wire.model_from_event(AssistantMessageEvent, event)
        if message is None:
            continue
        return "".join(block.text or "" for block in message.message.content if block.type == "text")
    return ""


class DshSession:
    """The session-level facade: bound to one sessionId, shielding the rpc parameter objects and
    wrapping the driving verbs."""

    def __init__(
        self,
        *,
        session_id: str,
        client: DshClient,
        logger: logging.Logger | None = None,
    ) -> None:
        self._session_id = session_id
        self._client = client
        self._logger = logger or logging.getLogger(__name__)
        # dsh's running state (host/session-status{running}, consumed and held by the session
        # itself).
        self._dsh_running = False
        # Status mirror events: set/cleared in step with the running ⇄ idle flip, and waited on
        # through when_running/when_idle. A newly created session's agent is assumed idle (no
        # baseline is pulled before the first session-status frame arrives).
        self._running_event = asyncio.Event()
        self._idle_event = asyncio.Event()
        # The session's cumulative token usage (summed from assistant/message usage; pure
        # bookkeeping — a consumer subscribes through on_session_event*).
        self._token_usage = TokenUsage()
        # Session-level event governance: event name → the set of dispatchers (built from
        # model_cls + callback when on_session_event* registers them).
        self._event_handlers: dict[str, set[EventDispatcher]] = {}
        # The internal governance callback — token bookkeeping uses the same mechanism external
        # consumers use (dogfooding on_session_event_model).
        self.on_session_event_model(AssistantMessageEvent, self._on_assistant_message)
        # Observation mirrors: the model catalog is pulled from session/modelCatalog; cwd and
        # agent_preset are session constants, pulled from the follow snapshot's header or a
        # host/session-added frame. instruction is pulled through a plugin route (see
        # instruction()).
        self._model_catalog: sessions.ModelCatalog | None = None
        self._cwd: str | None = None
        self._agent_preset: str | None = None
        # The follow snapshot's cursor (the source of session/page's throughSeq), fed in by
        # accept_follow_snapshot.
        self._cursor: int | None = None
        # The signal that the snapshot landed: create_session() only wires the stream, and the
        # snapshot is a frame that arrives later — reading session constants waits on it.
        self._snapshot_event = asyncio.Event()
        # Linear consumption: a deque holds frames and an Event wakes the consumer task (it
        # blocks while empty instead of busy-spinning).
        self._queue: deque = deque()
        self._wakeup = asyncio.Event()
        self._consume_task: asyncio.Task | None = None
        self._on_exit_callbacks: list[ExitCallback] = []
        self._started = False
        self._closed = False
        # The one-turn gate: a session allows a single run() in flight (matching ACP's "one
        # in-flight request per session").
        self._run_active = False

    # ---- lifecycle ---- #

    async def __aenter__(self) -> Self:
        if self._started:
            return self
        self._started = True
        self._consume_task = asyncio.create_task(self._consume_loop())
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def close(self) -> None:
        """Close early; idempotent: stop the consumer task → clear the event dispatchers → fire
        the on_exit callbacks.

        Clearing _event_handlers releases the dispatcher closures (a consumer calling close()
        from its own aexit helps the memory along).
        """
        if self._closed:
            return
        self._closed = True
        task = self._consume_task
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            self._consume_task = None
        self._event_handlers.clear()
        for callback in self._on_exit_callbacks:
            try:
                callback()
            except Exception:
                self._logger.exception("dsh session %s on_exit callback failed", self._session_id)

    def on_exit(self, callback: ExitCallback) -> None:
        """Register a callback for when the session closes (the owner uses it to unbind the
        feeding entry points and drop references)."""
        self._on_exit_callbacks.append(callback)

    def is_running(self) -> bool:
        """This object's own activation state (_started and not _closed) — the consumption gate,
        not dsh's running state."""
        return self._started and not self._closed

    @property
    def session_id(self) -> str:
        """The dsh session id this facade is bound to."""
        return self._session_id

    # ---- frame entry points (the owner feeds them; the dependency is inverted) ---- #

    def accept_host_event(self, event: str, args: list[Any]) -> None:
        """The entry point an owner feeds `$events` emits into: nothing is listened to before
        start, frames are routed by sessionId, and they are only enqueued.

        `$events` is the application-level forwarding stream (api-session/status·added·…), whose
        payload is the positional ``args``.
        """
        if not self.is_running():
            return
        if event == "api-session/added":
            summary = args[0] if args else None
            if not isinstance(summary, dict) or summary.get("sessionId") != self._session_id:
                return
        elif not args or args[0] != self._session_id:
            return
        self._queue.append(("host", event, args))
        self._wakeup.set()

    def accept_session_event(self, event: SessionEvent) -> None:
        """The entry point an owner feeds session events into (the session/follow stream): nothing
        is listened to before start, and frames are only enqueued.

        The session event stream is per-session (session/follow), so no filtering by sessionId is
        needed.
        """
        if not self.is_running():
            return
        self._queue.append(("event", event))
        self._wakeup.set()

    def accept_follow_snapshot(self, header: dict | None, cursor: int) -> None:
        """Fed by the owner when the follow snapshot arrives: records the cursor plus the
        session constants in the header (cwd/agentPreset).

        The cursor is the source of session/page's throughSeq; header.cwd/agentPreset are the
        authoritative source for those session constants (in 0.1.5 session/list's SessionSummary
        no longer carries agentPreset).
        """
        self._cursor = cursor
        self._snapshot_event.set()
        if header is None:
            return
        if header.get("cwd") is not None:
            self._cwd = header["cwd"]
        if header.get("agentPreset") is not None:
            self._agent_preset = header["agentPreset"]

    # ---- driving verbs (parameters shielded, return values not) ---- #

    async def prompt(
        self,
        *,
        content: list[sessions.PromptContentPart],
        mode: str | Literal["queue", "steer"] = "queue",
        client_timezone: str | None = None,
    ) -> sessions.SessionPromptValue:
        params = sessions.SessionPromptParams(
            sessionId=self._session_id,
            mode=mode,
            content=content,
            clientTimeZone=client_timezone,
        )
        return await self._client.call("session/prompt", params, sessions.SessionPromptValue)

    async def cancel(self) -> sessions.SessionCancelValue:
        """The standard interruption: stop the active turn and keep the queued work (dsh
        session.cancel, keepInbox).

        It makes a running :meth:`run` settle on this turn's turn/end (the reason lands as
        interrupted/aborted). It is run()'s counterpart — a fire-and-return interruption that
        does not wait for the turn to stop.
        """
        params = sessions.SessionCancelParams(sessionId=self._session_id)
        return await self._client.call("session/cancel", params, sessions.SessionCancelValue)

    async def run(
        self,
        content: list[sessions.PromptContentPart] | str,
        *,
        mode: str | Literal["queue", "steer"] = "queue",
        client_timezone: str | None = None,
        timeout: float | None = None,
    ) -> DshRunResult:
        """One blocking turn — matching the official dsh SDK's ``Session.run``, with the
        transport moved to the web profile.

        Semantics: send a prompt → wait for this turn to end → return the result. This is the
        basic primitive for looping a session:

            for message in messages:
                result = await session.run(message)

        How it divides work with :meth:`prompt`: prompt is the fire-and-return native verb
        (returning accepted); run is the composed blocking turn (returning final_response +
        finish_reason + events).

        The implementation (matching the SDK's visible contract, adapted to the MOSS transport
        in two places):
        - Hang the catch-all collector before sending the prompt, so this turn's ``turn/start``
          is not lost.
        - The SDK gates its start on the ``agent/inbox/spliced`` receipt; Remote
          ``session/prompt`` returns no messageId, so the gate is **this turn's first
          turn/start** instead (stronger: it anchors the turn number directly).
        - The SDK stops at whole-agent idle; this stops at **this turn's turn/end** — the only
          way to guarantee "exactly one turn", without being held up by work queued behind it.
        - ``final_response`` = the text of the span's last assistant/message; ``finish_reason`` =
          that turn/end's reason.kind.

        ``cancel()`` is symmetric: interrupt the running turn, and run settles on turn/end
        straight away (the reason reflects the interruption).

        :param content: the prompt content — a str is wrapped into a single text block; or a
            list of ``PromptContentPart``.
        :param mode: dsh's queue (takes the next turn exclusively) / steer (the next step
            boundary).
        :param timeout: how long to wait for this turn (seconds); None = wait indefinitely. A
            timeout raises ``asyncio.TimeoutError``.
        :raises RuntimeError: another run() is already in flight (one in-flight per session).
        """
        if self._run_active:
            raise RuntimeError(f"dsh session {self._session_id}: run() already in flight")
        self._run_active = True
        # This turn's state: the start (turn number) is set by turn/start and the reason by the
        # matching turn/end. Once done is set no more frames are taken — the consumer loop can
        # run ahead to the next turn queued behind us before this task wakes and unbinds.
        state: dict[str, Any] = {"turn": None, "reason": None, "events": [], "done": False}
        turn_started = asyncio.Event()
        turn_ended = asyncio.Event()

        async def _collect(event: SessionEvent) -> None:
            if state["done"]:
                return
            if state["turn"] is None:
                start = wire.model_from_event(TurnStart, event)
                if start is None:
                    return
                state["turn"] = start.turn
                turn_started.set()
            state["events"].append(event)
            end = wire.model_from_event(TurnEnd, event)
            if end is not None and end.turn == state["turn"]:
                state["reason"] = end.reason
                state["done"] = True
                turn_ended.set()

        remove = self.on_session_event(WILDCARD_EVENT, _collect)
        try:
            await self.prompt(content=_normalize_content(content), mode=mode, client_timezone=client_timezone)
            if timeout is None:
                await turn_started.wait()
                await turn_ended.wait()
            else:
                await asyncio.wait_for(turn_started.wait(), timeout)
                await asyncio.wait_for(turn_ended.wait(), timeout)
        finally:
            remove()
            self._run_active = False
        reason = state["reason"]
        return DshRunResult(
            session_id=self._session_id,
            turn=int(state["turn"] or 0),
            final_response=_final_response(state["events"]),
            finish_reason=reason.kind if reason is not None else "",
            events=state["events"],
        )

    async def update_queue(
        self,
        *,
        item_id: str,
        action: sessions.QueueAction,
    ) -> sessions.SessionUpdateQueueValue:
        params = sessions.SessionUpdateQueueParams(
            sessionId=self._session_id,
            itemId=item_id,
            action=action,
        )
        return await self._client.call("session/updateQueue", params, sessions.SessionUpdateQueueValue)

    async def select_model(
        self,
        *,
        provider: str,
        model: str,
        reasoning_effort: str | None = None,
    ) -> sessions.SessionSelectModelValue:
        params = sessions.SessionSelectModelParams(
            sessionId=self._session_id,
            provider=provider,
            model=model,
            reasoningEffort=reasoning_effort,
        )
        return await self._client.call("session/selectModel", params, sessions.SessionSelectModelValue)

    async def models(self) -> sessions.ModelCatalog:
        return await self._client.call("session/modelCatalog", None, sessions.ModelCatalog, args_key=None)

    async def history(
        self,
        *,
        before_seq: int | None = None,
        max_messages: int | None = None,
    ) -> list[SessionEvent]:
        """Read one page of session events backwards (session/page), returning SessionEvents
        ordered by ascending seq.

        throughSeq comes from the follow snapshot's cursor (the last committed seq of the
        session); before the snapshot arrives this raises — wait for the follow stream
        (accept_follow_snapshot) before reading history.
        """
        if self._cursor is None:
            raise RuntimeError(
                f"dsh session {self._session_id}: follow cursor not known yet (no snapshot)"
            )
        params = sessions.SessionPageParams(
            address=sessions.SessionAddress(sessionId=self._session_id),
            throughSeq=self._cursor,
            beforeSeq=before_seq,
            maxMessages=max_messages,
        )
        value = await self._client.call("session/page", params, sessions.SessionPageValue)
        return [wire.event_from_dict(record.event) for record in value.records]

    async def anchor(self, *, seq: int | None = None, note: str | None = None) -> DshSessionAnchor:
        """Write down a coordinate: where this session is now — or where it once was.

        ``seq=None`` means "now"; a given seq means that position, and an out-of-range one is
        reported explicitly by the plugin rather than quietly clamped. ``note`` is the anchor's
        own memory — what was decided here, why this point was kept; without it an anchor only
        locates and says nothing.

        How it divides work with ``fork()``: fork asks dsh for a new session (a side effect),
        while anchor just copies a fact that already holds (a pure read). So it can be called
        freely, and it can outlive the process (``DshSessionAnchor.dump``).
        """
        value = await self._client.remote(
            _GHOSHELL_ANCHOR,
            {"sessionId": self._session_id, "seq": seq, "note": note},
        )
        return DshSessionAnchor.model_validate(value)

    async def inject(
        self,
        message: str,
        *,
        wait: str = "claimed",
        timeout: float = 30.0,
    ) -> InjectResult:
        """Put a message into the conversation **without waking it** — the official
        `agent.inject`.

        Three facts to keep:

        - It lands in the inbox's next-step slot and is taken at the **next step boundary**
          (that is, on the next model call); it never takes effect immediately.
        - It does not wake the driver: while the session is idle it simply waits until something
          else opens a turn. `steer` lands in the same slot but does wake it — that one sentence
          is the whole difference between the two verbs.
        - When taken it enters the log as a `user/message` event with the same id. That is what
          ``wait="claimed"`` waits for; a message that left the inbox without entering the log
          was cancelled, and this reports an error rather than a success.
        """
        value = await self._client.remote(
            _GHOSHELL_INJECT,
            {
                "sessionId": self._session_id,
                "text": message,
                "wait": wait,
                "timeoutMs": int(timeout * 1000),
            },
            timeout=timeout + 10.0,
        )
        return InjectResult.model_validate(value)

    async def attach_workspace(self, path: str | None = None) -> str:
        """Register this session into the workspace its directory belongs to (or the given
        ``path``) and return the workspace id.

        A workspace is a roster that groups sessions by directory, not a permission boundary —
        the writable root is the session's own cwd.
        """
        payload: dict[str, Any] = {"sessionId": self._session_id}
        if path is not None:
            payload["path"] = path
        value = await self._client.remote(_GHOSHELL_ATTACH_WORKSPACE, payload, timeout=30.0)
        return str(value.get("workspaceId") or "")

    async def fork_into(
        self,
        cwd: str,
        *,
        at_seq: int | None = None,
        agent_preset: str | None = None,
        inherit_policy: bool = True,
    ) -> ForkResult:
        """Fork this session into **another working directory** — the step dsh's own fork refuses
        to take.

        ``session/fork`` assembles the seed perfectly and then hard-writes the child session's
        cwd as the source's cwd; and the sandbox's writable root **is** the session cwd. So that
        one field is the entire answer to "where the copy may act". This uses the same public
        parts, except that this field is chosen rather than copied.

        ``at_seq`` picks the cut point; without it the cut lands at the last complete turn (the
        same rule dsh follows). ``inherit_policy`` seeds the parent's permissions into the child
        with ``source: 'delegation'`` — only overrides are copied, so a parent that never
        overrode anything has nothing to say.
        """
        payload: dict[str, Any] = {"sessionId": self._session_id, "cwd": cwd}
        if at_seq is not None:
            payload["atSeq"] = at_seq
        if agent_preset is not None:
            payload["agentPreset"] = agent_preset
        payload["inheritPolicy"] = inherit_policy
        value = await self._client.remote(_GHOSHELL_FORK_SESSION, payload, timeout=60.0)
        return ForkResult.model_validate(value)

    async def chat_off_record(
        self,
        messages: str | Sequence[list[ContentBlock]],
        *,
        anchor: DshSessionAnchor | None = None,
        llm: LlmConfigPatch | None = None,
        tools: list[dict[str, Any]] | None = None,
        readonly: bool | None = None,
        max_tokens: int | None = None,
        timeout: float = 120.0,
    ) -> ChatReply:
        """Ask one question on this session's context without leaving a trace.

        The prefix is ``deriveMessages()`` — the same code the main path uses to assemble every
        request — so what it inherits is what this session really sees (the system prompt is a
        ``system/message`` in the history, and it is in there too). So do **not** pass a system
        prompt: a second one would be stitched in front of the history by the adapter and the
        prefix cache would be wiped out.

        How it divides work with ``run()``: run makes the message part of the conversation (it
        enters the log and advances seq); this one says "it never happened" (no append, no new
        session, nothing on disk). The cost still happens — so ``usage`` is handed back to the
        caller as-is, because there is only one ledger (the log) and this call appears in none
        of it.

        ``messages`` are appended in order after the session's history, each message being a
        group of content blocks; a bare ``str`` is sugar for a one-block plain-text message. The
        situation, the question, and their order are all assembled by the caller on the Python
        side — this verb does not know what a "reminder" is, it only says the messages it is
        given, in the order it is given them.

        ``anchor`` locates the position by ``seq`` or ``turn``; seq is exact and wins, and with
        only a turn the slice lands on that turn's ``turn/end``. The plugin slices from the log
        and builds an **unpublished** session from a fork seed, which is why a historical
        position still answers; a session that is not in the live table replays from the stored
        log the same way. A position out of range is reported explicitly — it never answers
        silently from the wrong place.
        """
        # ``max_tokens`` is the one-field shorthand; anything else about the model goes in the
        # patch, which merges over the session's own header instead of restating it.
        # A dict is accepted as well as the model: a patch is a small thing to type inline, and
        # making the caller import a class to say "less thinking, please" buys nothing.
        patch = LlmConfigPatch.model_validate(llm) if isinstance(llm, dict) else (
            llm.model_copy() if llm is not None else LlmConfigPatch()
        )
        if max_tokens is not None:
            patch.maxTokens = max_tokens
        bodies = (
            [messages]
            if isinstance(messages, str)
            else [[block.model_dump(exclude_none=True) for block in body] for body in messages]
        )
        payload: dict[str, Any] = {"sessionId": self._session_id, "messages": bodies}
        if anchor is not None:
            coordinate: dict[str, int] = {}
            if anchor.seq is not None:
                coordinate["seq"] = anchor.seq
            if anchor.turn is not None:
                coordinate["turn"] = anchor.turn
            payload["anchor"] = coordinate
        if patch.model_dump(exclude_none=True):
            payload["llm"] = patch.model_dump(exclude_none=True)
        if tools:
            payload["tools"] = tools
        if readonly is not None:
            payload["readonly"] = readonly
        # A model call is not an ordinary RPC: the client's default read timeout is ten seconds,
        # which a slow answer turns into a timeout with nothing to show for it.
        value = await self._client.remote(_GHOSHELL_CHAT_OFF_RECORD, payload, timeout=timeout)
        return ChatReply.model_validate(value)

    async def archive_session(self, *, stop: bool = False) -> None:
        """Take this session out of the workspace's active set; the log stays and remains
        readable by id.

        ``stop`` has the composed provider stop whatever is still running — the archive is
        written first, so a provider failure does not undo it.
        It is the reclamation a case performs when it ends: without archiving, a workspace's
        sessionIds only ever grow.
        """
        await self._client.remote(
            _GHOSHELL_ARCHIVE_SESSION, {"sessionId": self._session_id, "stop": stop}
        )

    async def fork(self, *, at_seq: int | None = None) -> sessions.SessionForkValue:
        params = sessions.SessionForkParams(sessionId=self._session_id, atSeq=at_seq)
        return await self._client.call("session/fork", params, sessions.SessionForkValue)

    async def rename(self, *, title: str) -> sessions.SessionRenameValue:
        params = sessions.SessionRenameParams(sessionId=self._session_id, title=title)
        return await self._client.call("session/rename", params, sessions.SessionRenameValue)

    async def attachment(self, *, attachment_id: str) -> sessions.SessionAttachmentValue:
        params = sessions.SessionAttachmentParams(sessionId=self._session_id, attachmentId=attachment_id)
        return await self._client.call("session/attachment", params, sessions.SessionAttachmentValue)

    # ---- consumption ---- #

    async def _consume_loop(self) -> None:
        """The linear consume queue: one frame at a time, blocking on the Event while empty, and
        after _YIELD_EVERY frames in a row it sleeps(0.0) to yield."""
        n = 0
        while not self._closed:
            if not self._queue:
                self._wakeup.clear()
                if not self._queue:
                    await self._wakeup.wait()
                continue
            item = self._queue.popleft()
            try:
                if item[0] == "host":
                    await self._handle_host_event(item[1], item[2])
                else:  # "event"
                    await self._dispatch_session_event(item[1])
            except Exception:
                self._logger.exception("dsh session %s frame handling failed", self._session_id)
            n += 1
            if n % _YIELD_EVERY == 0:
                await asyncio.sleep(0.0)

    async def _handle_host_event(self, event: str, args: list[Any]) -> None:
        """Dispatch host-level running state by `$events` emit name. Session events
        (session/follow) arrive separately, as an increment of their own."""
        if event == "api-session/status":
            # args = [sessionId, running]
            if len(args) >= 2:
                self._set_running(bool(args[1]))
        elif event == "api-session/added":
            summary = args[0] if args else None
            if isinstance(summary, dict):
                if summary.get("cwd") is not None:
                    self._cwd = summary.get("cwd")
                if summary.get("agentPreset") is not None:
                    self._agent_preset = summary.get("agentPreset")

    async def _dispatch_session_event(self, event: SessionEvent) -> None:
        """Dispatch by event name to the dispatchers on_session_event* registered (blocking
        consumption, awaiting each handler).

        A dispatcher already holds its model_cls + callback and either rebuilds the typed event
        or passes it through. A handler's exception is isolated and logged; it affects neither
        the later handlers nor the consume loop.
        An exact-name handler is dispatched first, then WILDCARD_EVENT ("*")'s catch-all — a
        whole-stream observer and a targeted consumer coexist without disturbing each other.
        """
        for name in (event.meta.type, WILDCARD_EVENT):
            handlers = self._event_handlers.get(name)
            if not handlers:
                continue
            for handler in list(handlers):
                try:
                    await handler(event)
                except Exception:
                    self._logger.exception(
                        "dsh session %s %s event handler failed", self._session_id, event.meta.type
                    )

    def _set_running(self, running: bool) -> None:
        """Flip the status mirror events: running ⇄ idle set/clear each other exclusively."""
        self._dsh_running = running
        if running:
            self._running_event.set()
            self._idle_event.clear()
        else:
            self._idle_event.set()
            self._running_event.clear()

    async def _on_assistant_message(self, event: AssistantMessageEvent) -> None:
        """The internal governance callback (registered through on_session_event_model):
        accumulates assistant/message usage into the running total."""
        if event.usage is not None:
            await self._accumulate_usage(event.usage)

    async def _accumulate_usage(self, usage: TokenUsage) -> None:
        """Add one step's usage to the session total (pure bookkeeping; consumers subscribe
        through on_session_event*)."""
        total = self._token_usage
        total.inputTokens += usage.inputTokens or 0
        total.outputTokens += usage.outputTokens or 0
        if usage.cacheReadTokens is not None:
            total.cacheReadTokens = (total.cacheReadTokens or 0) + usage.cacheReadTokens
        if usage.cacheWriteTokens is not None:
            total.cacheWriteTokens = (total.cacheWriteTokens or 0) + usage.cacheWriteTokens
        if usage.reasoningTokens is not None:
            total.reasoningTokens = (total.reasoningTokens or 0) + usage.reasoningTokens

    # ---- the outward state face (consumed by the ego) ---- #

    @property
    def running(self) -> bool:
        """The dsh agent's current running state — updated live by session-status frames, not
        this object's lifecycle state."""
        return self._dsh_running

    @property
    def token_usage(self) -> TokenUsage:
        """The session's cumulative token usage — summed from assistant/message usage (pure
        bookkeeping, readable at any time)."""
        return self._token_usage

    async def instruction(self) -> str | None:
        """The current full instruction — assembled on the spot by the plugin route (the same
        source as request/header.system).

        The plugin side runs ctx.systemPrompt.assemble + renderPrompt, producing the exact system
        prompt the model actually sees. A real read interface: as long as the session is alive it
        can be read at any moment, without depending on mux frames or a cold history anchor.
        """
        result = await self._client.plugin_call(
            _DOLORES_SESSION_INSTRUCTION, {"sessionId": self._session_id}
        )
        instruction = result.get("instruction")
        return instruction if isinstance(instruction, str) else None

    async def surface_messages(self) -> list[Message]:
        """The full surface message list — the model-visible projection (user/assistant/
        tool-result, honouring compact replace).

        Unlike history()'s full log of events: the surface projects only the three
        surface-eligible kinds, in the order the model sees them, and an assistant/message with
        empty content is dropped. Read from the plugin route (deriveMessages).
        """
        result = await self._client.plugin_call(
            _DOLORES_SESSION_SURFACE, {"sessionId": self._session_id}
        )
        raw = result.get("messages") or []
        return [Message.model_validate(m) for m in raw]

    async def model_selection(self, *, force: bool = False) -> sessions.ModelSelection:
        """The currently selected model (provider/model/reasoningEffort) —
        session/modelCatalog.default."""
        catalog = await self._catalog(force=force)
        return catalog.default

    async def routable(self, *, force: bool = False) -> bool:
        """Whether the default provider is routable — catalog.default.provider ∈
        catalog.routableProviders.

        The old session.models ``routable`` boolean meant "the current route can serve it"; since
        modelCatalog only gives a list of provider ids, that meaning is restored by checking
        whether the default provider is in it.
        """
        catalog = await self._catalog(force=force)
        return catalog.default.provider in catalog.routableProviders

    async def _catalog(self, *, force: bool = False) -> sessions.ModelCatalog:
        if not force and self._model_catalog is not None:
            return self._model_catalog
        self._model_catalog = await self.models()
        return self._model_catalog

    async def wait_follow_snapshot(self, timeout: float = 5.0) -> bool:
        """Wait for the follow snapshot to land — the other half of the session constants.

        ``create_session()`` only wires the stream; the cursor / cwd / agentPreset are a snapshot
        frame that arrives later. Reading those constants means waiting for it, or else reading
        either "not yet" or spending a redundant ``session/list`` round trip.
        """
        if self._snapshot_event.is_set():
            return True
        try:
            await asyncio.wait_for(self._snapshot_event.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return True

    async def cwd(self, *, force: bool = False) -> str | None:
        """The session's working directory — from the follow snapshot's header.cwd or
        host/session-added (fixed once created)."""
        if not force and self._cwd is not None:
            return self._cwd
        await self._session_summary()
        return self._cwd

    async def agent_preset(self, *, force: bool = False) -> str | None:
        """The session's agentPreset (its running mode) — the follow snapshot's
        header.agentPreset, fixed at creation."""
        if not force and self._agent_preset is not None:
            return self._agent_preset
        await self._session_summary()
        return self._agent_preset

    async def _session_summary(self) -> None:
        """Pull session/list to find this session and fill in cwd (agentPreset is no longer a
        top-level SessionSummary field)."""
        value = await self._client.call(
            "session/list", sessions.SessionListParams(), sessions.SessionListValue,
            args_key="_request",
        )
        for item in value.items:
            if item.sessionId == self._session_id:
                self._cwd = item.cwd
                return

    async def policy(self) -> SessionPolicy:
        """Read this session's permissions: where it may act (sandbox), and whether a human must
        approve (approval).

        Both knobs are dsh primitives stored in the session log (durable — a restart replays
        them), and neither is a **surface** event — so changing permissions does not enter the
        transcript and does not touch the model prefix. That is exactly the opposite of changing
        tools.
        """
        value = await self._client.remote(_GHOSHELL_SESSION_POLICY, {"sessionId": self._session_id})
        return SessionPolicy.model_validate(value)

    async def set_policy(
        self,
        *,
        sandbox: str | None = None,
        approval: str | None = None,
    ) -> SessionPolicy:
        """Switch this session's permissions — only within what a ghost may switch for itself.

        ``sandbox`` accepts ``read-only`` / ``workspace-write`` only. ``danger-full-access`` is
        refused, and that is **a boundary, not a defect**: full access is something a human
        grants a ghost, not something a ghost grants itself, its copies, or the agents it spawns.
        The refusal says so plainly, so the next person reading this code does not have to guess.

        Returns the state as re-read **after** the switch — like ``waitState``, the receipt is
        the evidence.
        """
        payload: dict[str, Any] = {"sessionId": self._session_id}
        if sandbox is not None:
            payload["sandbox"] = sandbox
        if approval is not None:
            payload["approval"] = approval
        value = await self._client.remote(_GHOSHELL_SET_SESSION_POLICY, payload)
        return SessionPolicy.model_validate(value)

    async def session_state(self) -> sessions.SessionState:
        """Read the kernel's authoritative state once: is it running, is anything still queued.

        How it divides work with the ``running`` property: that one is the "last thing heard",
        cached from the event stream, and it may never have heard anything at all. This one asks
        the plugin every time, and the plugin reads ``agent.status`` /
        ``agent.inbox.hasPending`` directly — same machine, same clock, no transport — so it
        answers "now", not "what I last received".
        """
        value = await self._client.remote(
            _GHOSHELL_SESSION_STATE, {"sessionId": self._session_id}
        )
        state = sessions.SessionState.model_validate({**value, "sessionId": self._session_id})
        self._dsh_running = state.running
        return state

    async def when_running(self, *, timeout: float = 300.0) -> sessions.SessionState:
        """Block until the agent is really running — the judgement happens in the plugin; this
        only waits for its answer."""
        return await self._wait_state("running", timeout)

    async def when_idle(self, *, timeout: float = 300.0) -> sessions.SessionState:
        """Block until the agent is stopped **and** the queue is empty.

        Neither condition alone is enough: waiting only for "not running" would wake while input
        is still queued — exactly when it is about to start. The plugin polls the kernel's truth
        in-process, so the verdict does not depend on whether the event stream delivered (events
        drop; memory fields do not).
        """
        return await self._wait_state("idle", timeout)

    async def _wait_state(self, condition: str, timeout: float) -> sessions.SessionState:
        value = await self._client.remote(
            _GHOSHELL_WAIT_STATE,
            {"sessionId": self._session_id, "condition": condition, "timeoutMs": int(timeout * 1000)},
            timeout=timeout + 10.0,  # the plugin waits `timeout`; give it a little more room —
            # the one that should time out first is the plugin.
        )
        state = sessions.SessionState.model_validate({**value, "sessionId": self._session_id})
        self._dsh_running = state.running
        return state

    def on_session_event(
        self,
        event_type: str,
        callback: Callable[[SessionEvent], Awaitable[None]],
    ) -> Callable[[], None]:
        """Register a session-level event callback (the raw envelope) and return the disposer.

        Dispatch is by the event-name string, and the callback receives the raw ``SessionEvent``
        envelope (no model rebuild) — right for governance, logging and whole-stream observation.
        Strongly typed consumption uses :meth:`on_session_event_model`. The same idea as
        TopicService.subscribe: every registration normalises to one dispatcher
        (EventDispatcher).

        Passing ``WILDCARD_EVENT`` ("*") as event_type registers a catch-all — every
        session/event frame is dispatched regardless of name (a whole-stream observation
        surface).
        """
        async def _dispatch(event: SessionEvent) -> None:
            await callback(event)

        return self._register_event_handler(event_type, _dispatch)

    def on_session_event_model(
        self,
        model_cls: type[E],
        callback: Callable[[E], Awaitable[None]],
    ) -> Callable[[], None]:
        """Register a session-level event callback (strongly typed model) and return the
        disposer.

        Dispatch is by ``model_cls.event_type()``; the callback receives the instance
        ``model_cls.from_session_event(event)`` rebuilds. The same idea as
        TopicService.subscribe_model.

        Consumption blocks: dispatch awaits each handler inside the consumer task and does no
        concurrency, and a handler's exception is isolated and logged without affecting the other
        handlers or the consume loop. The same register/dispose pattern as the launcher's
        on_remote_emit / on_remote_waterfall.
        """
        async def _dispatch(event: SessionEvent) -> None:
            model = wire.model_from_event(model_cls, event)
            if model is not None:
                await callback(model)

        return self._register_event_handler(model_cls.event_type(), _dispatch)

    def _register_event_handler(
        self,
        event_type: str,
        dispatcher: EventDispatcher,
    ) -> Callable[[], None]:
        """Hang the dispatcher under the event name and return the disposer. Once disposal
        empties the set, the key goes too."""
        handlers = self._event_handlers.setdefault(event_type, set())
        handlers.add(dispatcher)

        def _remove() -> None:
            handlers.discard(dispatcher)
            if not handlers:
                self._event_handlers.pop(event_type, None)

        return _remove
