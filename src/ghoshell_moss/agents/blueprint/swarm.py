"""The swarm RPC contract — one hive exposed over the gateway as ``agent_swarm/<hive>``.

A hive answers a fixed set of JSON-RPC methods that mirror its blueprint surface
(``Hive`` / ``Agents`` / ``AgentSession``), so any caller that can reach the gateway
can drive a hive without sharing its process:

======================  ===================================================  ==========================
method                  params                                           result
======================  ===================================================  ==========================
``info``                ``{}``                                           ``SwarmInfo``
``create_workspace``    ``{path, name=""}``                              ``Workspace``
``list``                ``{}``                                           ``SwarmRoster``
``get``                 ``{name}``                                       ``AgentState``
``events``              ``{after=0, limit=200, name=""}``                ``SwarmEvents``
``open``                ``{name, workspace, preset="", readonly=false}`` ``AgentState``
``watch``               ``{name, session_id}``                           ``AgentState``
``retire``              ``{name, reason=""}``                            ``SwarmAck``
``clear``               ``{}``                                           ``SwarmAck``
``send``                ``{name, messages, mode="enqueue"}``             ``SwarmAck``
``cancel``              ``{name, reason=""}``                            ``SwarmAck``
``configure``           ``{name, patch}``                                ``SwarmConfigured``
======================  ===================================================  ==========================

Two sides:

- :class:`SwarmServer` — bind a ``Hive`` to the contract and register it on a Matrix:
  ``await matrix.register(SwarmServer.new(matrix, hive))``.
- :class:`SwarmAgentCap` — the client CAP for one agent in a remote hive (directly
  instantiable: hive / preset / session id / workspace). ``steer`` sends one turn and
  waits for its answer; ``inject`` lays context without waking; ``cancel`` stops the turn
  in flight; ``state`` returns the typed ``AgentState``. Observation sugar for a hive's
  roster / info is ``swarm_info`` / ``swarm_roster``. Pair it with ``swarm_monitor``
  (live landscape) and the gateway / hive node (discovery + serving).

The event cursor is the only observation channel: ``events(after=...)`` returns a bounded
window of :class:`~ghoshell_moss.agents.blueprint.agent.AgentSessionEvent`s. A turn's
final answer is the ``output`` phase event of that session (its ``description`` is the
plain text) — the same promise ``on_turn_end`` makes in the blueprint.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from typing import Any

from pydantic import BaseModel, Field

from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.gateway.rpc import RpcService
from ghoshell_moss.message import Message

from .agent import (
    AgentPhase,
    AgentPreset,
    AgentSession,
    AgentSessionEvent,
    AgentState,
    Agents,
    MessageMode,
    SessionId,
    SessionName,
    Workspace,
)
from .hive import Hive

__all__ = [
    "SWARM_SERVICE_TYPE",
    "SWARM_EVENT_BUFFER",
    "SWARM_EVENT_KEY",
    "SwarmPublishedEvent",
    "SwarmInfo",
    "SwarmRoster",
    "SwarmEventEntry",
    "SwarmEvents",
    "SwarmAck",
    "SwarmConfigured",
    "SwarmNameRequest",
    "SwarmEventsRequest",
    "SwarmCreateWorkspaceRequest",
    "SwarmOpenRequest",
    "SwarmWatchRequest",
    "SwarmRetireRequest",
    "SwarmSendRequest",
    "SwarmCancelRequest",
    "SwarmConfigureRequest",
    "SwarmServer",
    "SwarmAgentCap",
    "SwarmTimeoutError",
    "swarm_info",
    "swarm_roster",
]

SWARM_SERVICE_TYPE = "agent_swarm"
"""Service type of every hive on the gateway; the service name is the hive's name."""

SWARM_EVENT_KEY = "event"
"""Business key of the swarm event pub stream — every hive publishes its events here.

This is the mesh observation surface: a monitor subscribes through the service operator
(`operator.sub(RPC_KIND, SWARM_EVENT_KEY, ...)`) and sees every hive's control / return
flow without going through the gateway. Payloads are `SwarmPublishedEvent` JSON.
"""
SWARM_EVENT_BUFFER = 2000
"""How many events the server keeps for pull-based ``events(after=...)`` cursors."""


# --------------------------------------------------------------------------- #
# Wire models
# --------------------------------------------------------------------------- #


class SwarmInfo(BaseModel):
    """``info`` — the hive's identity and its two policy lists."""

    name: str
    engine: str
    version: str
    workspaces: list[Workspace] = Field(default_factory=list)
    presets: list[AgentPreset] = Field(default_factory=list)


class SwarmRoster(BaseModel):
    """``list`` — every agent currently held, in roster order."""

    agents: list[AgentState] = Field(default_factory=list)


class SwarmEventEntry(BaseModel):
    """One event in the hive's pull buffer, stamped with its cursor position."""

    seq: int
    event: AgentSessionEvent


class SwarmPublishedEvent(BaseModel):
    """What a hive publishes on ``SWARM_EVENT_KEY`` — the mesh observation frame."""

    hive: str
    seq: int
    event: AgentSessionEvent


class SwarmEvents(BaseModel):
    """``events`` — the window after a cursor, and where to continue."""

    events: list[SwarmEventEntry] = Field(default_factory=list)
    next: int = 0
    """Pass as ``after`` on the next poll."""

    latest: int = 0
    """The current top of the cursor — ``events(after=0, limit=0).latest`` syncs from now."""


class SwarmAck(BaseModel):
    """``retire`` / ``clear`` / ``send`` / ``cancel`` — accepted."""

    ok: bool = True


class SwarmConfigured(BaseModel):
    """``configure`` — what is now in force, in the agent's own words."""

    result: str = ""


class SwarmEmpty(BaseModel):
    pass


class SwarmNameRequest(BaseModel):
    name: str


class SwarmCreateWorkspaceRequest(BaseModel):
    path: str
    name: str = ""


class SwarmEventsRequest(BaseModel):
    after: int = 0
    limit: int = 200
    name: str = ""


class SwarmOpenRequest(SwarmNameRequest):
    workspace: str
    preset: str = ""
    readonly: bool = False


class SwarmWatchRequest(SwarmNameRequest):
    session_id: SessionId


class SwarmRetireRequest(SwarmNameRequest):
    reason: str = ""


class SwarmSendRequest(SwarmNameRequest):
    messages: list[Message | str] = Field(default_factory=list)
    mode: MessageMode = MessageMode.enqueue


class SwarmCancelRequest(SwarmNameRequest):
    reason: str = ""


class SwarmConfigureRequest(SwarmNameRequest):
    patch: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Server: a Hive bound to the contract
# --------------------------------------------------------------------------- #


class SwarmServer:
    """A ``Hive`` exposed as the fixed swarm RPC service on a Matrix.

    ``SwarmServer.new(matrix, hive)`` builds the service and its handlers;
    ``await matrix.register(server)`` enters it (subscribes the event buffer,
    provides ``agent_swarm/<hive.name>`` on the operator). Exiting disposes both.
    """

    def __init__(
            self,
            hive: Hive,
            *,
            matrix: Any,
            service_type: str = SWARM_SERVICE_TYPE,
            name: str = "",
            logger: logging.Logger | None = None,
    ):
        self._hive = hive
        self._service_type = service_type
        self._name = name or hive.name
        self._logger = logger or logging.getLogger("moss.swarm")
        self._events: deque[SwarmEventEntry] = deque(maxlen=SWARM_EVENT_BUFFER)
        self._seq = 0
        self._publishing = False
        self._dispose_events = None
        self._rpc = RpcService.new(
            matrix,
            type=service_type,
            name=self._name,
            description=(
                f"swarm RPC for hive {hive.name} ({hive.engine_name} {hive.version}) — "
                f"the Hive / Agents / AgentSession surface"
            ),
        )
        self._register_methods()

    @classmethod
    def new(
            cls,
            matrix: Any,
            hive: Hive,
            *,
            service_type: str = SWARM_SERVICE_TYPE,
            name: str = "",
            logger: logging.Logger | None = None,
    ) -> "SwarmServer":
        return cls(hive, matrix=matrix, service_type=service_type, name=name, logger=logger)

    @property
    def rpc(self) -> RpcService:
        return self._rpc

    @property
    def address(self) -> str:
        return f"{self._service_type}/{self._name}"

    # -- lifecycle ---------------------------------------------------------

    async def __aenter__(self) -> "SwarmServer":
        await self._rpc.__aenter__()
        self._publishing = True
        self._dispose_events = self._hive.agents().on_event(self._record_event)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._publishing = False
        if self._dispose_events is not None:
            try:
                self._dispose_events()
            except Exception:  # noqa: BLE001 — a broken disposer must not block teardown
                self._logger.warning("swarm: dispose event hook failed", exc_info=True)
            self._dispose_events = None
        await self._rpc.__aexit__(exc_type, exc_val, exc_tb)

    # -- event buffer ------------------------------------------------------

    def _record_event(self, event: AgentSessionEvent) -> None:
        self._seq += 1
        entry = SwarmEventEntry(seq=self._seq, event=event)
        self._events.append(entry)
        if self._publishing:
            try:
                payload = SwarmPublishedEvent(
                    hive=self._name, seq=entry.seq, event=event,
                ).model_dump_json().encode("utf-8")
                self._rpc.provider.pub(SWARM_EVENT_KEY, payload)
            except Exception:  # noqa: BLE001 — observation must never break the hive
                self._logger.warning("swarm: publish event failed", exc_info=True)

    # -- method table ------------------------------------------------------

    def _register_methods(self) -> None:
        rpc = self._rpc
        rpc.register("info", SwarmEmpty, SwarmInfo, self._info)
        rpc.register(
            "create_workspace", SwarmCreateWorkspaceRequest, Workspace, self._create_workspace,
        )
        rpc.register("list", SwarmEmpty, SwarmRoster, self._list)
        rpc.register("get", SwarmNameRequest, AgentState, self._get)
        rpc.register("events", SwarmEventsRequest, SwarmEvents, self._poll)
        rpc.register("open", SwarmOpenRequest, AgentState, self._open)
        rpc.register("watch", SwarmWatchRequest, AgentState, self._watch)
        rpc.register("retire", SwarmRetireRequest, SwarmAck, self._retire)
        rpc.register("clear", SwarmEmpty, SwarmAck, self._clear)
        rpc.register("send", SwarmSendRequest, SwarmAck, self._send)
        rpc.register("cancel", SwarmCancelRequest, SwarmAck, self._cancel)
        rpc.register("configure", SwarmConfigureRequest, SwarmConfigured, self._configure)

    # -- handlers ----------------------------------------------------------

    def _agents(self) -> Agents:
        return self._hive.agents()

    def _info(self, _req: SwarmEmpty) -> SwarmInfo:
        hive = self._hive
        return SwarmInfo(
            name=hive.name,
            engine=hive.engine_name,
            version=hive.version,
            workspaces=hive.workspaces(),
            presets=hive.presets(),
        )

    async def _create_workspace(self, req: SwarmCreateWorkspaceRequest) -> Workspace:
        return await self._hive.create_workspace(req.path, req.name)

    def _list(self, _req: SwarmEmpty) -> SwarmRoster:
        return SwarmRoster(agents=[s.state() for s in self._agents().list_sessions()])

    def _get(self, req: SwarmNameRequest) -> AgentState:
        return self._agents().get(req.name).state()

    def _poll(self, req: SwarmEventsRequest) -> SwarmEvents:
        items = [entry for entry in self._events if entry.seq > req.after]
        if req.name:
            items = [entry for entry in items if entry.event.session_name == req.name]
        page = items[: req.limit] if req.limit > 0 else []
        next_cursor = page[-1].seq if page else max(req.after, self._seq)
        return SwarmEvents(events=page, next=next_cursor, latest=self._seq)

    async def _open(self, req: SwarmOpenRequest) -> AgentState:
        session = await self._agents().open(
            req.name,
            workspace=req.workspace,
            preset=req.preset,
            readonly=req.readonly,
        )
        return session.state()

    async def _watch(self, req: SwarmWatchRequest) -> AgentState:
        session = await self._agents().watch(req.name, req.session_id)
        return session.state()

    async def _retire(self, req: SwarmRetireRequest) -> SwarmAck:
        await self._agents().retire(req.name, reason=req.reason)
        return SwarmAck()

    async def _clear(self, _req: SwarmEmpty) -> SwarmAck:
        await self._agents().clear()
        return SwarmAck()

    async def _send(self, req: SwarmSendRequest) -> SwarmAck:
        session = self._agents().get(req.name)
        messages = [
            Message.new(tag="user").with_content(m) if isinstance(m, str) else m
            for m in req.messages
        ]
        await session.send(*messages, mode=req.mode)
        return SwarmAck()

    async def _cancel(self, req: SwarmCancelRequest) -> SwarmAck:
        await self._agents().get(req.name).cancel(req.reason)
        return SwarmAck()

    async def _configure(self, req: SwarmConfigureRequest) -> SwarmConfigured:
        result = await self._agents().get(req.name).configure(req.patch)
        return SwarmConfigured(result=result)


# --------------------------------------------------------------------------- #
# Client: one agent in a remote hive
# --------------------------------------------------------------------------- #


class SwarmTimeoutError(TimeoutError):
    """A ``steer`` did not see its turn's answer in time."""


def _message_json(message: str | Message) -> dict[str, Any]:
    """One outbound message in the JSON-RPC request shape."""
    if isinstance(message, Message):
        return message.model_dump(mode="json")
    return Message.new(tag="user").with_content(message).model_dump(mode="json")


class SwarmAgentCap(CAP):
    """One agent in a swarm hive — hive / preset / session id in, typed results out.

    Instantiate directly (no subclass)::

        cap = SwarmAgentCap(hive="dsh_0_2_0_rc_2", workspace="playground", preset="standard")
        async with cap:
            answer = await cap.steer("say hello")   # str, the turn's final answer
            state = await cap.state()               # AgentState

    ``steer`` sends one turn and returns its final answer; ``inject`` lays context without
    waking the carrier; ``cancel`` stops the turn in flight; ``configure`` patches the
    session settings; ``state`` is the typed :class:`AgentState`; ``retire`` ends the
    membership. ``async with`` opens a session under ``name`` (auto-named when empty) and
    retires it on exit; passing ``session_id`` takes up an existing session with ``watch``
    instead.

    ``hive`` is the hive's name (the name in ``agent_swarm/<hive>``); ``gateway`` is a
    :class:`~ghoshell_moss.gateway.client.GatewayClient`, a base URL, or ``None`` (discover
    the workspace gateway). The driver (the gateway transport + event cursor) is hidden
    behind this surface.

    The class only returns results — whether to bridge them to a MessageBox room (moss
    ``Message`` bodies may carry images and other blocks) is the script's own logic
    (``MessageBoxScript`` is the cap for that). The landscape of every hive is observed by
    the ``swarm_monitor`` node; discover-hive info/roster sugar: ``swarm_info`` /
    ``swarm_roster``.
    """

    hive: str = ""
    name: str = ""
    workspace: str = ""
    preset: str = ""
    readonly: bool = False
    timeout: float = 600.0
    session_id: str = ""

    def __init__(
            self,
            *,
            hive: str = "",
            name: str = "",
            workspace: str = "",
            preset: str = "",
            readonly: bool = False,
            timeout: float = 600.0,
            gateway: Any = None,
            session_id: str = "",
    ):
        if hive:
            self.hive = hive
        if name:
            self.name = name
        if workspace:
            self.workspace = workspace
        if preset:
            self.preset = preset
        if readonly:
            self.readonly = readonly
        if timeout:
            self.timeout = timeout
        if session_id:
            self.session_id = session_id
        self._gateway = gateway
        self._state: AgentState | None = None
        self._cursor: int = 0
        self._opened = False
        self._closed = False

    # -- addressing ---------------------------------------------------------

    @property
    def address(self) -> str:
        return f"{SWARM_SERVICE_TYPE}/{self.hive}"

    @property
    def id(self) -> str:
        """The session's engine id once opened (empty before)."""
        return self._state.id if self._state is not None else ""

    def _client(self):
        from ghoshell_moss.gateway.client import GatewayClient

        if isinstance(self._gateway, str):
            return GatewayClient(self._gateway)
        if self._gateway is None:
            self._gateway = GatewayClient.discover()
        return self._gateway

    async def _call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        client = self._client()
        return await asyncio.to_thread(client.call, self.address, method, params or {})

    # -- lifecycle ----------------------------------------------------------

    async def __aenter__(self) -> "SwarmAgentCap":
        await self._ensure_session()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._opened and not self._closed:
            await self.retire()

    async def _ensure_session(self) -> AgentState:
        if self._state is not None:
            return self._state
        if not self.name:
            self.name = f"swarm-{uuid.uuid4().hex[:8]}"
        if self.session_id:
            raw = await self._call("watch", {"name": self.name, "session_id": self.session_id})
        else:
            raw = await self._call("open", {
                "name": self.name,
                "workspace": self.workspace,
                "preset": self.preset,
                "readonly": self.readonly,
            })
            self._opened = True
        self._state = AgentState.model_validate(raw)
        await self._sync_cursor()
        return self._state

    # -- driving ------------------------------------------------------------

    async def steer(self, message: str | Message, *, timeout: float | None = None) -> str:
        """Send one turn and return its final answer (plain text)."""
        await self._ensure_session()
        await self._call("send", {
            "name": self.name,
            "messages": [_message_json(message)],
            "mode": MessageMode.steer.value,
        })
        deadline = asyncio.get_running_loop().time() + (timeout if timeout is not None else self.timeout)
        while True:
            reply = await self._call("events", {
                "after": self._cursor,
                "limit": 200,
                "name": self.name,
            })
            page = SwarmEvents.model_validate(reply)
            for entry in page.events:
                self._cursor = entry.seq
                event = entry.event
                if event.session_name == self.name and event.phase == AgentPhase.output:
                    return event.description
            if page.next > self._cursor:
                self._cursor = page.next
            if asyncio.get_running_loop().time() >= deadline:
                raise SwarmTimeoutError(
                    f"swarm agent {self.hive}/{self.name}: no answer within "
                    f"{timeout if timeout is not None else self.timeout}s"
                )
            await asyncio.sleep(0.25)

    async def inject(self, message: str | Message) -> None:
        """Put a message into the session without running a turn."""
        await self._ensure_session()
        await self._call("send", {
            "name": self.name,
            "messages": [_message_json(message)],
            "mode": MessageMode.inject.value,
        })

    async def cancel(self, reason: str = "") -> None:
        """Stop the turn in flight; ``reason`` reaches the agent itself."""
        await self._call("cancel", {"name": self.name, "reason": reason})

    async def configure(self, patch: dict[str, Any]) -> str:
        raw = await self._call("configure", {"name": self.name, "patch": patch})
        if isinstance(raw, dict):
            return str(raw.get("result", ""))
        return str(raw or "")

    async def state(self) -> AgentState:
        """Read the agent's current state from the hive."""
        raw = await self._call("get", {"name": self.name})
        self._state = AgentState.model_validate(raw)
        return self._state

    async def retire(self, reason: str = "") -> None:
        """End this agent's membership in the hive."""
        await self._call("retire", {"name": self.name, "reason": reason})
        self._closed = True

    # -- event cursor -------------------------------------------------------

    async def _sync_cursor(self) -> None:
        reply = await self._call("events", {"after": 0, "limit": 0})
        page = SwarmEvents.model_validate(reply)
        self._cursor = page.latest

    async def events(self, after: int | None = None, limit: int = 200) -> SwarmEvents:
        """Pull events after a cursor (default: this handle's own cursor)."""
        cursor = self._cursor if after is None else after
        reply = await self._call("events", {"after": cursor, "limit": limit, "name": self.name})
        page = SwarmEvents.model_validate(reply)
        if after is None and page.next > self._cursor:
            self._cursor = page.next
        return page


# --------------------------------------------------------------------------- #
# Observation sugar — gateway calls for a hive's info and roster
# --------------------------------------------------------------------------- #


async def _call_hive(
        hive: str, method: str, params: dict[str, Any] | None = None, gateway: Any = None,
) -> Any:
    from ghoshell_moss.gateway.client import GatewayClient

    if isinstance(gateway, str):
        client = GatewayClient(gateway)
    elif gateway is None:
        client = GatewayClient.discover()
    else:
        client = gateway
    return await asyncio.to_thread(client.call, f"{SWARM_SERVICE_TYPE}/{hive}", method, params or {})


async def swarm_info(hive: str, *, gateway: Any = None) -> SwarmInfo:
    """Read a hive's identity and policy lists (``info``) — one gateway call."""
    raw = await _call_hive(hive, "info", gateway=gateway)
    return SwarmInfo.model_validate(raw)


async def swarm_roster(hive: str, *, gateway: Any = None) -> list[AgentState]:
    """Read a hive's current roster (``list``) — one gateway call."""
    raw = await _call_hive(hive, "list", gateway=gateway)
    return SwarmRoster.model_validate(raw).agents
