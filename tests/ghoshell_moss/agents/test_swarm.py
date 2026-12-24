"""Swarm RPC — a Hive exposed as `agent_swarm/<name>`, and the SwarmAgentCap client CAP."""

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_moss.agents.blueprint.agent import (
    AgentPhase,
    AgentPreset,
    AgentSession,
    AgentSessionEvent,
    AgentState,
    Agents,
    MessageMode,
    Workspace,
)
from ghoshell_moss.agents.blueprint.hive import Hive
from ghoshell_moss.agents.blueprint.swarm import (
    SWARM_SERVICE_TYPE,
    SwarmAgentCap,
    SwarmEvents,
    SwarmServer,
    SwarmTimeoutError,
)


def _content_text(content) -> str:
    if isinstance(content, dict):
        return str(content.get("text", ""))
    return str(getattr(content, "text", ""))


class _FakeSession(AgentSession):
    def __init__(self, agents: "_FakeAgents", name: str, workspace: str = "ws"):
        self._agents = agents
        self._name = name
        self._state = AgentState(id=f"sid-{name}", name=name, preset="p", workspace_id=workspace)
        self.preset_snapshot = AgentPreset(id="p")
        self.sent: list[tuple[tuple, MessageMode]] = []
        self.cancelled: list[str] = []
        self.configures: list[dict] = []

    @property
    def name(self):
        return self._name

    @property
    def preset(self):
        return self.preset_snapshot

    def state(self):
        return self._state

    async def send(self, *messages, mode=MessageMode.enqueue):
        self.sent.append((messages, mode))
        # Emulate a turn ending with an answer: one output event on this session.
        text = "\n".join(
            _content_text(content) for m in messages for content in getattr(m, "contents", [])
        )
        self._agents.emit(AgentSessionEvent(
            hive="fake", engine="fake@1", session_id=self._state.id,
            session_name=self._name, preset="p", event_name="turn_end",
            description=f"answer: {text}", phase=AgentPhase.output,
            payload={"text": f"answer: {text}"},
        ))

    async def cancel(self, reason=""):
        self.cancelled.append(reason)

    async def configure(self, patch):
        self.configures.append(patch)
        return f"configured {patch}"

    def on_session_event(self, hook):
        return lambda: None

    def on_turn_end(self, callback):
        return lambda: None


class _FakeAgents(Agents):
    def __init__(self):
        self.sessions: dict[str, _FakeSession] = {}
        self.hooks: list = []

    def list_sessions(self):
        return list(self.sessions.values())

    def get(self, name):
        if name not in self.sessions:
            raise NameError(name)
        return self.sessions[name]

    def on_event(self, callback):
        self.hooks.append(callback)

        def _dispose():
            if callback in self.hooks:
                self.hooks.remove(callback)

        return _dispose

    async def open(self, name, *, workspace, preset="", readonly=False):
        if name in self.sessions:
            raise ValueError(f"{name!r} is already held")
        session = _FakeSession(self, name, workspace)
        self.sessions[name] = session
        return session

    async def watch(self, name, session_id):
        for session in self.sessions.values():
            if session.state().id == session_id:
                return session
        raise KeyError(session_id)

    async def retire(self, name, reason=""):
        self.sessions.pop(name, None)

    async def clear(self):
        self.sessions.clear()

    def emit(self, event: AgentSessionEvent):
        for hook in list(self.hooks):
            hook(event)


class _FakeHive(Hive):
    def __init__(self):
        self._agents = _FakeAgents()
        self._presets = [AgentPreset(id="p", name="P")]
        self._workspaces = [Workspace(id="ws", name="ws", path="/tmp/ws")]

    @property
    def name(self):
        return "fake_hive"

    @property
    def engine_name(self):
        return "fake"

    @property
    def version(self):
        return "1"

    @property
    def root(self):
        return Path("/tmp")

    def workspaces(self):
        return list(self._workspaces)

    def presets(self):
        return list(self._presets)

    def preset(self, ref):
        for preset in self._presets:
            if preset.id == ref:
                return preset
        raise KeyError(ref)

    async def create_workspace(self, path, name=""):
        raise NotImplementedError

    def agents(self):
        return self._agents


class _Handle:
    def __init__(self, key):
        self.key = key

    def close(self):
        pass


class _Provider:
    def __init__(self, declaration):
        self.meta = declaration.to_meta("node/test/cell")
        self.handlers = {}
        self.published = []

    def queryable(self, key, handler):
        self.handlers[key] = handler
        return _Handle(key)

    def pub(self, key, payload):
        self.published.append((key, payload))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


class _Operator:
    def __init__(self):
        self.providers: dict = {}

    async def provide(self, declaration):
        provider = _Provider(declaration)
        self.providers[declaration.kind()] = provider
        return provider


class _Matrix:
    def __init__(self, operator, workspace: Path):
        self._operator = operator
        self.env = SimpleNamespace(workspace_path=workspace, project_id="proj")
        self.logger = logging.getLogger("test.swarm")

    async def service_operator(self):
        return self._operator


async def _coro(value):
    return value


class _StubGateway:
    """Routes a SwarmAgentCap call straight to the server's registered queryable handlers."""

    def __init__(self, operator: _Operator, address: str):
        self._operator = operator
        self._address = address
        self.methods: list[str] = []

    def call(self, address, method, params=None):
        assert address == self._address
        self.methods.append(method)
        provider = self._operator.providers["rpc"]
        handler = provider.handlers[method]
        payload = json.dumps(params or {}).encode()
        raw = asyncio.run(handler({"payload": payload}))
        envelope = json.loads(raw)
        if not envelope["ok"]:
            raise RuntimeError(envelope["error"])
        return envelope["result"]


@pytest.mark.asyncio
async def test_swarm_server_registers_fixed_service_and_serves_info(tmp_path):
    hive = _FakeHive()
    operator = _Operator()
    matrix = _Matrix(operator, tmp_path)
    server = SwarmServer.new(matrix, hive)
    assert server.address == f"{SWARM_SERVICE_TYPE}/fake_hive"
    await server.__aenter__()
    try:
        declaration = operator.providers["rpc"].meta
        assert declaration["kind"] == "rpc"
        assert declaration["data"]["type"] == SWARM_SERVICE_TYPE
        assert declaration["data"]["name"] == "fake_hive"
        for method in ("info", "list", "get", "events", "open", "watch",
                       "retire", "clear", "send", "cancel", "configure"):
            assert method in operator.providers["rpc"].handlers
        gateway = _StubGateway(operator, server.address)
        info = await asyncio.to_thread(gateway.call, server.address, "info", {})
        assert info["name"] == "fake_hive"
        assert info["engine"] == "fake"
        assert info["workspaces"][0]["name"] == "ws"
    finally:
        await server.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_swarm_agent_drives_a_session_over_the_wire(tmp_path):
    hive = _FakeHive()
    operator = _Operator()
    server = SwarmServer.new(_Matrix(operator, tmp_path), hive)
    await server.__aenter__()
    gateway = _StubGateway(operator, server.address)
    try:
        agent = SwarmAgentCap(hive="fake_hive", name="worker", workspace="ws", gateway=gateway)
        async with agent:
            answer = await agent.steer("hello there")
            assert answer == "answer: hello there"

            state = await agent.state()
            assert state.name == "worker"

            await agent.inject("some context")
            session = hive.agents().get("worker")
            assert session.sent[-1][1] is MessageMode.inject

            await agent.cancel("stop")
            assert session.cancelled == ["stop"]

            configured = await agent.configure({"effort": "high"})
            assert "effort" in configured
            assert session.configures[-1] == {"effort": "high"}

        # __aexit__ retires the session
        assert hive.agents().list_sessions() == []
    finally:
        await server.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_swarm_events_cursor_pages_and_filters(tmp_path):
    hive = _FakeHive()
    operator = _Operator()
    server = SwarmServer.new(_Matrix(operator, tmp_path), hive)
    await server.__aenter__()
    try:
        agents = hive.agents()
        await agents.open("a", workspace="ws")
        await agents.open("b", workspace="ws")

        def event(name, phase, text):
            return AgentSessionEvent(
                hive="fake", engine="fake@1", session_id=f"sid-{name}",
                session_name=name, preset="p", event_name="e",
                description=text, phase=phase,
            )

        agents.emit(event("a", AgentPhase.running, "a1"))
        agents.emit(event("b", AgentPhase.running, "b1"))
        agents.emit(event("a", AgentPhase.output, "a2"))

        handler = operator.providers["rpc"].handlers["events"]

        async def poll(params):
            return json.loads(await handler({"payload": json.dumps(params).encode()}))["result"]

        first = await poll({"after": 0, "limit": 2})
        assert [e["event"]["description"] for e in first["events"]] == ["a1", "b1"]
        assert first["next"] == 2
        assert first["latest"] == 3

        second = await poll({"after": first["next"], "limit": 10})
        assert [e["event"]["description"] for e in second["events"]] == ["a2"]
        assert second["next"] == 3

        filtered = await poll({"after": 0, "limit": 10, "name": "b"})
        assert [e["event"]["description"] for e in filtered["events"]] == ["b1"]

        synced = await poll({"after": 0, "limit": 0})
        assert synced["events"] == []
        assert synced["latest"] == 3

        # every event is also published on the mesh observation key
        from ghoshell_moss.agents.blueprint.swarm import SWARM_EVENT_KEY, SwarmPublishedEvent
        published = [
            SwarmPublishedEvent.model_validate_json(payload)
            for key, payload in operator.providers["rpc"].published
            if key == SWARM_EVENT_KEY
        ]
        assert [item.event.description for item in published] == ["a1", "b1", "a2"]
        assert published[0].hive == "fake_hive"
    finally:
        await server.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_swarm_agent_steer_times_out_without_an_output_event(tmp_path):
    hive = _FakeHive()
    operator = _Operator()
    server = SwarmServer.new(_Matrix(operator, tmp_path), hive)
    await server.__aenter__()
    try:
        # No session behind the RPC that emits anything: steal send into a no-op agents.
        class _SilentAgents(_FakeAgents):
            async def open(self, name, *, workspace, preset="", readonly=False):
                session = _FakeSession(self, name, workspace)
                session.send = self._silent_send(session)
                self.sessions[name] = session
                return session

            def _silent_send(self, session):
                async def _send(*messages, mode=MessageMode.enqueue):
                    return None

                return _send

        hive._agents = _SilentAgents()
        gateway = _StubGateway(operator, server.address)
        agent = SwarmAgentCap(hive="fake_hive", name="quiet", workspace="ws", timeout=0.6, gateway=gateway)
        async with agent:
            with pytest.raises(SwarmTimeoutError):
                await agent.steer("anyone?")
    finally:
        await server.__aexit__(None, None, None)
