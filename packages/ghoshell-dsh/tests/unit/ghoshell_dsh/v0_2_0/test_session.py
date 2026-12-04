"""Behavioural evidence for DshSession's state face — the status mirror events plus the
on_session_event* dispatch.

Covered:
- the running property: False before start and before anything was heard; api-session/status
  only updates that cache and takes no part in the verdict.
- when_idle / when_running: always ask the plugin (waitState) instead of treating a local event
  as the truth.
- on_session_event_model(AssistantMessageEvent) takes each step's event, and the token_usage
  property accumulates the session total.
- on_session_event (raw) takes the raw SessionEvent envelope and coexists with typed callbacks.
- after the disposer unbinds, no further event arrives.
- different event names go to their own handlers, and an unregistered name is ignored silently.
"""

import asyncio

import pytest

from ghoshell_dsh.v0_2_0 import wire
from ghoshell_dsh.v0_2_0.session import DshSession, WILDCARD_EVENT
from ghoshell_dsh.v0_2_0.types import sessions
from ghoshell_dsh.v0_2_0.types.session_events import (
    AssistantMessageEvent,
    ContentBlock,
    EpochHeader,
    Message,
    RequestHeader,
    SessionEvent,
    TokenUsage,
    TurnEnd,
    TurnEndReason,
    TurnStart,
)


class _DummyClient:
    """The frame-consumption path never touches the client, so a dummy is enough to build one."""

    pass


class _StateClient:
    """answers the plugin's state verbs with a scripted sequence."""

    def __init__(self, states):
        self._states = list(states)
        self.remote_calls: list[tuple[str, dict]] = []
        self.timeouts: list[float | None] = []

    async def remote(self, method, request, **kwargs):
        self.remote_calls.append((method, request))
        self.timeouts.append(kwargs.get("timeout"))
        return self._states.pop(0)


class _RpcClient:
    """The dummy client for the pull path — call() returns a preset value and plugin_call() a
    preset plugin JSON."""

    def __init__(
        self,
        model_catalog=None,
        session_list_value=None,
        page_value=None,
        plugin_values=None,
    ):
        self._model_catalog = model_catalog
        self._session_list_value = session_list_value
        self._page_value = page_value
        self._plugin_values = plugin_values or {}
        self.calls: list[str] = []
        self.prompt_params: list = []
        self.page_params: list = []
        self.plugin_calls: list[tuple[str, dict]] = []

    async def call(self, method, params, value_cls, *, args_key="request"):
        self.calls.append(method)
        if method == "session/modelCatalog":
            return self._model_catalog
        if method == "session/list":
            return self._session_list_value
        if method == "session/page":
            self.page_params.append(params)
            return self._page_value or sessions.SessionPageValue()
        if method == "session/prompt":
            self.prompt_params.append(params)
            return sessions.SessionPromptValue(accepted=True)
        if method == "session/cancel":
            return sessions.SessionCancelValue(accepted=True)
        raise AssertionError(f"unexpected rpc {method}")

    async def plugin_call(self, path, payload=None):
        self.plugin_calls.append((path, payload or {}))
        return self._plugin_values.get(path, {})


def _usage_event(input_tokens: int, output_tokens: int) -> SessionEvent:
    model = AssistantMessageEvent(
        turn=1,
        step=0,
        message=Message(content=[ContentBlock(type="text", text="hi")]),
        usage=TokenUsage(inputTokens=input_tokens, outputTokens=output_tokens),
    )
    model.meta.type = model.event_type()
    return wire.model_to_event(model)


def _request_header_event(system: str) -> SessionEvent:
    model = RequestHeader(header=EpochHeader(system=system), reason="initial")
    model.meta.type = model.event_type()
    return wire.model_to_event(model)


def _session_added_summary(cwd: str, agent_preset: str, session_id: str = "s1") -> dict:
    return {"sessionId": session_id, "cwd": cwd, "agentPreset": agent_preset}


def _turn_start_event(turn: int) -> SessionEvent:
    model = TurnStart(turn=turn)
    model.meta.type = model.event_type()
    return wire.model_to_event(model)


def _turn_end_event(turn: int, kind: str) -> SessionEvent:
    model = TurnEnd(turn=turn, reason=TurnEndReason(kind=kind))
    model.meta.type = model.event_type()
    return wire.model_to_event(model)


def _assistant_message_event(text: str, turn: int = 1) -> SessionEvent:
    model = AssistantMessageEvent(
        turn=turn,
        step=0,
        message=Message(content=[ContentBlock(type="text", text=text)]),
    )
    model.meta.type = model.event_type()
    return wire.model_to_event(model)


async def _drain(session: DshSession) -> None:
    """Wait for the session's consume task to work through the frames already queued (a white-box
    check: watch the internal queue drain)."""
    for _ in range(1000):
        if not session._queue:
            return
        await asyncio.sleep(0)
    raise AssertionError("session consume queue did not drain")


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_running_is_false_until_something_is_known():
    """With nothing heard yet, running is False — enough to display, not enough to decide."""
    session = DshSession(session_id="s1", client=_DummyClient())
    async with session:
        assert session.running is False


@pytest.mark.asyncio
async def test_status_frames_update_the_cache_only():
    """api-session/status updates the running cache; it no longer decides what when_idle waits
    for."""
    session = DshSession(session_id="s1", client=_DummyClient())
    async with session:
        session.accept_host_event("api-session/status", ["s1", True])
        await asyncio.sleep(0)
        assert session.running is True

        session.accept_host_event("api-session/status", ["s1", False])
        await asyncio.sleep(0)
        assert session.running is False


@pytest.mark.asyncio
async def test_when_idle_asks_the_plugin():
    """The verdict is the plugin's: when_idle sends waitState(condition=idle) and adopts its
    answer."""
    client = _StateClient(
        [
            {"sessionId": "s1", "running": False, "hasPending": False, "turn": 7, "seq": 42, "attached": True},
        ]
    )
    session = DshSession(session_id="s1", client=client)
    async with session:
        state = await session.when_idle(timeout=5)
        assert client.remote_calls == [
            ("ghoshell/waitState", {"sessionId": "s1", "condition": "idle", "timeoutMs": 5000})
        ]
        assert state.turn == 7 and state.hasPending is False
        assert session.running is False


@pytest.mark.asyncio
async def test_inject_defaults_to_waiting_for_the_claim():
    """inject waits for "claimed" by default: the default argument is claimed, the caller supplies
    how long to wait, and it travels this call's read timeout."""
    client = _StateClient(
        [{"messageId": "m-1", "claimed": True, "turn": 7, "woke": True}]
    )
    session = DshSession(session_id="s1", client=client)
    async with session:
        result = await session.inject("hello", timeout=12.0)
        method, payload = client.remote_calls[0]
        assert method == "ghoshell/inject"
        assert payload == {"sessionId": "s1", "text": "hello", "wait": "claimed", "timeoutMs": 12000}
        assert client.timeouts[0] == pytest.approx(22.0)  # the plugin waits 12s, the client adds 10s
        assert result.claimed is True and result.turn == 7 and result.woke is True


@pytest.mark.asyncio
async def test_inject_accepted_does_not_claim_to_have_landed():
    client = _StateClient([{"messageId": "m-2", "claimed": False, "turn": None, "woke": False}])
    session = DshSession(session_id="s1", client=client)
    async with session:
        result = await session.inject("held", wait="accepted")
        assert client.remote_calls[0][1]["wait"] == "accepted"
        assert result.claimed is False and result.woke is False


@pytest.mark.asyncio
async def test_when_running_uses_the_running_condition():
    client = _StateClient(
        [{"sessionId": "s1", "running": True, "hasPending": True, "attached": True}],
    )
    session = DshSession(session_id="s1", client=client)
    async with session:
        state = await session.when_running(timeout=2)
        assert client.remote_calls[0][1]["condition"] == "running"
        assert state.running is True and session.running is True


@pytest.mark.asyncio
async def test_usage_accumulates_and_event_fires():
    """on_session_event_model(AssistantMessageEvent) takes each step's event, and the token_usage
    property accumulates the session total."""
    session = DshSession(session_id="s1", client=_DummyClient())
    got = asyncio.Event()
    seen: list[tuple[int, int]] = []

    async def on_assistant(event: AssistantMessageEvent) -> None:
        seen.append((event.usage.inputTokens, event.usage.outputTokens))
        got.set()

    session.on_session_event_model(AssistantMessageEvent, on_assistant)
    async with session:
        session.accept_session_event(_usage_event(10, 5))
        await asyncio.wait_for(got.wait(), 1)
        got.clear()
        session.accept_session_event(_usage_event(20, 3))
        await asyncio.wait_for(got.wait(), 1)

    # The callback takes each step's event (not the running total); the session total is read
    # through the token_usage property.
    assert seen == [(10, 5), (20, 3)]
    assert session.token_usage.inputTokens == 30
    assert session.token_usage.outputTokens == 8


@pytest.mark.asyncio
async def test_raw_event_handler_receives_envelope():
    """on_session_event (raw) takes the raw SessionEvent envelope and coexists with typed
    callbacks."""
    session = DshSession(session_id="s1", client=_DummyClient())
    raw_seen: list[str] = []
    typed_seen: list[int] = []

    async def on_raw(event: SessionEvent) -> None:
        raw_seen.append(event.meta.type)

    async def on_typed(event: AssistantMessageEvent) -> None:
        typed_seen.append(event.usage.inputTokens)

    session.on_session_event("assistant/message", on_raw)
    session.on_session_event_model(AssistantMessageEvent, on_typed)
    async with session:
        session.accept_session_event(_usage_event(5, 0))
        await _drain(session)

    assert raw_seen == ["assistant/message"]
    assert typed_seen == [5]


@pytest.mark.asyncio
async def test_event_handler_disposer_removes():
    """After the disposer unbinds, no further event of that name arrives."""
    session = DshSession(session_id="s1", client=_DummyClient())
    got = asyncio.Event()
    seen: list[int] = []

    async def on_assistant(event: AssistantMessageEvent) -> None:
        seen.append(event.usage.inputTokens)
        got.set()

    remove = session.on_session_event_model(AssistantMessageEvent, on_assistant)
    async with session:
        session.accept_session_event(_usage_event(1, 0))
        await asyncio.wait_for(got.wait(), 1)

        remove()
        got.clear()
        session.accept_session_event(_usage_event(2, 0))
        # Nothing arrives after unbinding, so the wait times out.
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(got.wait(), 0.05)

    assert seen == [1]


@pytest.mark.asyncio
async def test_event_dispatch_routes_by_event_name():
    """Different event names go to their own handlers; the events do not leak into each other."""
    session = DshSession(session_id="s1", client=_DummyClient())
    assistant_seen: list[int] = []
    header_seen: list[str] = []

    async def on_assistant(event: AssistantMessageEvent) -> None:
        assistant_seen.append(event.usage.inputTokens)

    async def on_header(event: RequestHeader) -> None:
        header_seen.append(event.header.system)

    session.on_session_event_model(AssistantMessageEvent, on_assistant)
    session.on_session_event_model(RequestHeader, on_header)
    async with session:
        session.accept_session_event(_usage_event(9, 1))
        session.accept_session_event(_request_header_event("prompt: p"))
        session.accept_session_event(_request_header_event("prompt: q"))
        await _drain(session)

    assert assistant_seen == [9]
    assert header_seen == ["prompt: p", "prompt: q"]


@pytest.mark.asyncio
async def test_wildcard_event_handler_receives_all_events():
    """on_session_event(WILDCARD_EVENT) registers a catch-all — every session/event frame is
    dispatched, regardless of name."""
    session = DshSession(session_id="s1", client=_DummyClient())
    seen: list[str] = []

    async def on_any(event: SessionEvent) -> None:
        seen.append(event.meta.type)

    session.on_session_event(WILDCARD_EVENT, on_any)
    async with session:
        session.accept_session_event(_usage_event(5, 0))
        session.accept_session_event(_request_header_event("prompt: p"))
        await _drain(session)

    assert seen == ["assistant/message", "request/header"]


@pytest.mark.asyncio
async def test_wildcard_coexists_with_exact_handlers():
    """The catch-all coexists with exact-name handlers: both consumption paths receive the same
    event, without disturbing each other."""
    session = DshSession(session_id="s1", client=_DummyClient())
    wildcard_seen: list[str] = []
    typed_seen: list[int] = []

    async def on_any(event: SessionEvent) -> None:
        wildcard_seen.append(event.meta.type)

    async def on_assistant(event: AssistantMessageEvent) -> None:
        typed_seen.append(event.usage.inputTokens)

    session.on_session_event(WILDCARD_EVENT, on_any)
    session.on_session_event_model(AssistantMessageEvent, on_assistant)
    async with session:
        session.accept_session_event(_usage_event(7, 0))
        await _drain(session)

    assert wildcard_seen == ["assistant/message"]
    assert typed_seen == [7]


@pytest.mark.asyncio
async def test_unknown_event_type_safely_ignored():
    """A session/event frame with an unregistered name is ignored silently and does not break the
    consume loop."""
    session = DshSession(session_id="s1", client=_DummyClient())
    got = asyncio.Event()
    seen: list[int] = []

    async def on_assistant(event: AssistantMessageEvent) -> None:
        seen.append(event.usage.inputTokens)
        got.set()

    session.on_session_event_model(AssistantMessageEvent, on_assistant)
    async with session:
        turn = TurnStart(turn=1)
        turn.meta.type = turn.event_type()
        session.accept_session_event(wire.model_to_event(turn))
        session.accept_session_event(_usage_event(5, 0))
        await asyncio.wait_for(got.wait(), 1)

    assert seen == [5]


@pytest.mark.asyncio
async def test_instruction_pulls_plugin_route():
    client = _RpcClient(
        plugin_values={
            "/moss-api/ghost/dolores/session/instruction": {"instruction": "prompt: full"},
        },
    )
    session = DshSession(session_id="s1", client=client)
    async with session:
        assert await session.instruction() == "prompt: full"
    assert client.plugin_calls == [
        ("/moss-api/ghost/dolores/session/instruction", {"sessionId": "s1"}),
    ]


@pytest.mark.asyncio
async def test_instruction_returns_none_when_plugin_has_no_instruction():
    client = _RpcClient(plugin_values={})
    session = DshSession(session_id="s1", client=client)
    async with session:
        assert await session.instruction() is None


@pytest.mark.asyncio
async def test_surface_messages_pulls_plugin_route():
    raw_message = {"id": "m1", "role": "user", "content": [{"type": "text", "text": "hi"}]}
    client = _RpcClient(
        plugin_values={
            "/moss-api/ghost/dolores/session/surface": {"messages": [raw_message]},
        },
    )
    session = DshSession(session_id="s1", client=client)
    async with session:
        messages = await session.surface_messages()
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].content[0].text == "hi"
    assert client.plugin_calls == [
        ("/moss-api/ghost/dolores/session/surface", {"sessionId": "s1"}),
    ]


@pytest.mark.asyncio
async def test_model_selection_pulls_and_caches():
    catalog = sessions.ModelCatalog(
        default=sessions.ModelSelection(provider="deepseek", model="v4", reasoningEffort="high"),
        routableProviders=["deepseek"],
    )
    client = _RpcClient(model_catalog=catalog)
    session = DshSession(session_id="s1", client=client)
    async with session:
        sel = await session.model_selection()
        assert (sel.provider, sel.model, sel.reasoningEffort) == ("deepseek", "v4", "high")
        assert await session.routable() is True
        # A cache hit: the second call sends no RPC.
        await session.model_selection()
        await session.routable()
        assert client.calls.count("session/modelCatalog") == 1


@pytest.mark.asyncio
async def test_model_selection_force_repulls():
    client = _RpcClient(
        model_catalog=sessions.ModelCatalog(
            default=sessions.ModelSelection(provider="a", model="m1"),
            routableProviders=["a"],
        ),
    )
    session = DshSession(session_id="s1", client=client)
    async with session:
        await session.model_selection()
        client._model_catalog = sessions.ModelCatalog(
            default=sessions.ModelSelection(provider="b", model="m2"),
            routableProviders=["b"],
        )
        sel = await session.model_selection(force=True)
        assert sel.model == "m2"
        assert client.calls.count("session/modelCatalog") == 2


@pytest.mark.asyncio
async def test_cwd_and_preset_mirror_session_added():
    session = DshSession(session_id="s1", client=_DummyClient())
    async with session:
        session.accept_host_event("api-session/added", [_session_added_summary("/tmp/proj", "minimal")])
        await _drain(session)
        assert await session.cwd() == "/tmp/proj"
        assert await session.agent_preset() == "minimal"


@pytest.mark.asyncio
async def test_cwd_force_pull_session_list():
    list_value = sessions.SessionListValue(
        items=[sessions.SessionSummary(sessionId="s1", cwd="/tmp/x")],
    )
    client = _RpcClient(session_list_value=list_value)
    session = DshSession(session_id="s1", client=client)
    async with session:
        assert await session.cwd(force=True) == "/tmp/x"
        assert client.calls.count("session/list") == 1


@pytest.mark.asyncio
async def test_snapshot_sets_preset_cwd_and_cursor():
    """The follow snapshot's header feeds cwd/agentPreset, and its cursor serves history() as
    throughSeq."""
    client = _RpcClient()
    session = DshSession(session_id="s1", client=client)
    async with session:
        session.accept_follow_snapshot({"cwd": "/x", "agentPreset": "standard"}, 25)
        assert await session.agent_preset() == "standard"
        assert await session.cwd() == "/x"
        events = await session.history(max_messages=3)
        assert events == []
        assert client.page_params[0].throughSeq == 25
        assert client.page_params[0].address.sessionId == "s1"
        assert client.page_params[0].maxMessages == 3


@pytest.mark.asyncio
async def test_history_requires_cursor():
    client = _RpcClient()
    session = DshSession(session_id="s1", client=client)
    async with session:
        with pytest.raises(RuntimeError):
            await session.history()


# ---- one turn (run) and the standard interruption (cancel) ---- #


@pytest.mark.asyncio
async def test_run_returns_single_turn_result():
    """run() blocks until this turn's turn/end and returns final_response + finish_reason + the
    span's events."""
    client = _RpcClient()
    session = DshSession(session_id="s1", client=client)
    async with session:
        task = asyncio.create_task(session.run("hi"))
        await asyncio.sleep(0)  # let run() hang its collector and get into its wait

        session.accept_session_event(_turn_start_event(1))
        session.accept_session_event(_assistant_message_event("hello"))
        session.accept_session_event(_turn_end_event(1, "completed"))

        result = await asyncio.wait_for(task, 1)

    assert result.session_id == "s1"
    assert result.final_response == "hello"
    assert result.finish_reason == "completed"
    # The span's events are this turn's turn/start..turn/end (both ends included).
    assert [e.meta.type for e in result.events] == ["turn/start", "assistant/message", "turn/end"]
    # A str input is wrapped into a single text block and sent to session.prompt.
    assert len(client.prompt_params) == 1
    assert client.prompt_params[0].content[0].text == "hi"


@pytest.mark.asyncio
async def test_run_second_turn_is_isolated():
    """Two turns in a row: the second result reflects only the second turn, and the collector and
    the in-flight gate were released when the first run ended."""
    client = _RpcClient()
    session = DshSession(session_id="s1", client=client)
    async with session:
        first = asyncio.create_task(session.run("q1"))
        await asyncio.sleep(0)
        session.accept_session_event(_turn_start_event(1))
        session.accept_session_event(_assistant_message_event("a1", turn=1))
        session.accept_session_event(_turn_end_event(1, "completed"))
        assert (await asyncio.wait_for(first, 1)).final_response == "a1"

        second = asyncio.create_task(session.run("q2"))
        await asyncio.sleep(0)
        session.accept_session_event(_turn_start_event(2))
        session.accept_session_event(_assistant_message_event("a2", turn=2))
        session.accept_session_event(_turn_end_event(2, "completed"))
        result = await asyncio.wait_for(second, 1)

    assert result.final_response == "a2"
    assert [e.meta.type for e in result.events] == ["turn/start", "assistant/message", "turn/end"]


@pytest.mark.asyncio
async def test_run_settles_on_cancel():
    """cancel() interrupts the running turn → the pending run settles on turn/end, and its reason
    reflects the interruption."""
    client = _RpcClient()
    session = DshSession(session_id="s1", client=client)
    async with session:
        task = asyncio.create_task(session.run("hi"))
        await asyncio.sleep(0)
        session.accept_session_event(_turn_start_event(1))

        await session.cancel()
        session.accept_session_event(_turn_end_event(1, "interrupted"))

        result = await asyncio.wait_for(task, 1)

    assert result.finish_reason == "interrupted"
    assert "session/cancel" in client.calls


@pytest.mark.asyncio
async def test_run_rejects_concurrent_run():
    """A session allows one run in flight (matching ACP's one in-flight request)."""
    client = _RpcClient()
    session = DshSession(session_id="s1", client=client)
    async with session:
        task = asyncio.create_task(session.run("hi"))
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError):
            await session.run("again")

        # Close the first turn out, so nothing is left hanging.
        session.accept_session_event(_turn_start_event(1))
        session.accept_session_event(_turn_end_event(1, "completed"))
        await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_cancel_calls_rpc_and_returns_value():
    client = _RpcClient()
    session = DshSession(session_id="s1", client=client)
    async with session:
        value = await session.cancel()
    assert value.accepted is True
    assert client.calls == ["session/cancel"]
