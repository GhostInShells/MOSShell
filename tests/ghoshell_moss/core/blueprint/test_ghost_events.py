"""The typed ghost-event protocol (``ghost_events.py``).

The wire shape is ``GhostEvent(event, content, payload)``; typed models hold payload
fields only, and building the wire event is explicit (``content`` is passed in) so a
future envelope (uid, ...) has one place to land. These tests pin: the round trip,
the content field's special place in ``GhostContext``, and the constants / model
names staying in step.
"""

from ghoshell_moss.core.blueprint.ghost import GhostEvent
from ghoshell_moss.core.blueprint.ghost_events import (
    GHOST_EVENT_MODELS,
    GhostContentDelta,
    GhostContext,
    GhostEventModel,
    GhostIdle,
    GhostOutput,
    GhostReasoningDelta,
    GhostThinking,
    GhostToolCall,
    GhostWait,
    ghost_event_model,
    parse_ghost_event,
)
from ghoshell_moss.types.topics.ghost import (
    GHOST_CONTENT_DELTA,
    GHOST_CONTEXT,
    GHOST_IDLE,
    GHOST_OUTPUT,
    GHOST_REASONING_DELTA,
    GHOST_THINKING,
    GHOST_TOOL_CALL,
    GHOST_WAIT,
    GhostEventTopic,
)


_SAMPLES = [
    (GhostThinking(), "ghost/lifecycle/thinking", "thinking", {}),
    (GhostIdle(), "ghost/lifecycle/idle", "idle", {}),
    (GhostOutput(text="hello"), "ghost/output", "hello", {"text": "hello"}),
    (GhostWait(expect="waiting", timeout=10.0, prepared=True), "ghost/wait", "waiting",
     {"expect": "waiting", "timeout": 10.0, "prepared": True}),
    (GhostReasoningDelta(text="hmm"), "ghost/reasoning/delta", "hmm", {"text": "hmm"}),
    (GhostContentDelta(text="hi"), "ghost/content/delta", "hi", {"text": "hi"}),
    (GhostToolCall(name="bash", description="run tests", protocol="dsh/tool/call",
                   raw={"toolName": "bash"}), "ghost/tool/call",
     "bash: run tests", {"name": "bash", "description": "run tests",
                         "protocol": "dsh/tool/call", "raw": {"toolName": "bash"}}),
]


def test_models_are_abstract_and_payload_only():
    assert issubclass(GhostEventModel, GhostEventModel.__mro__[1])  # BaseModel
    with pytest_raises(Exception):
        GhostEventModel()
    # base / most models carry no content field: to_ghost_event(content=...) is explicit.
    for model in (GhostThinking, GhostIdle, GhostOutput, GhostWait,
                  GhostReasoningDelta, GhostContentDelta, GhostToolCall):
        assert "content" not in model.model_fields, model


def pytest_raises(exc_type):
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"expected {exc_type}")
            return issubclass(et, exc_type)
    return _Ctx()


def test_wire_round_trip_for_every_general_event():
    for model, name, content, payload in _SAMPLES:
        event = model.to_ghost_event(content=content)
        assert isinstance(event, GhostEvent)
        assert event.event == name
        assert event.content == content
        assert event.payload == payload
        assert ghost_event_model(name) is type(model)
        parsed = parse_ghost_event(event)
        assert parsed == model


def test_topic_identity_keeps_the_wire_shape():
    event = GhostOutput(text="hello").to_ghost_event(content="hello")
    topic = GhostOutput(text="hello").to_ghost_event_topic(content="hello")
    assert isinstance(topic, GhostEventTopic)
    assert topic.event == event.event and topic.content == event.content
    assert topic.payload == event.payload


def test_ghost_context_content_is_a_field_and_rides_the_wire():
    ctx = GhostContext(
        content="Context 61% (365k / 600k) · ...",
        window=600_000, used=365_000, percent=60.8,
        cache_read=312_000, cache_write=12_000, output=2_100,
        compact_at=600_000, soon=False,
    )
    assert ctx.model_dump()["content"] == ctx.content  # plain string field, not a method
    event = ctx.to_ghost_event()
    assert event.event == GHOST_CONTEXT
    assert event.content == ctx.content
    assert "content" not in event.payload
    assert event.payload["window"] == 600_000
    assert event.payload["percent"] == 60.8
    assert event.payload["soon"] is False
    assert GhostContext.from_ghost_event(event) == ctx


def test_ghost_context_content_can_be_overridden_at_wire_time():
    ctx = GhostContext(content="old", window=100)
    assert ctx.to_ghost_event(content="override").content == "override"


def test_constant_names_match_their_models():
    assert GHOST_THINKING == GhostThinking.event_name()
    assert GHOST_IDLE == GhostIdle.event_name()
    assert GHOST_OUTPUT == GhostOutput.event_name()
    assert GHOST_WAIT == GhostWait.event_name()
    assert GHOST_REASONING_DELTA == GhostReasoningDelta.event_name()
    assert GHOST_CONTENT_DELTA == GhostContentDelta.event_name()
    assert GHOST_TOOL_CALL == GhostToolCall.event_name()
    assert GHOST_CONTEXT == GhostContext.event_name()
    assert {m.event_name() for m in GHOST_EVENT_MODELS} == {
        GHOST_THINKING, GHOST_IDLE, GHOST_OUTPUT, GHOST_WAIT,
        GHOST_REASONING_DELTA, GHOST_CONTENT_DELTA, GHOST_TOOL_CALL, GHOST_CONTEXT,
    }


def test_custom_event_parses_to_none():
    assert parse_ghost_event(GhostEvent(event="my/custom", payload={"x": 1})) is None
