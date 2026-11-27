"""DoloresActionContext — the typed snapshot the ego attaches to one action."""

from ghoshell_moss.ghosts.dolores.action_context import (
    DOLORES_ACTION_CONTEXT_KEY,
    read_action_context,
)


def _task_context(**overrides) -> dict:
    value = {
        "session_id": "s1",
        "turn": 2,
        "step": 3,
        "seq": 17,
        "call_id": "c1",
    }
    value.update(overrides)
    return {DOLORES_ACTION_CONTEXT_KEY: value}


def test_reads_the_action_snapshot():
    assert read_action_context(_task_context()) == {
        "session_id": "s1",
        "turn": 2,
        "step": 3,
        "seq": 17,
        "call_id": "c1",
    }


def test_absent_context_returns_none():
    assert read_action_context({}) is None
    assert read_action_context({"interpreter_id": "i1"}) is None


def test_malformed_context_returns_none():
    assert read_action_context(_task_context(session_id="")) is None
    assert read_action_context(_task_context(turn="2")) is None
    assert read_action_context(_task_context(step=-1)) is None
    assert read_action_context(_task_context(seq=None)) is None
    assert read_action_context(_task_context(call_id="")) is None
