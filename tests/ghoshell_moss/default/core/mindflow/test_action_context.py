"""Action context — thinking 创建 articulator 时定义的上下文, 必须原样到达 action.

这条契约是 task 级上下文的入口: ego 在 tool call 上定义一个 dict, thinking 交给
articulator, action 持有快照, 之后 shell 复制进每个 command task.
"""

import pytest

from ghoshell_moss.core.blueprint.mindflow import Impulse, Priority
from ghoshell_moss.core.blueprint.moment import BaseMomentsObserver
from ghoshell_moss.core.helpers import ThreadSafeEvent
from ghoshell_moss.core.mindflow import BaseAttention, BaseThinking


def _thinking(put_action):
    attention = BaseAttention(impulse=Impulse(
        source="test",
        priority=Priority.NOTICE,
        thinking_effort="low",
        strength=100,
    ))
    return BaseThinking(
        attention=attention,
        observer=BaseMomentsObserver(max_size=10),
        put_action=put_action,
        mindflow_stop_event=ThreadSafeEvent(),
    )


@pytest.mark.asyncio
async def test_articulator_context_reaches_the_action():
    actions = []
    thinking = _thinking(actions.append)
    context = {"session_id": "s1", "turn": 2, "step": 7}

    articulator = thinking.articulator(context=context)

    assert articulator.context == context
    assert len(actions) == 1
    assert actions[0].context == context


@pytest.mark.asyncio
async def test_articulator_context_is_a_snapshot():
    actions = []
    thinking = _thinking(actions.append)
    context = {"session_id": "s1", "turn": 2, "step": 7}

    thinking.articulator(context=context)
    context["step"] = 99

    assert actions[0].context["step"] == 7


@pytest.mark.asyncio
async def test_articulator_without_context_gets_an_empty_dict():
    actions = []
    thinking = _thinking(actions.append)

    articulator = thinking.articulator()

    assert articulator.context == {}
    assert actions[0].context == {}
