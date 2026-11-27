"""BaseAction / BaseArticulator 单测.

聚焦 ghost_runtime 装线消费的 Action 契约:

  _run_action                -> async with action / wait_ready() / is_aborted()
  _run_interpreter_with_action -> action.logos() / replaned / set_compiled() / wait_until_done()

本文件只装线 _action.py, 不依赖 _think.py —— 生产构建 (think 侧) 与调度 (runtime 侧)
解耦, 这里单测的是 runtime 侧消费的 Action 行为.
"""
import asyncio

import janus
import pytest

from ghoshell_moss.core.blueprint.mindflow import Impulse, Priority
from ghoshell_moss.core.blueprint.moment import BaseMomentsObserver, Moment
from ghoshell_moss.core.helpers import ThreadSafeEvent
from ghoshell_moss.core.mindflow import BaseAttention
from ghoshell_moss.core.mindflow._action import (
    BaseAction,
    BaseArticulator,
)


def _make_action(
        *,
        replaned: bool = False,
        attention=None,
        moments=None,
        thinking_stop_event=None,
        context=None,
):
    """构造一个 BaseAction, 返回 (action, 注入的协作事件)."""
    attention = attention or BaseAttention(impulse=Impulse(source='test', priority=Priority.NOTICE))
    moments = moments or BaseMomentsObserver(max_size=10)
    logos_queue = janus.Queue()
    compiled_event = ThreadSafeEvent()
    observed_event = ThreadSafeEvent()
    action_stop_event = ThreadSafeEvent()
    mindflow_stop_event = ThreadSafeEvent()
    action = BaseAction(
        attention=attention,
        moments=moments,
        replaned=replaned,
        logos_queue=logos_queue,
        compiled_event=compiled_event,
        observed_event=observed_event,
        action_stop_event=action_stop_event,
        mindflow_stop_event=mindflow_stop_event,
        thinking_stop_event=thinking_stop_event,
        context=context,
    )
    events = {
        'logos_queue': logos_queue,
        'compiled_event': compiled_event,
        'observed_event': observed_event,
        'action_stop_event': action_stop_event,
        'mindflow_stop_event': mindflow_stop_event,
    }
    return action, events


# -- BaseAction: 静态契约 (ghost_runtime 读取的结构) ---------------------------------

@pytest.mark.asyncio
async def test_replaned_reflects_configured_value():
    """replaned 决定 interpreter kind (clear vs append), 必须忠实返回配置值."""
    replan, _ = _make_action(replaned=True)
    append, _ = _make_action(replaned=False)
    assert replan.replaned is True
    assert append.replaned is False


@pytest.mark.asyncio
async def test_attention_property_returns_injected_attention():
    """action 持有 attention, 供 runtime 观察/转发."""
    attention = BaseAttention(impulse=Impulse(source='test', priority=Priority.NOTICE))
    action, _ = _make_action(attention=attention)
    assert action.attention is attention


@pytest.mark.asyncio
async def test_action_context_defaults_to_empty():
    """没有上下文时, action 暴露空 dict — runtime 不需要判 None."""
    action, _ = _make_action()
    assert action.context == {}


@pytest.mark.asyncio
async def test_action_context_is_a_snapshot():
    """action 持有创建时的上下文快照, 调用方后续修改原 dict 不影响它."""
    context = {"session_id": "s1", "turn": 3, "step": 2}
    action, _ = _make_action(context=context)
    assert action.context == context
    context["turn"] = 99
    assert action.context["turn"] == 3


@pytest.mark.asyncio
async def test_is_running_gated_by_lifecycle():
    """is_running 只在进入后、未停止、未 abort 时成立 — 合同: 运行中才消费 logos."""
    action, _ = _make_action()
    assert action.is_running() is False
    async with action:
        assert action.is_running() is True
        action.attention.abort('preempted')
        await action.wait_ready()
        assert action.is_running() is False


# -- BaseAction.wait_ready: 装线顺序 wait_ready() -> logos() ------------------------

@pytest.mark.asyncio
async def test_wait_ready_returns_after_first_meaningful_delta():
    """等第一个有语义的帧: 前导空 delta 被缓冲, 有意义 delta 到场即返回, logos 一次性吐出."""
    action, ev = _make_action()
    async with action:
        ev['logos_queue'].sync_q.put_nowait('')
        ev['logos_queue'].sync_q.put_nowait('hello ')
        ev['logos_queue'].sync_q.put_nowait('world')
        ev['logos_queue'].sync_q.put_nowait(None)
        await asyncio.wait_for(action.wait_ready(), 2.0)
        got = [delta async for delta in action.logos()]
    assert got == ['hello ', 'world']


@pytest.mark.asyncio
async def test_wait_ready_empty_stream_returns_without_yield():
    """空流 (safemode 否决路径 articulator 一个 delta 都不发): wait_ready 返回, logos 零 yield, 不挂死."""
    action, ev = _make_action()
    async with action:
        ev['logos_queue'].sync_q.put_nowait(None)
        await asyncio.wait_for(action.wait_ready(), 2.0)
        got = [delta async for delta in action.logos()]
    assert got == []


@pytest.mark.asyncio
async def test_wait_ready_returns_on_abort():
    """abort 触发时 wait_ready 返回 (不抛), 由调用方 is_aborted() 判别干净退出."""
    action, _ = _make_action()
    async with action:
        action.attention.abort('preempted')
        await asyncio.wait_for(action.wait_ready(), 2.0)
        assert action.is_aborted() is True


# -- BaseAction.logos: 流式消费 + executed_logos 落迹 ---------------------------------

@pytest.mark.asyncio
async def test_logos_streams_and_records_executed_logos():
    """logos() 逐一吐出 delta, 并把 executed logos 落到 moments (经观察帧读取, 公共字段)."""
    moments = BaseMomentsObserver(max_size=10)
    action, ev = _make_action(moments=moments)
    async with action:
        ev['logos_queue'].sync_q.put_nowait('abc')
        ev['logos_queue'].sync_q.put_nowait('def')
        ev['logos_queue'].sync_q.put_nowait(None)
        await asyncio.wait_for(action.wait_ready(), 2.0)
        got = [delta async for delta in action.logos()]
    assert got == ['abc', 'def']
    # executed_logos 是 Echoes 公共字段, 通过 observe 一帧读取 — 不捅私有成员.
    assert moments.observe().previous.executed_logos == 'abcdef'


@pytest.mark.asyncio
async def test_logos_buffers_leading_empty_deltas_until_meaningful():
    """无 wait_ready 直接消费 logos: 前导空/空白 delta 被缓冲, 只在首个有意义处合并吐出一次.

    缓冲保留原始空白 (忠实还原模型输出), 仅避免把空 delta 单独吐出去污染执行.
    """
    action, ev = _make_action()
    async with action:
        ev['logos_queue'].sync_q.put_nowait('')
        ev['logos_queue'].sync_q.put_nowait('   ')
        ev['logos_queue'].sync_q.put_nowait('real')
        ev['logos_queue'].sync_q.put_nowait(None)
        got = [delta async for delta in action.logos()]
    assert got == ['   real']


# -- BaseAction: 编译 / 生命周期 / abort --------------------------------------------

@pytest.mark.asyncio
async def test_set_compiled_signals_compiled_event():
    """set_compiled() 置位编译事件 — interpreter 编译完成通知, Think 得以继续."""
    action, ev = _make_action()
    async with action:
        assert ev['compiled_event'].is_set() is False
        action.set_compiled()
        assert ev['compiled_event'].is_set() is True


@pytest.mark.asyncio
async def test_abort_sets_is_aborted_and_abort_reason():
    """abort(reason) 通过 attention 传播 + 关闭 queue; abort_reason 可回溯."""
    action, _ = _make_action()
    async with action:
        action.abort('preempted')
        assert action.is_aborted() is True
        assert action.abort_reason() == 'preempted'


@pytest.mark.asyncio
async def test_thinking_stop_event_propagates_to_action_lifecycle():
    """thinking 退出 (stop_event 置位) 时, action 的 lifecycle 判断反映为 aborted / not running.

    action 持有的是 thinking 的 stop_event (事件信号, 非 thinking 对象), 用于
    thinking → action 的传播: thinking 先退出而 attention 尚未 abort 时, action
    必须感知到 thinking 已停止, 否则会在 action loop 里继续消费失效 thinking 的 logos.
    """
    thinking_stop_event = ThreadSafeEvent()
    action, _ = _make_action(thinking_stop_event=thinking_stop_event)
    async with action:
        assert action.is_aborted() is False
        assert action.is_running() is True
        thinking_stop_event.set()
        assert action.is_aborted() is True
        assert action.is_running() is False


@pytest.mark.asyncio
async def test_wait_until_done_awaits_pending_future():
    """wait_until_done 等待挂起的 future 完成再返回 (签名应为 append 而非 extend)."""
    action, _ = _make_action()
    async with action:
        fut = asyncio.Future()
        asyncio.get_running_loop().call_later(0.05, fut.set_result, 1)
        await asyncio.wait_for(action.wait_until_done(fut), 2.0)
        assert fut.done() is True


@pytest.mark.asyncio
async def test_wait_until_done_cancels_pending_futures_on_abort():
    """abort 时 wait_until_done 取消挂起的 future, 自身不抛 CancelledError."""
    action, _ = _make_action()
    async with action:
        fut = asyncio.Future()
        action.attention.abort('preempted')
        await asyncio.wait_for(action.wait_until_done(fut), 2.0)
        assert fut.cancelled() is True


# -- BaseArticulator: 生产者侧 (send -> 同一 queue -> action 消费) ---------------------

@pytest.mark.asyncio
async def test_articulator_send_nowait_streams_to_action_and_accumulates_moment():
    """send_nowait 入队给 action, 并把 logos 累积到 moment.logos."""
    action, ev = _make_action()
    moment = Moment()
    articulator = BaseArticulator(
        moment=moment,
        logos_queue=ev['logos_queue'],
        compiled_event=ev['compiled_event'],
        observed_event=ev['observed_event'],
        action_stop_event=ev['action_stop_event'],
        action=action,
    )
    async with action:
        articulator.send_nowait('hello')
        articulator.send_nowait('world')
        ev['logos_queue'].sync_q.put_nowait(None)
        await asyncio.wait_for(action.wait_ready(), 2.0)
        got = [delta async for delta in action.logos()]
    assert got == ['hello', 'world']
    assert moment.logos == 'helloworld'


@pytest.mark.asyncio
async def test_articulator_send_streams_to_action_and_accumulates_moment():
    """send (背压) 同样入队给 action 并累积 moment.logos."""
    action, ev = _make_action()
    moment = Moment()
    articulator = BaseArticulator(
        moment=moment,
        logos_queue=ev['logos_queue'],
        compiled_event=ev['compiled_event'],
        observed_event=ev['observed_event'],
        action_stop_event=ev['action_stop_event'],
        action=action,
    )
    async with action:
        await articulator.send('foo')
        await articulator.send('bar')
        ev['logos_queue'].sync_q.put_nowait(None)
        await asyncio.wait_for(action.wait_ready(), 2.0)
        got = [delta async for delta in action.logos()]
    assert got == ['foo', 'bar']
    assert moment.logos == 'foobar'


@pytest.mark.asyncio
async def test_articulator_wait_compiled_unblocks_when_compiled():
    """wait_compiled() 提交后阻塞, 直到 compiled_event 就绪 — interpreter 编译完成语义."""
    action, ev = _make_action()
    articulator = BaseArticulator(
        moment=Moment(),
        logos_queue=ev['logos_queue'],
        compiled_event=ev['compiled_event'],
        observed_event=ev['observed_event'],
        action_stop_event=ev['action_stop_event'],
        action=action,
    )
    task = asyncio.create_task(asyncio.wait_for(articulator.wait_compiled(), 2.0))
    await asyncio.sleep(0)
    assert task.done() is False
    ev['compiled_event'].set()
    await asyncio.wait_for(task, 2.0)


# -- observed 生命周期节点: 需观测 task 全部执行完 -------------------------------------

@pytest.mark.asyncio
async def test_set_observed_done_unblocks_wait_observed_done():
    """set_observed_done() 后 wait_observed_done() 解除阻塞 — 需观测 task 完成通知."""
    action, _ = _make_action()
    async with action:
        task = asyncio.create_task(asyncio.wait_for(action.wait_observed_done(), 2.0))
        await asyncio.sleep(0)
        assert task.done() is False
        action.set_observed_done()
        await asyncio.wait_for(task, 2.0)


@pytest.mark.asyncio
async def test_wait_observed_done_raises_interpret_error():
    """编译出错时, wait_observed_done() 抛 InterpretError — 错误必须传播给等待方."""
    from ghoshell_moss.core.concepts.errors import InterpretError

    action, _ = _make_action()
    async with action:
        action.set_interpret_error(ValueError('bad ctml'))
        action.set_observed_done()
        with pytest.raises(InterpretError):
            await asyncio.wait_for(action.wait_observed_done(), 2.0)


@pytest.mark.asyncio
async def test_articulator_wait_observed_unblocks_when_action_observed_done():
    """Articulator.wait_observed() 与 Action.set_observed_done() 共享同一事件 —
    action 侧标记 observed 完成后, articulator 侧等待必须解除阻塞."""
    action, ev = _make_action()
    articulator = BaseArticulator(
        moment=Moment(),
        logos_queue=ev['logos_queue'],
        compiled_event=ev['compiled_event'],
        observed_event=ev['observed_event'],
        action_stop_event=ev['action_stop_event'],
        action=action,
    )
    async with action:
        task = asyncio.create_task(asyncio.wait_for(articulator.wait_observed(), 2.0))
        await asyncio.sleep(0)
        assert task.done() is False
        # 只 compiled 不够 — observed 是 compiled 之后的独立节点.
        action.set_compiled()
        await asyncio.sleep(0)
        assert task.done() is False
        action.set_observed_done()
        await asyncio.wait_for(task, 2.0)


@pytest.mark.asyncio
async def test_action_stop_unblocks_compiled_and_observed_waiters():
    """action 退出 (stop) 时必须释放 compiled / observed 等待者, 不留永久挂起."""
    action, ev = _make_action()
    articulator = BaseArticulator(
        moment=Moment(),
        logos_queue=ev['logos_queue'],
        compiled_event=ev['compiled_event'],
        observed_event=ev['observed_event'],
        action_stop_event=ev['action_stop_event'],
        action=action,
    )
    async with action:
        compiled = asyncio.create_task(asyncio.wait_for(articulator.wait_compiled(), 2.0))
        observed = asyncio.create_task(asyncio.wait_for(articulator.wait_observed(), 2.0))
        await asyncio.sleep(0)
        assert compiled.done() is False
        assert observed.done() is False
    # __aexit__ -> stop() 置位两个事件.
    await asyncio.wait_for(compiled, 2.0)
    await asyncio.wait_for(observed, 2.0)


# -- 防御: abort / 编译错误路径必须释放 observed 等待者 --------------------------------

@pytest.mark.asyncio
async def test_abort_releases_observed_waiter():
    """abort() 后 wait_observed_done() 必须返回, 不能挂到 stop() 才释放.

    abort 是"这个 action 被抢占/掐掉, 不会再有 observe" —— 等待方要被唤醒 (由 is_aborted()
    判别干净退出), 而不是永久挂起等下一个人调 stop().
    """
    action, _ = _make_action()
    async with action:
        task = asyncio.create_task(asyncio.wait_for(action.wait_observed_done(), 2.0))
        await asyncio.sleep(0)
        assert task.done() is False
        action.abort('preempted')
        await asyncio.wait_for(task, 2.0)


@pytest.mark.asyncio
async def test_abort_releases_articulator_wait_observed():
    """同样地, articulator.wait_observed() 在 action abort 后必须解除阻塞."""
    action, ev = _make_action()
    articulator = BaseArticulator(
        moment=Moment(),
        logos_queue=ev['logos_queue'],
        compiled_event=ev['compiled_event'],
        observed_event=ev['observed_event'],
        action_stop_event=ev['action_stop_event'],
        action=action,
    )
    async with action:
        task = asyncio.create_task(asyncio.wait_for(articulator.wait_observed(), 2.0))
        await asyncio.sleep(0)
        assert task.done() is False
        action.abort('preempted')
        await asyncio.wait_for(task, 2.0)


@pytest.mark.asyncio
async def test_interpret_error_releases_observed_waiter():
    """编译错误后 wait_observed_done() 必须抛 InterpretError, 不是挂死.

    编译失败的 action 若让 wait_observed_done() 一直等, 等待方永远拿不到错误. 错误一旦
    成立, observe 节点就必须以"失败"结算 (抛异常), 而非"未完成".
    """
    from ghoshell_moss.core.concepts.errors import InterpretError

    action, _ = _make_action()
    async with action:
        action.set_interpret_error(ValueError('bad ctml'))
        with pytest.raises(InterpretError):
            await asyncio.wait_for(action.wait_observed_done(), 2.0)


# -- 防御: 队列关闭时 send 的异常转换 ------------------------------------------------

@pytest.mark.asyncio
async def test_send_after_queue_shutdown_raises_action_exited():
    """async send 在队列关闭时同样必须转成 ActionExitedException."""
    from ghoshell_moss.core.blueprint.mindflow import ActionExitedException

    action, ev = _make_action()
    articulator = BaseArticulator(
        moment=Moment(),
        logos_queue=ev['logos_queue'],
        compiled_event=ev['compiled_event'],
        observed_event=ev['observed_event'],
        action_stop_event=ev['action_stop_event'],
        action=action,
    )
    async with action:
        ev['logos_queue'].shutdown(immediate=True)
        with pytest.raises(ActionExitedException):
            await articulator.send('hello')


@pytest.mark.asyncio
async def test_send_nowait_after_queue_shutdown_raises_action_exited_via_articulator():
    """经 articulator.send_nowait 验证 sync 侧关闭的异常转换 (真实调用面)."""
    from ghoshell_moss.core.blueprint.mindflow import ActionExitedException

    action, ev = _make_action()
    articulator = BaseArticulator(
        moment=Moment(),
        logos_queue=ev['logos_queue'],
        compiled_event=ev['compiled_event'],
        observed_event=ev['observed_event'],
        action_stop_event=ev['action_stop_event'],
        action=action,
    )
    async with action:
        ev['logos_queue'].shutdown(immediate=True)
        with pytest.raises(ActionExitedException):
            articulator.send_nowait('hello')


# -- 防御: is_running 反映 abort -----------------------------------------------------

@pytest.mark.asyncio
async def test_is_running_false_after_abort():
    """abort() 之后 is_running() 必须为 False — abort 就是"不再运行".

    is_running 现在不看 _action_stop_event, abort 后仍可能返回 True, 调用方会继续消费.
    """
    action, _ = _make_action()
    async with action:
        assert action.is_running() is True
        action.abort('preempted')
        assert action.is_running() is False


# -- 退出传导与收线 (与 BaseThinking 对称) -------------------------------------------

@pytest.mark.asyncio
async def test_attention_abort_reaches_wait_abort():
    """attention 退出必须能让这一帧的 wait_abort 返回 (logos 循环就停在这个 await 上)."""
    action, _ = _make_action()
    async with action:
        action.attention.abort('interrupted')
        await asyncio.wait_for(action.wait_abort(), 0.5)
        assert action.is_aborted()


@pytest.mark.asyncio
async def test_stop_after_abort_still_releases_waiting_futures():
    """停止位 != 收线: abort 已置位后, stop() 仍要释放等待中的 future.

    停止位可能由 abort 回调**同步**置位 (不再经过任何 task), 所以 stop() 不能因为
    "事件已置位" 就早退 —— 否则等待中的 future 永远没人取消.
    """
    action, _ = _make_action()
    async with action:
        never = asyncio.get_running_loop().create_future()
        waiter = asyncio.ensure_future(action.wait_until_done(never))
        await asyncio.sleep(0)
        assert not waiter.done()

        action.abort('interrupted')
        await action.stop()

        await asyncio.wait_for(waiter, 0.5)
        assert never.cancelled()
