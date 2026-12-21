"""ListenerController — 判停逻辑契约行为.

验证三种聆听礼仪表面: once 拿 clause 立刻 commit; always 命中关键字立刻 commit /
静默 silence commit / 活动信号 (partial) reset 等待不 commit.
"""
import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from ghoshell_moss.contracts.asr import ASRInfo, RecognitionClause, RecognitionEvent, RecognitionPhase, RecognitionSegment, RecognitionWord
from ghoshell_moss.contracts.audio import AudioChunk, AudioFrameMeta
from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.mindflow.knock_nucleus import KnockSignalMeta
from ghoshell_moss.core.mindflow.listener_nucleus import ListenerSignal
from ghoshell_moss.host.listener.controller import ListenerController
from ghoshell_moss.host.listener.etiquette import always, duplex, knock


class _MockState:
    def __init__(self):
        self.event_creating = []
        self.segment = []
        self.result = []
        self.committed = 0
        self.entered = asyncio.Event()
        self.exited = False

    def on_event_creating(self, cb):
        self.event_creating.append(cb)

    def on_recognition_segment(self, cb):
        self.segment.append(cb)

    def on_recognition_result(self, cb):
        self.result.append(cb)

    def commit(self):
        self.committed += 1

    async def __aenter__(self):
        self.entered.set()
        return self

    async def __aexit__(self, *args):
        self.exited = True


class _MockListener:
    def __init__(self):
        self.state = None
        self.listened = asyncio.Event()
        self.result_observers = []
        self.segment_observers = []
        self.error_observers = []
        self.audio_observers = []
        self.running = False
        self.entered = False
        self.exited = False
        self.listen_count = 0

    def on_recognition_result(self, cb):
        self.result_observers.append(cb)
        return lambda: None

    def on_recognition_segment(self, cb):
        self.segment_observers.append(cb)
        return lambda: None

    def on_error(self, cb):
        self.error_observers.append(cb)
        return lambda: None

    def on_audio_chunk(self, cb):
        self.audio_observers.append(cb)
        return lambda: self.audio_observers.remove(cb)

    def trigger_error(self, error):
        """测试钩子: 模拟耳朵级故障 (pump 崩溃 / ASR 上报) 扇出."""
        for cb in list(self.error_observers):
            cb(error)

    def is_running(self):
        return self.running

    async def listen(self):
        self.listen_count += 1
        self.state = _MockState()
        self.listened.set()
        return self.state

    async def __aenter__(self):
        self.running = True
        self.entered = True
        return self

    async def __aexit__(self, *args):
        self.running = False
        self.exited = True


class _MockASR:
    def __init__(self):
        self.configured = []

    def get_info(self):
        return ASRInfo(params={"end_window_size": 800})

    def configure(self, params):
        self.configured.append(params)


def _clause(text: str) -> RecognitionEvent:
    return RecognitionEvent(
        stream_id="s", segment_id="g",
        phase=RecognitionPhase.CLAUSE, text=text,
        clause=RecognitionClause(text=text),
    )


def _partial(text: str) -> RecognitionEvent:
    return RecognitionEvent(
        stream_id="s", segment_id="g",
        phase=RecognitionPhase.PARTIAL, text=text,
    )


async def _start_controller(controller, method, **kwargs):
    task = method(**kwargs)  # method 返回 Future, 内部已 spawn 状态机
    listener = controller._listener
    await listener.listened.wait()
    state = listener.state
    await state.entered.wait()
    await asyncio.sleep(0)
    return task, state


async def _stop(task):
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_once_commits_on_clause():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task, state = await _start_controller(controller, controller.once)

    for cb in state.event_creating:
        await cb(_clause("你好"))
    assert state.committed == 1

    tail = RecognitionEvent(
        stream_id="s", segment_id="g",
        phase=RecognitionPhase.TAIL, text="你好",
    )
    for cb in state.result:
        cb(tail)  # 尾包处理 → once 退出
    await task


@pytest.mark.asyncio
async def test_always_commits_on_keyword():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task, state = await _start_controller(
        controller, controller.always,
        silence=5.0, keywords=["我说完了"], timeout=5.0,
    )

    for cb in state.event_creating:
        await cb(_clause("我说完了"))
    assert state.committed == 1  # 命中关键字立刻 commit, 不等 silence

    await _stop(task)


@pytest.mark.asyncio
async def test_always_commits_after_silence():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task, state = await _start_controller(
        controller, controller.always,
        silence=0.1, timeout=5.0,
    )

    for cb in state.event_creating:
        await cb(_clause("你好"))
    assert state.committed == 0  # clause 后未到 silence

    await asyncio.sleep(0.2)  # 超过 silence (0.1s)
    assert state.committed == 1  # 静默超时 commit

    await _stop(task)


@pytest.mark.asyncio
async def test_new_method_cancels_active():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())

    task1 = controller.always(silence=5.0, timeout=5.0)
    await listener.listened.wait()
    state1 = listener.state
    await state1.entered.wait()
    await asyncio.sleep(0)

    # 新 method 调用 → cancel 旧的状态机.
    task2 = controller.always(silence=5.0, timeout=5.0)
    with contextlib.suppress(asyncio.CancelledError):
        await task1  # 等旧状态机真正结束 (cancel 传播 + __aexit__)

    assert task1.done()
    assert state1.exited  # 旧 session 已优雅关闭

    await _stop(task2)


@pytest.mark.asyncio
async def test_controller_owns_listener_when_not_running():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())

    await controller.__aenter__()
    assert listener.entered  # 未启动 → controller 进入并托管

    await controller.__aexit__(None, None, None)
    assert listener.exited  # 托管的 → 退出时收


@pytest.mark.asyncio
async def test_controller_borrows_listener_when_running():
    listener = _MockListener()
    await listener.__aenter__()  # 宿主已启动
    controller = ListenerController(listener=listener, asr=_MockASR())

    await controller.__aenter__()
    assert listener.entered  # 已 running → 不重复进入
    assert not listener.exited

    await controller.__aexit__(None, None, None)
    assert not listener.exited  # 借用的 → 不关闭, 归宿主


@pytest.mark.asyncio
async def test_always_commits_after_clause_silence():
    """clause 后 silence 静默 commit; partial 不重置静默计时 (clause-based)."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task, state = await _start_controller(
        controller, controller.always,
        silence=0.1, timeout=5.0,
    )

    for cb in state.event_creating:
        await cb(_clause("你好"))
        await cb(_partial("你好啊"))  # partial 不重置静默计时

    await asyncio.sleep(0.2)  # 超过 silence (0.1s)
    assert state.committed == 1  # clause 后静默超时 commit

    await _stop(task)


# ============================================================
# 信号发射 — RecognitionEvent → listener signal (系统级封装)
# ============================================================

def _first(text: str, segment_id: str = "g") -> RecognitionEvent:
    return RecognitionEvent(
        stream_id="s", segment_id=segment_id,
        phase=RecognitionPhase.FIRST, text=text,
    )


def _tail(text: str, segment_id: str = "g") -> RecognitionEvent:
    return RecognitionEvent(
        stream_id="s", segment_id=segment_id,
        phase=RecognitionPhase.TAIL, text=text,
    )


def test_signal_broadcast_clause_not_emitted():
    emitted = []
    listener = _MockListener()
    ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)

    # 发射 + 累积 + buffer + 故障复位 + 说话态 + expect 观察者
    assert len(listener.result_observers) == 6
    listener.result_observers[0](_clause("你好"))

    assert emitted == []  # CLAUSE 不上行 — 判停已在 listener 侧消化


def test_signal_broadcast_interrupt_then_deliver():
    emitted = []
    listener = _MockListener()
    ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    cb = listener.result_observers[0]

    cb(_first("你", segment_id="t1"))
    cb(_clause("你好"))
    cb(_tail("你好", segment_id="t1"))

    assert len(emitted) == 2  # 打断包 + 发送包 (CLAUSE 不上行)
    interrupt_sig, deliver_sig = emitted
    assert interrupt_sig.complete is False
    assert deliver_sig.complete is True

    interrupt_meta = ListenerSignal.from_signal(interrupt_sig)
    deliver_meta = ListenerSignal.from_signal(deliver_sig)
    assert interrupt_meta.segment_id == "t1"
    assert deliver_meta.segment_id == "t1"  # same-id
    assert interrupt_meta.interrupt is True
    assert interrupt_sig.priority == Priority.WARNING
    assert deliver_sig.priority == Priority.INFO


def test_no_signal_broadcast_registers_no_emitter():
    listener = _MockListener()
    ListenerController(listener=listener, asr=_MockASR())
    # 无 sink → 不注册发射观察者 (只剩 buffer + 故障复位 + 说话态 + expect 观察者).
    assert len(listener.result_observers) == 4


def test_signal_wired_reflects_broadcast_injection():
    """signal 发射面是否接通 = signal_broadcast 注入与否 (静态事实, 不进 snapshot)."""
    listener = _MockListener()
    wired = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=lambda s: None)
    not_wired = ListenerController(listener=listener, asr=_MockASR())

    assert wired.signal_wired() is True
    assert not_wired.signal_wired() is False


def test_on_signal_emit_observes_first_and_tail():
    """FIRST/TAIL 触发时回调 hint — 发没发、发什么, 供 TUI 观测."""
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=lambda s: None,
    )
    hints: list[str] = []
    controller.on_signal_emit(hints.append)
    cb = listener.result_observers[0]

    cb(_first("你", segment_id="t1"))
    cb(_tail("你好", segment_id="t1"))

    assert hints[0].startswith("onset interrupt=True")
    assert hints[1].startswith("deliver mode=")


@pytest.mark.asyncio
async def test_on_signal_emit_observes_suppressed_emit():
    """emit=False 的礼仪: onset/deliver 被抑制时也回调 hint (不静默)."""
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=lambda s: None,
    )
    hints: list[str] = []
    controller.on_signal_emit(hints.append)
    cb = listener.result_observers[0]

    spec = always.model_copy(deep=True)
    spec.onset.emit = False
    spec.deliver.emit = False
    task = controller.run_etiquette(spec, timeout=5.0)

    cb(_first("你", segment_id="t1"))
    cb(_tail("你好", segment_id="t1"))

    assert hints[0] == "onset suppressed (emit=False)"
    assert hints[1] == "deliver suppressed (emit=False)"

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_reactivating_the_same_etiquette_instance_keeps_it_active():
    """重复激活同一个礼仪实例, 激活后当前礼仪仍是它.

    协议承诺: "当前礼仪"是运行时单一真值 —— activate 之后它必须答得出来.
    内置礼仪是模块级单例, 两次激活拿到的是同一个对象; 若旧会话收尾按身份比对清空,
    新激活会当场变成"没有礼仪", 之后 emit 路退回默认 spec (首包打断 + 无 barge 判断),
    表现为"模型一思考就被一句话打断".
    """
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=lambda s: None,
    )
    first = controller.run_etiquette(always)
    await asyncio.sleep(0)
    second = controller.run_etiquette(always)
    await asyncio.sleep(0.01)  # 让旧会话的收尾跑完

    active = controller.active_etiquette()
    assert active is not None, "re-activating a built-in etiquette cleared the active one"
    assert active.name == always.name

    controller.stop()
    for task in (first, second):
        with contextlib.suppress(asyncio.CancelledError):
            await task


# ============================================================
# expect 语音输入超时提醒 — 纯异步, 不打断模型
# ============================================================

def _expect_voice_observer(listener):
    """expect 回调是最后一个 result observer (在 buffer 之后注册)."""
    return listener.result_observers[-1]


@pytest.mark.asyncio
async def test_expect_reply_returns_incrementing_index():
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=lambda s: None,
    )
    i1 = controller.expect_reply(seconds=10.0)
    i2 = controller.expect_reply(seconds=10.0)
    assert i1 == "1"
    assert i2 == "2"
    controller.stop()  # 清空 pending expect_reply


@pytest.mark.asyncio
async def test_expect_reply_timeout_emits_knock():
    """到期 → 发 knock (最低一档, 丢了就丢), 文本带回执编号."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
        cell_name="ghost_cell",
    )
    index = controller.expect_reply(seconds=0.05)
    await asyncio.sleep(0.1)

    assert len(emitted) == 1
    sig = emitted[0]
    # 是 knock, 不是 listener/notify: 这句话的性质是"他还没开口, 你可以开口了",
    # 不该跟真实事件抢注意力 —— 抢不到就该消失.
    assert KnockSignalMeta.match(sig)
    assert f"#{index}" in _signal_text(sig)


def _signal_text(sig) -> str:
    texts = []
    for msg in sig.messages:
        for c in msg.contents:
            if isinstance(c, dict) and c.get("type") == "text":
                texts.append(c.get("text", ""))
    return "\n".join(texts)


@pytest.mark.asyncio
async def test_expect_satisfied_by_voice_silently():
    """语音到达 → expect_reply 满足, 不发任何 signal."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    controller.expect_reply(seconds=0.2)
    voice_cb = _expect_voice_observer(listener)

    await asyncio.sleep(0.05)
    voice_cb(_first("你", segment_id="t1"))  # 语音到达 → set 所有 pending events
    await asyncio.sleep(0.3)  # 超过 timeout

    assert emitted == []  # 期待已满足, 不发超时 signal


@pytest.mark.asyncio
async def test_expect_voice_sets_all_pending():
    """一次语音到达满足所有 pending expect_reply (各自到期都取消)."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    controller.expect_reply(seconds=0.2)
    controller.expect_reply(seconds=0.2)
    voice_cb = _expect_voice_observer(listener)

    await asyncio.sleep(0.05)
    voice_cb(_clause("你好"))
    await asyncio.sleep(0.3)

    assert emitted == []  # 语音到达, 两个 expect 都静默满足, 不发超时 signal


# ============================================================
# 空闲超时 — 长时间无识别事件自动结束 (发 signal + 关闭)
# ============================================================


@pytest.mark.asyncio
async def test_always_idle_timeout_emits_signal_and_ends():
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
        cell_name="ghost_cell",
    )
    spec = always.model_copy(deep=True)
    spec.idle_timeout = 0.05
    task = controller.run_etiquette(spec)
    await listener.listened.wait()
    state = listener.state
    await state.entered.wait()
    await asyncio.sleep(0)

    await asyncio.sleep(0.1)  # 超过 idle_timeout, 无任何识别事件
    assert len(emitted) == 1
    sig = emitted[0]
    assert sig.complete is True
    meta = ListenerSignal.from_signal(sig)
    assert meta.source == "ghost_cell"  # 系统提示, 与 asr 识别结果 (source="asr") 区分
    assert meta.interrupt is False
    assert "idle-timeout" in sig.description

    await task
    assert state.exited  # 空闲超时后会话结束


@pytest.mark.asyncio
async def test_always_activity_resets_idle_timeout():
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    spec = always.model_copy(deep=True)
    spec.idle_timeout = 0.05
    task = controller.run_etiquette(spec)
    await listener.listened.wait()
    state = listener.state
    await state.entered.wait()
    await asyncio.sleep(0)

    # 持续有识别事件 → 空闲计时不断重置, 不超时.
    for _ in range(5):
        for cb in state.result:
            cb(_partial("你好"))
        await asyncio.sleep(0.03)  # < idle_timeout
    assert emitted == []

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


# ============================================================
# 智能判停 (llm judge) — caller 注入 + StopJudge 装线
# ============================================================

class _MockCaller:
    def __init__(self, scores):
        self._scores = list(scores)

    async def run_messages(self, prompt):
        return SimpleNamespace(content=str(self._scores.pop(0)))


@pytest.mark.asyncio
async def test_scored_commits_when_judge_confident():
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(),
        stop_caller_factory=lambda instruction: _MockCaller([9]),
    )
    task, state = await _start_controller(
        controller, controller.scored, delay=0, timeout=5.0,
    )

    for cb in state.event_creating:
        await cb(_clause("我觉得应该这样"))
    for _ in range(3):
        await asyncio.sleep(0)
    assert state.committed == 1  # 打分 9 >= threshold 7 → commit

    await _stop(task)


@pytest.mark.asyncio
async def test_scored_keeps_waiting_when_judge_unsure():
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(),
        stop_caller_factory=lambda instruction: _MockCaller([1]),
    )
    task, state = await _start_controller(
        controller, controller.scored, delay=0, timeout=5.0,
    )

    for cb in state.event_creating:
        await cb(_clause("我觉得应该这样"))
    for _ in range(3):
        await asyncio.sleep(0)
    assert state.committed == 0  # 打分 1 < threshold 7 → 不 commit

    await _stop(task)


@pytest.mark.asyncio
async def test_scored_degrades_without_caller():
    """caller 未注入 → judge 件静默缺席, 礼仪退回纯 silence (不炸)."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    assert controller.can_stop_judge() is False

    task, state = await _start_controller(
        controller, controller.scored,
        silence=0.1, delay=0, timeout=5.0,
    )

    for cb in state.event_creating:
        await cb(_clause("我觉得应该这样"))
    await asyncio.sleep(0.2)
    assert state.committed == 1  # silence 兜底仍生效

    await _stop(task)


@pytest.mark.asyncio
async def test_with_stop_detector_replaces_assembly():
    """出口位点可整段替换: 注入的 factory 拿到 (礼仪, commit), 自行决定判停单元."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    seen: list[str] = []

    class _Replace:
        def __init__(self, name, commit):
            self._name = name
            self._commit = commit

        async def feed(self, event):
            self._commit()

        def close(self):
            pass

    def factory(etiquette, commit):
        seen.append(etiquette.name)
        return _Replace(etiquette.name, commit)

    controller.with_stop_detector(factory)
    task, state = await _start_controller(
        controller, controller.always, silence=5.0, timeout=5.0,
    )

    for cb in state.event_creating:
        await cb(_clause("你好"))
    assert seen == ["always"]  # 装配走的是注入的 factory
    assert state.committed == 1

    await _stop(task)


# ============================================================
# ListenLifecycle 表面 — pause 急停/恢复 (moss runtime 级联入口)
# ============================================================


@pytest.mark.asyncio
async def test_pause_stops_active_session():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task, state = await _start_controller(controller, controller.always, silence=5.0, timeout=5.0)

    controller.pause(True)
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert task.done()
    assert state.exited  # 急停 → 活跃 session 优雅关闭


@pytest.mark.asyncio
async def test_pause_resumes_default_etiquette():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task, state = await _start_controller(controller, controller.always, silence=5.0, timeout=5.0)

    controller.pause(True)
    with contextlib.suppress(asyncio.CancelledError):
        await task

    controller.pause(False)
    for _ in range(3):
        await asyncio.sleep(0)
    assert listener.state is not None
    assert listener.state is not state  # 恢复 → 新 session

    controller.stop()


# ============================================================
# 人类锁 (pause) — channel 消失 + run_etiquette 门控
# ============================================================


@pytest.mark.asyncio
async def test_paused_run_etiquette_is_gated():
    """锁着时 run_etiquette 返回已完成 future, 不启动 listener session."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    controller.pause(True)  # 上锁

    fut = controller.always(silence=5.0)
    await fut  # 已完成 future, 立刻返回
    assert not listener.listened.is_set()  # listener.listen() 未被调用
    assert controller.active_etiquette() is None  # 未激活任何礼仪


@pytest.mark.asyncio
async def test_paused_channel_is_unavailable_to_model():
    """锁着时 channel available=False → 整个 channel 从模型面消失."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    channel = controller.as_channel()

    assert channel.build.is_available() is True  # 未锁, 模型可见
    controller.pause(True)
    assert channel.build.is_available() is False  # 锁后消失


@pytest.mark.asyncio
async def test_paused_reflected_in_snapshot():
    """人类锁进入 snapshot — TUI / 日志与 controller 同源."""
    listener = _MockListener()
    # snapshot 读 listener.is_listening; mock 补上 default False.
    listener.is_listening = lambda: False  # type: ignore[method-assign]
    controller = ListenerController(listener=listener, asr=_MockASR())

    assert controller.snapshot().paused is False
    controller.pause(True)
    assert controller.snapshot().paused is True
    assert controller.is_paused() is True


# ============================================================
# segment buffer 感知 (deliver.emit=False 强制留存) — notice 门控
# ============================================================

def _segment(text: str, segment_id: str = "g") -> RecognitionSegment:
    return RecognitionSegment(id=segment_id, stream_id="s", text=text)


@pytest.mark.asyncio
async def test_emit_true_no_last_heard():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())

    # 无激活礼仪 → 事件不入 buffer, notice 无 last_heard.
    listener.result_observers[0](_partial("你好"))
    listener.segment_observers[0](_segment("你好"))

    notices = await controller.as_channel().build.get_named_notices()
    assert notices["last_heard"] is None


@pytest.mark.asyncio
async def test_emit_false_retains_and_reflects_last_heard():
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())

    # deliver.emit=False → 强制留存 (单一旋钮), notice 暴露 last_heard.
    spec = always.model_copy(deep=True)
    spec.deliver.emit = False
    task = controller.run_etiquette(spec, timeout=5.0)

    listener.result_observers[0](_partial("你好"))
    listener.segment_observers[0](_segment("你好"))

    notices = await controller.as_channel().build.get_named_notices()
    assert notices["last_heard"] == "你好"

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


# ============================================================
# 人类强发送 (send_now) — 输入法语义
# ============================================================

@pytest.mark.asyncio
async def test_send_now_drains_buffer_when_retaining():
    """emit=False (输入法): send_now drain buffer 并发一条 deliver signal."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    spec = always.model_copy(deep=True)
    spec.deliver.emit = False
    task = controller.run_etiquette(spec, timeout=5.0)

    listener.result_observers[0](_partial("你好"))
    listener.segment_observers[0](_segment("你好"))

    result = controller.send_now()
    assert result == "sent"
    assert len(emitted) == 1
    sig = emitted[0]
    assert sig.complete is True
    assert ListenerSignal.from_signal(sig).interrupt is False
    assert "你好" in _signal_text(sig)

    # 已 drain → 再 send 为空, 不发 signal.
    result2 = controller.send_now()
    assert result2 == "buffer empty — nothing to send"
    assert len(emitted) == 1

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_send_now_empty_buffer_sends_nothing():
    """buffer 空 → 提示空, 不发送任何东西."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    spec = always.model_copy(deep=True)
    spec.deliver.emit = False
    task = controller.run_etiquette(spec, timeout=5.0)

    result = controller.send_now()
    assert result == "buffer empty — nothing to send"
    assert emitted == []

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_send_now_force_commits_when_auto_send():
    """emit=True (自动): send_now 强 commit, 走现有 commit 链路, 不自己发 signal."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    # 直接启动 always (emit=True 默认), 拿当前 session.
    task, state = await _start_controller(controller, controller.always, silence=5.0, timeout=5.0)

    result = controller.send_now()
    assert result == "committed"
    assert state.committed == 1  # 强 commit 切段

    await _stop(task)


@pytest.mark.asyncio
async def test_send_now_no_sink_drains_only():
    """无 signal sink → send_now 只 drain, 不发 signal (副作用只有 drain)."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    spec = always.model_copy(deep=True)
    spec.deliver.emit = False
    task = controller.run_etiquette(spec, timeout=5.0)

    listener.result_observers[0](_partial("你好"))
    listener.segment_observers[0](_segment("你好"))

    result = controller.send_now()  # 无 sink, 不发 signal 但 drain
    assert result == "sent"
    result2 = controller.send_now()
    assert result2 == "buffer empty — nothing to send"  # 已 drain

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


# ============================================================
# knock 中间态 — 空闲降级 + 能量检测 (声音门铃)
# ============================================================


class _MockSoundListener(_MockListener):
    """支持能量检测的 mock listener — 手动 trigger_sound 模拟"检测到声音". """

    def __init__(self):
        super().__init__()
        self.sound_detected_callbacks = []
        self.detection_started = asyncio.Event()
        self.detection_stopped = asyncio.Event()
        self.detection_params = {}

    def on_sound_detected(self, callback):
        self.sound_detected_callbacks.append(callback)
        return lambda: self.sound_detected_callbacks.remove(callback)

    def start_sound_detection(self, *, threshold_db, cooldown):
        self.detection_params = {"threshold_db": threshold_db, "cooldown": cooldown}
        self.detection_started.set()

    def stop_sound_detection(self):
        self.detection_stopped.set()

    def trigger_sound(self):
        for cb in list(self.sound_detected_callbacks):
            cb()


@pytest.mark.asyncio
async def test_knock_etiquette_detects_sound_without_asr():
    """knock 礼仪走能量检测, 不启动 ASR (listen 不被调用)."""
    listener = _MockSoundListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task = controller.run_etiquette(knock.model_copy(deep=True))

    await listener.detection_started.wait()
    assert not listener.listened.is_set()  # 不做 ASR — listen() 未被调用

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_knock_emits_knock_signal_on_sound():
    """检测到声音 → 发一条 knock signal."""
    emitted = []
    listener = _MockSoundListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    task = controller.run_etiquette(knock.model_copy(deep=True))
    await listener.detection_started.wait()

    listener.trigger_sound()
    assert len(emitted) == 1
    assert emitted[0].name == "knock"

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_always_idle_degrades_to_knock():
    """always 空闲超时 → 降级到 knock 中间态 (不彻底结束)."""
    listener = _MockSoundListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    spec = always.model_copy(deep=True)
    spec.idle_timeout = 0.05
    task = controller.run_etiquette(spec)
    await listener.listened.wait()
    state = listener.state
    await state.entered.wait()
    await asyncio.sleep(0)

    await asyncio.sleep(0.1)  # 超过 idle_timeout → 降级
    await listener.detection_started.wait()  # knock 启动能量检测

    assert controller.active_etiquette().name == "knock"

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def test_feed_ghost_clause_tails_corpus():
    """feed_ghost_clause: corpus 能力 ASR 的 ghost clause 进 corpus.lines (lines 投影)."""
    from ghoshell_moss.host.listener.volcengine_sauc import VolcengineSaucASR, VolcengineSaucConfig

    asr = VolcengineSaucASR(config=VolcengineSaucConfig())
    controller = ListenerController(listener=_MockListener(), asr=asr)

    controller.feed_ghost_clause("你好呀")
    assert asr.corpus().lines == ["你好呀"]


def test_feed_ghost_clause_noop_without_corpus():
    """feed_ghost_clause: 非 corpus 能力 ASR 静默 no-op (可降级)."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    controller.feed_ghost_clause("你好呀")  # 不抛, 无副作用


def test_deliver_carries_low_confidence_chars():
    """deliver signal 携带低置信字 (word conf < deliver.low_confidence) 作 low_conf."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    spec = always.model_copy(deep=True)
    spec.deliver.low_confidence = 0.5
    controller._set_active_etiquette(spec)  # 设 active 礼仪 (判停与本契约无关, 不跑状态机)

    clause = RecognitionEvent(
        stream_id="s", segment_id="t1", phase=RecognitionPhase.CLAUSE, text="你好",
        clause=RecognitionClause(
            text="你好",
            words=[RecognitionWord(text="你", conf=0.9), RecognitionWord(text="好", conf=0.3)],
        ),
    )
    tail = RecognitionEvent(
        stream_id="s", segment_id="t1", phase=RecognitionPhase.TAIL, text="你好",
    )
    for cb in listener.result_observers:
        cb(clause)
    for cb in listener.result_observers:
        cb(tail)

    assert len(emitted) == 1
    meta = ListenerSignal.from_signal(emitted[0])
    assert meta.low_conf == "好"


def test_clause_packet_carries_its_own_low_confidence_chars():
    """分句包携带它自己这一句的低置信字, 且不重发前面几句的.

    累积表是在分句包发射**之后**才写入的 (见 _on_accumulate_clause), 分句包若去读它,
    拿到的永远是上一句的字 —— 这一段的第一句甚至会丢掉自己所有的可疑字.
    """
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    spec = duplex.model_copy(deep=True)
    spec.deliver.low_confidence = 0.5
    controller._set_active_etiquette(spec)

    first = RecognitionEvent(
        stream_id="s", segment_id="t1", phase=RecognitionPhase.CLAUSE, text="你好",
        clause=RecognitionClause(
            text="你好",
            words=[RecognitionWord(text="你", conf=0.3), RecognitionWord(text="好", conf=0.9)],
        ),
    )
    second = RecognitionEvent(
        stream_id="s", segment_id="t1", phase=RecognitionPhase.CLAUSE, text="你好呀",
        clause=RecognitionClause(
            text="呀",
            words=[RecognitionWord(text="呀", conf=0.92)],
        ),
    )
    for cb in listener.result_observers:
        cb(first)
        cb(second)

    metas = [ListenerSignal.from_signal(s) for s in emitted]
    assert [m.low_conf for m in metas] == ["你", ""]


# ============================================================
# 耳朵故障 (pump 崩溃 / ASR 上报) — 感知 + 有界自愈
# ============================================================


async def _spin(n: int = 5) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


def _descriptions(emitted) -> list[str]:
    return [getattr(s, "description", "") for s in emitted]


@pytest.mark.asyncio
async def test_listener_fault_emits_error_signal():
    """耳朵故障 (无激活礼仪时) → 发一条 listener:error signal, 不重启."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append, cell_name="ear",
    )

    listener.trigger_error(RuntimeError("asr connect failed"))
    await _spin()

    assert _descriptions(emitted) == ["listener:error"]
    meta = ListenerSignal.from_signal(emitted[0])
    assert meta.source == "ear"
    assert listener.listen_count == 0


@pytest.mark.asyncio
async def test_listener_fault_restarts_active_etiquette():
    """有激活礼仪时, 耳朵故障 → 重启同一礼仪 (新起一条 session)."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    task = controller.run_etiquette(always.model_copy(deep=True))
    await listener.listened.wait()
    await listener.state.entered.wait()
    await _spin()
    assert listener.listen_count == 1

    listener.trigger_error(RuntimeError("asr dropped"))
    await _spin()

    assert listener.listen_count == 2  # 重启: 又听了一次
    assert "listener:error" in _descriptions(emitted)

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_listener_fault_restart_is_bounded_then_degrades():
    """连续故障: 最多重启 _MAX_FAULT_RESTARTS 次, 之后发 listener:degraded 且不再重启."""
    from ghoshell_moss.host.listener.controller import _MAX_FAULT_RESTARTS

    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    task = controller.run_etiquette(always.model_copy(deep=True))
    await listener.listened.wait()
    await listener.state.entered.wait()
    await _spin()

    for _ in range(_MAX_FAULT_RESTARTS + 1):
        listener.trigger_error(RuntimeError("asr down"))
        await _spin()

    # 初次 + 封顶次数的重启; 超出后不再重启.
    assert listener.listen_count == 1 + _MAX_FAULT_RESTARTS
    assert _descriptions(emitted).count("listener:degraded") == 1

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_listener_activity_resets_fault_budget():
    """听到声音即复位故障自愈窗口: 曾消耗预算后, 新一轮故障仍能重启 (不降级)."""
    from ghoshell_moss.host.listener.controller import _MAX_FAULT_RESTARTS

    emitted = []
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    task = controller.run_etiquette(always.model_copy(deep=True))
    await listener.listened.wait()
    await listener.state.entered.wait()
    await _spin()

    for _ in range(_MAX_FAULT_RESTARTS):
        listener.trigger_error(RuntimeError("flaky"))
        await _spin()
    # 听觉恢复: 一条识别结果复位自愈窗口.
    for cb in listener.result_observers:
        cb(_partial("你好"))
    await _spin()

    listener.trigger_error(RuntimeError("flaky again"))
    await _spin()

    assert "listener:degraded" not in _descriptions(emitted)

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


# ============================================================
# 出声即让路 (deliver.barge_in_while_speaking) — 说话可被抢, 思考不被抢
# ============================================================


def _deliver_with_barge_in(emitted: list, speaking: bool | None, *, wired: bool = True):
    """跑一条 TAIL, 返回它的 deliver signal; speaking=None 表示不接探针."""
    listener = _MockListener()
    controller = ListenerController(
        listener=listener,
        asr=_MockASR(),
        signal_broadcast=emitted.append,
        speaking_probe=(None if speaking is None else (lambda: speaking)),
    )
    spec = always.model_copy(deep=True)
    spec.deliver.barge_in_while_speaking = True
    controller._set_active_etiquette(spec)
    for cb in listener.result_observers:
        cb(_tail("你好", segment_id="t1"))
    assert emitted, "a TAIL must produce a deliver signal"
    return emitted[-1]  # TAIL 只发一包, 就是交付包


def test_barge_in_boosts_the_deliver_signal_while_speaking():
    """ghost 正在出声 → 交付信号带一次性提权, 而不是硬掐整轮 (interrupt 保持 False)."""
    from ghoshell_moss.core.blueprint.mindflow import Priority

    emitted = []
    sig = _deliver_with_barge_in(emitted, speaking=True)
    meta = ListenerSignal.from_signal(sig)
    assert meta.boost is Priority.WARNING
    assert meta.interrupt is False


def test_barge_in_leaves_the_signal_alone_while_not_speaking():
    """没在出声 (思考/挂工具) → 交付信号不提权, 按 mode 排队."""
    emitted = []
    sig = _deliver_with_barge_in(emitted, speaking=False)
    meta = ListenerSignal.from_signal(sig)
    assert meta.boost is None
    assert meta.interrupt is False


def test_barge_in_is_inert_without_a_speaking_probe():
    """独立 listener node 没有说侧 → 开关静默失效, 不猜测, 也不抛."""
    emitted = []
    sig = _deliver_with_barge_in(emitted, speaking=None)
    assert ListenerSignal.from_signal(sig).boost is None


# ── 出声即让路时掐语音 (speech_cutter) ────────────────────────────────────────
#
# 不变量: 让路分两半 —— 提权赢注意力, 掐语音收嘴. 只有"他真说了什么"才掐:
# 空尾包说的是"他停了", 拿它当剪子等于每次该我接话时先剪掉自己.


def _barge_in_cut_controller(emitted: list, cuts: list, *, speaking: bool = True):
    listener = _MockListener()
    controller = ListenerController(
        listener=listener,
        asr=_MockASR(),
        signal_broadcast=emitted.append,
        speaking_probe=lambda: speaking,
        speech_cutter=lambda: cuts.append("cut"),
    )
    spec = always.model_copy(deep=True)
    spec.deliver = spec.deliver.model_copy(
        update={"per_clause": True, "barge_in_while_speaking": True},
    )
    controller.set_etiquette_spec(spec)
    controller._set_active_etiquette(spec)
    controller._cb = listener.result_observers[0]
    return controller


def test_barge_in_cuts_the_speech_when_a_packet_carries_text():
    """我在说、他又说了有内容的一句 → 话音让路: 每一条带字的包都掐一次."""
    emitted, cuts = [], []
    controller = _barge_in_cut_controller(emitted, cuts)
    cb = controller._cb

    cb(_clause("你好"))
    assert len(emitted) == 1, "分句照常交付"
    assert cuts == ["cut"]

    cb(RecognitionEvent(stream_id="s", segment_id="g", phase=RecognitionPhase.CLAUSE,
                        text="你好，我是老莫", clause=RecognitionClause(text="我是老莫")))
    assert len(cuts) == 2


def test_barge_in_does_not_cut_on_a_tail_with_nothing_new():
    """空尾包说的是"他停了", 不是"他在说" → 不掐, 也不签发 (老规矩照旧)."""
    emitted, cuts = [], []
    controller = _barge_in_cut_controller(emitted, cuts)
    cb = controller._cb

    cb(_clause("你好"))
    before = len(cuts)
    cb(_tail("你好", segment_id="g"))

    assert len(emitted) == 1, "空尾包仍然不签发"
    assert len(cuts) == before, "空尾包不许当剪子"


def test_barge_in_does_not_touch_speech_while_not_speaking():
    """没在出声 → 一个字都不掐; 开关管的是嘴, 不是耳朵."""
    emitted, cuts = [], []
    controller = _barge_in_cut_controller(emitted, cuts, speaking=False)

    controller._cb(_clause("你好"))
    controller._cb(_tail("你好，还有一句", segment_id="g"))

    assert emitted, "包照发"
    assert cuts == []


# ── speech-cancel hint: 我在说、他打断我 → 提示考虑 clear_speech ───────────────


def _hint_controller(emitted: list, *, speaking: bool | None = True,
                     barge_in: bool = False, per_clause: bool = False):
    listener = _MockListener()
    controller = ListenerController(
        listener=listener,
        asr=_MockASR(),
        signal_broadcast=emitted.append,
        speaking_probe=(None if speaking is None else (lambda: speaking)),
    )
    spec = always.model_copy(deep=True)
    spec.deliver = spec.deliver.model_copy(
        update={"per_clause": per_clause, "barge_in_while_speaking": barge_in},
    )
    controller.set_etiquette_spec(spec)
    controller._set_active_etiquette(spec)
    controller._cb = listener.result_observers[0]
    return controller


def test_speaking_hint_is_attached_to_a_content_packet_while_speaking():
    """我在说、他来了有内容的一句 → 包上附 hint, 提示考虑 clear_speech."""
    emitted = []
    controller = _hint_controller(emitted, speaking=True)

    controller._cb(_tail("你好", segment_id="g"))

    assert len(emitted) == 1
    sig = emitted[-1]
    assert "clear_speech" in sig.hint
    assert ListenerSignal.from_signal(sig).boost is None, "提示不是提权, 更不是自动掐"


def test_speaking_hint_is_empty_when_not_speaking():
    """没在出声 → 不附 hint."""
    emitted = []
    controller = _hint_controller(emitted, speaking=False)

    controller._cb(_tail("你好", segment_id="g"))

    assert emitted and emitted[-1].hint == ""


def test_speaking_hint_is_empty_without_a_probe():
    """没有说侧探针 (独立 listener node) → 不附 hint."""
    emitted = []
    controller = _hint_controller(emitted, speaking=None)

    controller._cb(_tail("你好", segment_id="g"))

    assert emitted and emitted[-1].hint == ""


def test_speaking_hint_is_empty_on_an_empty_tail():
    """空尾包说的是"他停了", 不是"他在说" → 不附 hint."""
    emitted = []
    controller = _hint_controller(emitted, speaking=True)

    controller._cb(_tail("", segment_id="g"))

    assert emitted and emitted[-1].hint == ""


def test_speaking_hint_is_skipped_when_barge_in_already_cut_speech():
    """礼仪已经自动掐掉了语音 (barge_in_while_speaking) → 不再提示同一件事."""
    emitted, cuts = [], []
    controller = _hint_controller(emitted, speaking=True, barge_in=True)
    controller._speech_cutter = lambda: cuts.append("cut")

    controller._cb(_tail("你好", segment_id="g"))

    assert cuts == ["cut"], "自动掐照旧"
    assert emitted and emitted[-1].hint == "", "已经掐过, 不再让模型考虑 clear_speech"


def test_no_builtin_but_cue_yields_to_speech_by_default():
    """出声即让路是「这一档」的选择: 内建礼仪里只有 cue 打开它.

    cue 的意思是"被点名才开口": 我说的是应答, 他一开口应答就该让路. 基线 duplex
    不跟着改 —— 我说完这一句再把话筒交出去. 判据: 验过一个开关, 不许因此改掉几十档
    礼仪的默认.
    """
    from ghoshell_moss.host.listener import etiquette

    specs = [
        name for name in dir(etiquette)
        if isinstance(getattr(etiquette, name), etiquette.EtiquetteSpec)
    ]
    assert specs, "builtin etiquettes should not be empty"
    yielding = [n for n in specs if getattr(etiquette, n).deliver.barge_in_while_speaking]
    assert yielding == ["cue"]


def test_duplex_is_full_duplex_and_never_interrupts_the_ghost():
    """duplex 一条礼纪要兑现: 每句一包、有真的判停收口、不抢注意力、不掐语音.

    缺了判停就退化成 cue (他停不停只能靠我自己猜); 缺了分句就退化成一次一整段
    (我拿不到"他还在说"的中间态). 打断分两层: 注意力不抢 (interrupt=False),
    语音也不抢 —— 基线是"我把这句说完再让", 要立刻拿话筒的是 cue/always.
    """
    from ghoshell_moss.host.listener import etiquette

    spec = etiquette.duplex
    assert spec.deliver.per_clause
    assert spec.stop.silence > 0
    assert not spec.deliver.interrupt
    assert not spec.onset.emit
    assert not spec.deliver.barge_in_while_speaking


def test_default_etiquette_is_full_duplex():
    """新开的 ghost 默认就在全双工上 — 不是「起话即打断」的 always, 也不是没判停的 cue."""
    from ghoshell_moss.host.listener import etiquette

    config = etiquette.EtiquetteConfig()
    active = config.get(config.default)
    assert active is not None, "the default must name a defined etiquette"
    assert active.deliver.per_clause
    assert active.stop.silence > 0


# ── 分句交付 (deliver.per_clause) ─────────────────────────────────────────────
#
# 不变量: 每一包只带上次没发过的文本; 尾包绝不重发已发的分句; 身份由听侧规划,
# 段号 (segment_id) 只在尾包上出现一次.


def _per_clause_controller(emitted: list) -> ListenerController:
    listener = _MockListener()
    controller = ListenerController(
        listener=listener, asr=_MockASR(), signal_broadcast=emitted.append,
    )
    spec = always.model_copy(deep=True)
    spec.deliver = spec.deliver.model_copy(update={"per_clause": True})
    controller.set_etiquette_spec(spec)
    # 直接用这一档当激活礼仪 —— 不走 run_etiquette (那会起状态机, 与本节要量的东西无关).
    controller._set_active_etiquette(spec)
    controller._cb = listener.result_observers[0]
    return controller


def _body(signal) -> str:
    texts = []
    for msg in signal.messages:
        for c in msg.contents:
            if isinstance(c, dict) and c.get("type") == "text":
                texts.append(c.get("text", ""))
    return "".join(texts)


def test_per_clause_emits_one_packet_per_clause_with_only_the_delta():
    """每句各发一包, 第二包只带新内容 —— 前文绝不重发."""
    emitted = []
    controller = _per_clause_controller(emitted)
    cb = controller._cb

    cb(_clause("你好"))
    cb(RecognitionEvent(stream_id="s", segment_id="g", phase=RecognitionPhase.CLAUSE,
                        text="你好，我是老莫", clause=RecognitionClause(text="我是老莫")))

    assert len(emitted) == 2
    assert _body(emitted[0]) == "你好"
    assert _body(emitted[1]) == "，我是老莫"
    for signal in emitted:
        meta = ListenerSignal.from_signal(signal)
        assert meta.paused is False, "中间的分句不是停顿"
        assert meta.segment_id == "", "分句包不带地址 —— 地址只在尾包上出现一次"


def test_per_clause_tail_carries_only_the_remainder():
    """尾包只带没发过的那一截, 并带上段地址与 paused=true."""
    emitted = []
    controller = _per_clause_controller(emitted)
    cb = controller._cb

    cb(_clause("你好"))
    cb(_tail("你好，还有这一句", segment_id="g"))

    assert len(emitted) == 2
    assert _body(emitted[1]) == "，还有这一句"
    meta = ListenerSignal.from_signal(emitted[1])
    assert meta.paused is True
    assert meta.segment_id == "g"


def test_per_clause_tail_with_nothing_new_is_not_emitted():
    """没有新内容时不发尾包: 分句已经把字送完了, 再为一包空正文单开一轮没有意义."""
    emitted = []
    controller = _per_clause_controller(emitted)
    cb = controller._cb

    cb(_clause("你好"))
    cb(_tail("你好", segment_id="g"))

    assert len(emitted) == 1, "空尾包不签发 —— 只剩那条分句"
    assert _body(emitted[0]) == "你好"


def test_impulse_ids_are_planned_by_the_listener():
    """身份由听侧规划: onset 与尾包共用一枚, 每个分句各自一枚."""
    emitted = []
    controller = _per_clause_controller(emitted)
    cb = controller._cb

    cb(_first("你", segment_id="g"))
    cb(_clause("你好"))
    cb(RecognitionEvent(stream_id="s", segment_id="g", phase=RecognitionPhase.CLAUSE,
                        text="你好，再见", clause=RecognitionClause(text="再见")))
    cb(_tail("你好，再见，最后一句", segment_id="g"))

    metas = [ListenerSignal.from_signal(s) for s in emitted]
    ids = [m.impulse_id for m in metas]
    assert ids[0] == ids[-1], "onset 与尾包是同一次话语 —— 同 id 才走得通吸收"
    assert len(set(ids[1:-1])) == 2, "每个分句各自一枚身份, 谁也不吸收谁"


def _audio(rms_db: float, silent: bool = False) -> AudioChunk:
    return AudioChunk(meta=AudioFrameMeta(rms_db=rms_db, is_silent=silent))


def test_a_packet_carries_the_loudness_it_heard():
    """deliver 带上这一段音频的平均响度 (dB): 静音帧不拉低它."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    controller._set_active_etiquette(always.model_copy(deep=True))
    for cb in list(listener.audio_observers):
        cb(_audio(-20.0))
        cb(_audio(-20.0))
        cb(_audio(-60.0, silent=True))
    tail = RecognitionEvent(stream_id="s", segment_id="t1", phase=RecognitionPhase.TAIL, text="你好")
    for cb in list(listener.result_observers):
        cb(tail)
    meta = ListenerSignal.from_signal(emitted[0])
    assert meta.db == pytest.approx(-20.0), '响度是两帧 -20dB 的均值, 静音帧不计入'
    assert meta.strength is None, '没设水位 → 强度不动'


def test_loudness_above_the_watermark_raises_the_strength():
    """超过水位: 按高出的 dB 抬挑战强度, 由听侧发射前算好."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    controller._set_active_etiquette(always.model_copy(deep=True))
    controller.with_loudness_watermark(-26.0)

    for cb in list(listener.audio_observers):
        cb(_audio(-20.0))       # 比水位高 6dB
    tail = RecognitionEvent(stream_id="s", segment_id="t1", phase=RecognitionPhase.TAIL, text="你好")
    for cb in list(listener.result_observers):
        cb(tail)

    meta = ListenerSignal.from_signal(emitted[0])
    assert meta.db == pytest.approx(-20.0)
    assert meta.strength == 150, '高 6dB (半步) → 常态 100 的一倍半'


def test_a_watermark_that_is_not_exceeded_leaves_the_strength_alone():
    """没超过水位就是常态强度: 不填 strength, 由 nucleus 用自己的常态值."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    controller._set_active_etiquette(always.model_copy(deep=True))
    controller.with_loudness_watermark(-10.0)

    for cb in list(listener.audio_observers):
        cb(_audio(-30.0))
    tail = RecognitionEvent(stream_id="s", segment_id="t1", phase=RecognitionPhase.TAIL, text="你好")
    for cb in list(listener.result_observers):
        cb(tail)

    meta = ListenerSignal.from_signal(emitted[0])
    assert meta.db == pytest.approx(-30.0)
    assert meta.strength is None


def test_a_clause_packet_can_challenge_harder_without_carrying_db():
    """分句包带强度 (耳朵当场要压过对手) 但不带 db —— 整段多响是尾包的事."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    controller._set_active_etiquette(duplex.model_copy(deep=True))
    controller.with_loudness_watermark(-26.0)

    for cb in list(listener.audio_observers):
        cb(_audio(-20.0))
    clause = RecognitionEvent(
        stream_id="s", segment_id="t1", phase=RecognitionPhase.CLAUSE, text="你好",
        clause=RecognitionClause(text="你好"),
    )
    for cb in list(listener.result_observers):
        cb(clause)

    meta = ListenerSignal.from_signal(emitted[0])
    assert meta.db is None, '分句包不带响度'
    assert meta.strength == 150, '比水位高 6dB → 一杯半的强度'


def test_the_watermark_learns_how_loud_this_person_normally_is():
    """自动水位: 攒够几段之后, 只有比常态明显更响的那一句才抬强度."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    controller._set_active_etiquette(always.model_copy(deep=True))

    def _segment(db_value: float) -> ListenerSignal:
        for cb in list(listener.audio_observers):
            cb(_audio(db_value))
        tail = RecognitionEvent(stream_id="s", segment_id="t", phase=RecognitionPhase.TAIL, text="嗯")
        for cb in list(listener.result_observers):
            cb(tail)
        return ListenerSignal.from_signal(emitted[-1])

    for _ in range(5):
        assert _segment(-30.0).strength is None, '还在认常态, 不提强度'
    loud = _segment(-5.0)
    assert loud.strength is not None and loud.strength > 200, '比常态高 25dB → 明显抬强度'
    assert loud.db == pytest.approx(-5.0)


def test_loudness_state_says_where_the_watermark_comes_from():
    """读侧把两个来源分开报: 显式设过就是显式, 没设就报自动基线; 都没攒够就是 null."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    controller._set_active_etiquette(always.model_copy(deep=True))

    state = controller.loudness_state()
    assert state["explicit"] is None and state["auto"] is None and state["effective"] is None, \
        '没设过水位、也没听过几段 → 没有水位'

    controller.with_loudness_watermark(-26.0)
    state = controller.loudness_state()
    assert state["explicit"] == pytest.approx(-26.0)
    assert state["effective"] == pytest.approx(-26.0)


def test_loudness_state_reports_the_learned_baseline_and_the_running_stretch():
    """攒够段之后报自动基线; 正在说的这一段的均值与它算出来的强度也一并报出."""
    emitted = []
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR(), signal_broadcast=emitted.append)
    controller._set_active_etiquette(always.model_copy(deep=True))

    for _ in range(5):
        for cb in list(listener.audio_observers):
            cb(_audio(-30.0))
        for cb in list(listener.result_observers):
            cb(_tail("嗯", segment_id="t"))

    for cb in list(listener.audio_observers):
        cb(_audio(-5.0))
    state = controller.loudness_state()
    assert state["auto"] == pytest.approx(-24.0), '基线 = 最近几段中位数 -30 加 6dB 余量'
    assert state["effective"] == pytest.approx(-24.0)
    assert state["segment"] == pytest.approx(-5.0), '正在说的这一段, 还没收尾'
    assert state["strength"] is not None and state["strength"] > 200, \
        '比基线高 19dB → 下一包明显抬强度'


# ============================================================
# 说话态 (talking) — 状态 vs 边沿: notice 只给桶值, 尾巴走拉取
# ============================================================


def _talking_observer(listener):
    """说话态回调 — 首包开 / 尾包关那份 (跨 session 稳定, 不依赖 signal_broadcast)."""
    for cb in listener.result_observers:
        if getattr(cb, "__name__", "") == "_on_talking_state":
            return cb
    raise AssertionError("talking observer not registered")


@pytest.mark.asyncio
async def test_talking_notice_turns_on_and_off():
    """首包开 / 尾包关: 一段话只让 notice 变两次, 不按秒刷."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())

    async def notices() -> dict:
        return await controller.as_channel().build.get_named_notices()

    # 没说话 → 片段缺席 (模型读作"他没在说").
    assert (await notices())["talking"] is None

    talk = _talking_observer(listener)
    talk(_first("滕子京谪守巴陵郡"))
    assert (await notices())["talking"] == "yes"  # 桶值, 不带秒数
    assert controller.talking_state()["for"] is not None

    # 文本累积: `text` 是全量替换, 尾巴跟着换.
    talk(_partial("滕子京谪守巴陵郡"))
    assert controller.talking_state()["tail"] == "滕子京谪守巴陵郡"

    talk(_tail("滕子京谪守巴陵郡"))
    assert (await notices())["talking"] is None
    assert controller.talking_state()["talking"] is False
    assert controller.talking_state()["idle_for"] is not None


@pytest.mark.asyncio
async def test_talking_readable_in_emit_true_pull():
    """emit=True 时 buffer 是空的, 但 talking 在拉取面里仍然活着 —— 这是它存在的理由."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task = controller.run_etiquette(always.model_copy(deep=True), timeout=5.0)

    controller._on_talking_state(_first("我们来玩一个游戏"))
    payload = controller.transcript_state()

    assert payload["enabled"] is False
    assert payload["current"] is None  # 老的拉取面在 emit=True 下是空的
    assert payload["talking"]["talking"] is True
    assert payload["talking"]["tail"] == "我们来玩一个游戏"

    controller.stop()
    with contextlib.suppress(asyncio.CancelledError):
        await task


# ── voiceflow: 读 / 改 / 存 ──────────────────────────────────────────────────
#
# 契约: 「对话现在是按什么节奏走的」是一个活状态, 不是一套模式. 读它要看得见三个维度,
# 改它要回改完之后的现值 (那就是"生效"的证据), 存它要把整份状态变成一个名字.


@pytest.mark.asyncio
async def test_interaction_reads_all_three_dimensions():
    """读: current 的名字 + 出身 + 三维现值, 缺一层就不叫"看得见节奏"."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    task, _ = await _start_controller(controller, controller.always, timeout=5.0)

    state = controller.interaction_state()
    values = state["values"]

    assert state["current"] == "always"
    assert state["origin"] == "always"
    assert state["deviated"] == []
    assert {"stop.silence", "deliver.mode", "onset.interrupt"} <= set(values)
    assert "always" in state["presets"]
    await _stop(task)


@pytest.mark.asyncio
async def test_tune_returns_the_state_reread_after_the_change():
    """改: 返回的就是改完再读一遍的现值 —— 不是 ok, 也不是改之前的快照."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    task, _ = await _start_controller(controller, controller.always, timeout=5.0)

    state, touched, restarted = controller.tune_interaction({"deliver.mode": "aside"})

    assert touched == ["deliver.mode"]
    assert restarted is False
    assert state["values"]["deliver.mode"] == "aside"
    assert "deliver.mode" in state["deviated"]  # 跟出身比, 这一格动了
    assert controller.interaction_state()["values"]["deliver.mode"] == "aside"
    await _stop(task)


@pytest.mark.asyncio
async def test_tuning_a_stop_knob_restarts_and_says_so():
    """判停那一层在会话启动时就被拷走, 改它必须重开会话 —— 返回值不许装作已经生效."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    task, _ = await _start_controller(controller, controller.always, timeout=5.0)

    state, touched, restarted = controller.tune_interaction({"stop.silence": 2.5})

    assert touched == ["stop.silence"]
    assert restarted is True
    assert state["values"]["stop.silence"] == 2.5
    await _stop(controller._active_task)


@pytest.mark.asyncio
async def test_tune_rejects_a_key_it_does_not_own():
    """不认的键当场报错: "写进去了但没生效"比报错难查得多."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    task, _ = await _start_controller(controller, controller.always, timeout=5.0)

    with pytest.raises(ValueError):
        controller.tune_interaction({"deliver.volume": 3})

    await _stop(task)


@pytest.mark.asyncio
async def test_save_keeps_the_whole_current_under_a_new_name():
    """存: 写出去的是整份 current, 不是跟出身的差异; 存完它就在配置里活着."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    task, _ = await _start_controller(controller, controller.always, timeout=5.0)
    controller.tune_interaction({"deliver.mode": "aside", "deliver.interrupt": False})

    message = controller.save_interaction("quiet-room", "答在闲下来之后")

    assert "quiet-room" in message
    saved = controller.etiquette_config().get("quiet-room")
    assert saved is not None
    assert saved.deliver.mode == "aside"
    assert saved.description == "答在闲下来之后"
    assert saved.stop.silence == controller.interaction_state()["values"]["stop.silence"]
    await _stop(task)


@pytest.mark.asyncio
async def test_save_without_a_current_interaction_refuses():
    """没有 current 就没有可存的东西 —— 报错, 不拿一套空默认糊过去."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    with pytest.raises(ValueError):
        controller.save_interaction("nothing")


@pytest.mark.asyncio
async def test_saving_reloads_current_as_the_saved_name():
    """存: 同名配置被覆盖, 而 current 与出身都挪到新名字上 —— 刚存的就是它的定义."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    task, _ = await _start_controller(controller, controller.always, timeout=5.0)
    controller.tune_interaction({"deliver.mode": "aside"})

    controller.save_interaction("quiet-room", "答在闲下来之后")

    state = controller.interaction_state()
    assert state["current"] == "quiet-room"
    assert state["origin"] == "quiet-room"
    assert state["deviated"] == [], '刚存下来的就是它的定义, 不该再跟旧出身算偏离'
    assert "quiet-room" in state["presets"]
    await _stop(task)


@pytest.mark.asyncio
async def test_tuning_history_shrinks_what_the_buffer_actually_keeps():
    """改 history 要落到 buffer 的物理容量: 数字变了而环形没缩, 读出来就是假的."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task, state = await _start_controller(controller, controller.always, timeout=5.0)
    controller.tune_interaction({"deliver.emit": False, "deliver.history": 8})

    for i in range(4):
        for cb in listener.segment_observers:
            cb(_segment(f"第{i}段", segment_id=f"g{i}"))
    assert len(controller.transcript_state()["recent"]) == 4

    controller.tune_interaction({"deliver.history": 2})

    again = controller.transcript_state()
    assert len(again["recent"]) == 2
    assert again["forgotten"] == 2, '缩容挤掉的要计入 forgotten, 否则模型不知道有 gap'
    await _stop(task)


@pytest.mark.asyncio
async def test_restarting_for_a_stop_knob_keeps_a_one_shot_session_one_shot():
    """重开要带上原来那次的寿命参数: 「听一次」不许被重开成常驻."""
    listener = _MockListener()
    controller = ListenerController(listener=listener, asr=_MockASR())
    task, _ = await _start_controller(controller, controller.once)

    controller.tune_interaction({"stop.silence": 2.5})

    for _ in range(100):
        if listener.listen_count >= 2:
            break
        await asyncio.sleep(0.01)
    assert listener.listen_count >= 2, "重开没有真的重新听"

    for cb in listener.state.result:
        cb(_tail("你好"))
    await asyncio.wait_for(controller._active_task, timeout=1.0)


# ============================================================
# gated etiquette child — 礼仪的增/删/改走 Python eval
# ============================================================


@pytest.mark.asyncio
async def test_etiquette_child_is_gated_until_mounted():
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    chan = controller.as_channel()
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()
        assert "etiquette" in meta.named_notices["gated_children"]
        assert runtime.fetch_sub_runtime("etiquette") is None

        await runtime.execute_command("mount_child", args=("etiquette",))
        await runtime.refresh_metas()
        child = runtime.fetch_sub_runtime("etiquette")
        assert child is not None
        assert child.get_command("specification") is not None
        assert child.get_command("exec") is not None
    controller.stop()


@pytest.mark.asyncio
async def test_exec_changes_the_live_state_and_leaves_the_config_alone():
    """apply 只改状态: current 是深拷贝, 配置值要等 save 才动."""
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    chan = controller.as_channel()
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        await runtime.execute_command("activate", args=("duplex",))
        await runtime.execute_command("mount_child", args=("etiquette",))
        await runtime.refresh_metas()
        child = runtime.fetch_sub_runtime("etiquette")

        result = await child.execute_command(
            "exec", args=("current.stop.silence = 2.0\n__result__ = apply(current)",),
        )

        assert "not saved" in result
    assert controller.active_etiquette().stop.silence == 2.0
    assert controller.etiquette_config().get("duplex").stop.silence != 2.0
    controller.stop()


@pytest.mark.asyncio
async def test_exec_can_save_and_remove_a_style():
    controller = ListenerController(listener=_MockListener(), asr=_MockASR())
    chan = controller.as_channel()
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        await runtime.execute_command("activate", args=("duplex",))
        await runtime.execute_command("mount_child", args=("etiquette",))
        await runtime.refresh_metas()
        child = runtime.fetch_sub_runtime("etiquette")

        made = await child.execute_command("exec", args=(
            "spec = current.model_copy(deep=True)\n"
            "spec.name = 'mine'\n"
            "__result__ = apply(spec, save=True)",
        ))
        assert "saved" in made
        assert controller.etiquette_config().get("mine") is not None

        removed = await child.execute_command("exec", args=("__result__ = remove('mine')",))
        assert "removed" in removed
        assert controller.etiquette_config().get("mine") is None
    controller.stop()
