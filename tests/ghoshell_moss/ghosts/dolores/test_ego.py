"""``DoloresEgo`` — the thinking half.

Answers: how a frame is entered and left. Depth declaration, the observe continuation,
compaction, epoch boundaries, the ego nucleus' arbitration shape, self-wake, the anchor it
commits after a turn, and the ``turn/end`` table that decides whether thinking must exit.
"""

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_container import Container
from ._support import _OfflineConnection, _ego as _make_ego, _ego_context
from ghoshell_moss.core.blueprint.moment import Echoes

class TestDoloresEgoObserveContinuation:
    """DoloresEgo.needs_observe — observe 续帧标记, plugin 据此在 inputs 为空时也开一轮."""

    @staticmethod
    def _thinking(previous=None):
        return SimpleNamespace(moment=SimpleNamespace(previous=previous))

    def test_previous_requires_observe(self):
        from ghoshell_moss.ghosts.dolores._ego import DoloresEgo

        assert DoloresEgo.needs_observe(None, self._thinking(Echoes(need_observe=True))) is True

    def test_previous_without_observe(self):
        from ghoshell_moss.ghosts.dolores._ego import DoloresEgo

        assert DoloresEgo.needs_observe(None, self._thinking(Echoes(need_observe=False))) is False

    def test_no_previous_is_not_a_continuation(self):
        from ghoshell_moss.ghosts.dolores._ego import DoloresEgo

        assert DoloresEgo.needs_observe(None, self._thinking(None)) is False


class TestDoloresEgoReasoningEffort:
    """enter_thinking 的思考档解析 — 单一 effort 字段; 声明只在被真正采用的那一帧消费."""

    @staticmethod
    def _ego(launcher, *, default_thinking_effort=""):
        return _make_ego(launcher=launcher, default_thinking_effort=default_thinking_effort)

    @staticmethod
    def _thinking(effort):
        from ghoshell_moss.core.blueprint.moment import Moment

        return SimpleNamespace(
            moment=Moment(index=0),
            observer=SimpleNamespace(
                epoch=SimpleNamespace(id="0", index=0, context={}, baseline={}),
            ),
            effort=lambda: effort,
        )

    class _Launcher:
        def __init__(self):
            self.calls = []

        async def call(self, path, payload=None, *, timeout=None):
            self.calls.append((path, payload))
            return {}

    @pytest.mark.asyncio
    async def test_frame_effort_wins_and_declaration_survives(self):
        """帧自带明确 effort → 直通; 未被采用的声明不消费 (留给下一个真正能带它的帧)."""
        launcher = self._Launcher()
        ego = self._ego(launcher)
        ego.default_thinking_effort = "high"

        await ego.enter_thinking(self._thinking("low"), 1)

        payload = launcher.calls[0][1]
        assert payload["effort"] == "low"
        assert "reasoning_effort" not in payload, "档位只有一个字段, 不再两路下发"
        assert ego.default_thinking_effort == "high"

    @pytest.mark.asyncio
    async def test_none_frame_does_not_eat_the_declaration(self):
        """'none' 帧不驱动 turn, 也不该把待采用的声明吃掉 —— 否则 moss_reasoning 会静默失效."""
        launcher = self._Launcher()
        ego = self._ego(launcher)
        ego.default_thinking_effort = "high"

        await ego.enter_thinking(self._thinking("none"), 1)

        assert launcher.calls[0][1]["effort"] == "none"
        assert ego.default_thinking_effort == "high"

    @pytest.mark.asyncio
    async def test_default_declaration_is_consumed_when_used(self):
        """帧 effort == '' → 采用 ego 的待定声明, 采用即消费 (只采用一次)."""
        launcher = self._Launcher()
        ego = self._ego(launcher)
        ego.default_thinking_effort = "high"

        await ego.enter_thinking(self._thinking(""), 1)

        payload = launcher.calls[0][1]
        assert payload["effort"] == "high"
        assert ego.default_thinking_effort is None

    @pytest.mark.asyncio
    async def test_no_declaration_means_empty_effort(self):
        """无声明 + 帧不表态 → effort 为空串: 不驱动档位变更, 档位归 dsh/UI."""
        launcher = self._Launcher()
        ego = self._ego(launcher)

        await ego.enter_thinking(self._thinking(""), 1)

        assert launcher.calls[0][1]["effort"] == ""
        assert ego.default_thinking_effort is None

    @pytest.mark.asyncio
    async def test_startup_declaration_seeds_the_ego(self):
        """startup 的 default_thinking_effort 落到 ego 的待定声明上 (boot 声明)."""
        launcher = self._Launcher()
        ego = self._ego(launcher, default_thinking_effort="low")

        assert ego.default_thinking_effort == "low"

        await ego.enter_thinking(self._thinking(""), 1)

        assert launcher.calls[0][1]["effort"] == "low"
        assert ego.default_thinking_effort is None

    @pytest.mark.asyncio
    async def test_empty_startup_declares_nothing(self):
        """startup 空值 = 不表态: ego 不带初值, 不覆盖 dsh/UI 持有的档位."""
        launcher = self._Launcher()
        ego = self._ego(launcher)

        assert ego.default_thinking_effort is None

    @pytest.mark.asyncio
    async def test_model_declaration_rides_the_next_frame_and_is_consumed_once(self):
        """模型声明与档位同一条路: 下一帧带出 provider/model, 采用即消费."""
        launcher = self._Launcher()
        ego = self._ego(launcher)

        ego.declare_model("deepseek-official", "deepseek-v4-pro")
        await ego.enter_thinking(self._thinking(""), 1)

        payload = launcher.calls[0][1]
        assert payload["provider"] == "deepseek-official"
        assert payload["model"] == "deepseek-v4-pro"
        assert ego.default_model is None

    @pytest.mark.asyncio
    async def test_no_model_declaration_sends_empty_strings(self):
        """无声明 = 不表态: 空串让插件保持当前模型 (不是把 provider 清零)."""
        launcher = self._Launcher()
        ego = self._ego(launcher)

        await ego.enter_thinking(self._thinking(""), 1)

        payload = launcher.calls[0][1]
        assert payload["provider"] == ""
        assert payload["model"] == ""

    @pytest.mark.asyncio
    async def test_declare_model_carries_the_effort_and_refuses_half_a_route(self):
        """换模型可以顺手带档位; provider/model 缺一不可 —— 半个 route 会写坏下一次请求."""
        launcher = self._Launcher()
        ego = self._ego(launcher)

        receipt = ego.declare_model("deepseek-official", "deepseek-v4-pro", "max")
        assert "deepseek-v4-pro" in receipt and "max" in receipt
        assert ego.default_model == ("deepseek-official", "deepseek-v4-pro")
        assert ego.default_thinking_effort == "max"

        with pytest.raises(ValueError):
            ego.declare_model("", "deepseek-v4-pro")

    def test_model_identity_is_none_until_a_request_is_observed(self):
        """温数据的读口: 还没跑过请求 = None, 不拿目录默认值冒充"我在跑的模型"."""
        launcher = self._Launcher()
        ego = self._ego(launcher)

        assert ego.model_identity is None
        assert ego.model_route is None

    def test_declare_model_updates_identity_immediately(self):
        """声明模型那一刻身份就变 —— notice 不等下一帧 header 才反映改动."""
        launcher = self._Launcher()
        ego = self._ego(launcher)

        ego.declare_model("deepseek-official", "deepseek-v4-pro", "high")

        assert ego.model_identity == ("deepseek-official", "deepseek-v4-pro", "high")

    def test_declare_effort_updates_identity_immediately(self):
        """只改档位那一刻身份也变 —— 模型保持, 档位立即切到新值."""
        launcher = self._Launcher()
        ego = self._ego(launcher)
        ego.declare_model("deepseek-official", "deepseek-flash", "low")

        ego.declare_effort("high")

        assert ego.model_identity == ("deepseek-official", "deepseek-flash", "high")

    def test_switching_model_without_effort_drops_the_old_models_depth(self):
        """Astra has no thinking-depth options: its route must not inherit flash's 'high'."""
        launcher = self._Launcher()
        ego = self._ego(launcher)
        ego.declare_model("deepseek-official", "deepseek-flash", "high")

        ego.declare_model("openai-lynn", "gpt-6.3-astra")

        assert ego.model_identity == ("openai-lynn", "gpt-6.3-astra", "")
        assert ego.default_thinking_effort is None

    def test_declare_model_queues_identity_notice_immediately(self):
        """声明即排 notice —— 下一帧 enter 就带上新身份, 不等 header 回传."""
        launcher = self._Launcher()
        ego = self._ego(launcher)

        ego.declare_model("deepseek-official", "deepseek-v4-pro", "high")

        notices = [n for n in ego._notices if n.meta.tag == "model_notice"]
        assert len(notices) == 1
        assert "deepseek-v4-pro" in notices[0].to_content_string()

    @pytest.mark.asyncio
    async def test_lost_enter_does_not_burn_the_epoch(self):
        """enter RPC 丢了不能打戳 —— 否则 opening (压缩后 memory/opening 的唯一通路) 永不重发."""
        from ghoshell_moss.message import Message

        class _FlakyLauncher(self._Launcher):
            fail = False

            async def call(self, path, payload=None, *, timeout=None):
                if self.fail:
                    raise RuntimeError("enter lost")
                return await super().call(path, payload, timeout=timeout)

        launcher = _FlakyLauncher()
        ego = self._ego(launcher)
        thinking = self._thinking("")
        thinking.observer.epoch = SimpleNamespace(
            id="e1", index=1,
            context={"memento": [Message.new(tag="memento").with_content("trail")]},
            baseline={"facade": "<facade/>"},
        )

        launcher.fail = True
        with pytest.raises(RuntimeError):
            await ego.enter_thinking(thinking, 1)
        assert ego._moment_epoch is None

        launcher.fail = False
        await ego.enter_thinking(thinking, 2)
        assert launcher.calls[0][1]["epoch"] is not None
        assert ego._moment_epoch == "e1"

        # 送达后同 epoch 不再重复.
        await ego.enter_thinking(thinking, 3)
        assert launcher.calls[1][1]["epoch"] is None


class _FakeCompactManager:
    """Duck-typed EgoMementoManager — compact 只读阈值配置、SCS 与 supplement."""

    def __init__(self, cut_turn=7, compact_tokens=0, supplement=None):
        self.config = SimpleNamespace(compact_tokens=compact_tokens)
        self._cut_turn = cut_turn
        self.keep_tail_seen: list[bool] = []
        self.view_calls: list[str | None] = []
        self._supplement = list(supplement or [])
        self.supplement_calls = 0

    async def aview_message(self, *, until=None):
        from ghoshell_moss.message import Message

        self.view_calls.append(until)
        return Message.new(tag="memento").with_content("trail")

    async def compact_cut_turn(self):
        return self._cut_turn

    async def compact_cut(self, *, keep_tail: bool = True):
        """(cut_turn, tip coord) —— 压缩点连同"哪条留在 surface 里"一起给."""
        if self._cut_turn is None:
            return None
        self.keep_tail_seen.append(keep_tail)
        return self._cut_turn, "1-9"

    async def asupplement(self):
        self.supplement_calls += 1
        return list(self._supplement)


class _FakeCompactLauncher:
    def __init__(self, replaced: int = 1):
        self._replaced = replaced
        self.calls: list[tuple[str, dict]] = []

    async def call(self, path, payload):
        self.calls.append((path, payload))
        return {"replaced": self._replaced}


class _CancellingLauncher:
    """取消落在 compact RPC 中间 — 插件可能已经换了 surface."""

    async def call(self, path, payload):
        raise asyncio.CancelledError()


def _compact_ego(*, memento_manager=None, launcher=None, **legacy):
    # ``memories`` / ``memory_refresh`` used to be constructor knobs; the context owns both
    # now. Keep accepting them so older call sites fail only if they assert the old behavior.
    del legacy
    ego = _make_ego(
        launcher=launcher,
        memento_manager=memento_manager or _FakeCompactManager(),
    )
    ego._ego_session_id = "s1"
    return ego


class TestDoloresEgoCompact:
    """compact — surface 只留说明; supplement 是 last span 的原文, 不是 memory."""

    @staticmethod
    def _supplement_message():
        from ghoshell_moss.message import Message

        return Message.new(tag="transcript").with_content("last span")

    @pytest.mark.asyncio
    async def test_compact_if_pending_returns_outcome_and_sends_notice(self):
        launcher = _FakeCompactLauncher()
        ego = _compact_ego(
            memento_manager=_FakeCompactManager(cut_turn=7),
            launcher=launcher,
        )
        ego._pending_compact = True

        outcome = await ego.compact_if_pending()

        assert outcome is not None
        assert outcome.supplement == []
        path, payload = launcher.calls[0]
        assert path.endswith("/compact")
        assert payload["cut_turn"] == 7
        assert "memory" not in payload
        assert "compacted" in payload["notice"]
        assert ego._pending_compact is False
        # 成功返回即交付, 不留下跨帧暂存.
        assert ego.take_compact_outcome() is None

    @pytest.mark.asyncio
    async def test_the_fold_notice_names_its_cause(self):
        """折叠之后唯一能解释"刚才发生了什么"的东西：带 reason 与地址的标签, 而不是一句通用话."""
        ego = _compact_ego()

        threshold = ego._compact_notice(reason="threshold", coord="1-9")
        replan = ego._compact_notice(reason="replan", coord="1-9")

        assert '<memento_notice kind="folded" reason="threshold" at="1-9">' in threshold
        assert "live tail" in threshold
        assert '<memento_notice kind="folded" reason="replan" at="1-9">' in replan
        assert "conversation up to it is gone" in replan

    def test_the_fold_notice_carries_the_folded_turn_last_line(self):
        """折叠 notice 带上一轮最后一句：有就带一行, 空轮次 (CTML 为主) 就不带."""
        ego = _compact_ego()

        with_line = ego._compact_notice(reason="replan", coord="1-800", last="那就按第二点做")
        without = ego._compact_notice(reason="replan", coord="1-800", last="")

        assert 'Your last line: "那就按第二点做"' in with_line
        assert "Your last line" not in without
        assert "Your last line" not in ego._compact_notice(reason="threshold", coord="1-800", last="x")

    def test_only_a_replan_fold_owns_the_next_frame(self):
        """fold 自己开下一帧; threshold compact 不抢那个帧 (等下一次输入)."""
        ego = _compact_ego()
        ego._pending_compact = True

        assert ego.fold_wants_next_frame() is False
        ego._compact_no_tail = True
        assert ego.fold_wants_next_frame() is True

    @pytest.mark.asyncio
    async def test_threshold_compact_keeps_tail_and_has_no_supplement(self):
        manager = _FakeCompactManager(cut_turn=7, supplement=[self._supplement_message()])
        ego = _compact_ego(memento_manager=manager, launcher=_FakeCompactLauncher())
        ego._pending_compact = True

        outcome = await ego.compact_if_pending()

        assert manager.keep_tail_seen == [True]
        assert outcome is not None
        assert outcome.supplement == []
        assert manager.supplement_calls == 0

    @pytest.mark.asyncio
    async def test_replan_compact_collects_the_raw_last_span(self):
        """replan 整段不留 —— tip note 未就绪时, last span 的原文进 supplement."""
        manager = _FakeCompactManager(cut_turn=9, supplement=[self._supplement_message()])
        launcher = _FakeCompactLauncher()
        ego = _compact_ego(memento_manager=manager, launcher=launcher)
        ego._pending_compact = True
        ego._compact_no_tail = True

        outcome = await ego.compact_if_pending()

        assert manager.keep_tail_seen == [False]
        assert outcome is not None
        assert "last span" in outcome.supplement[0].to_content_string()
        assert ego._compact_no_tail is False
        assert launcher.calls[0][1]["cut_turn"] == 9

    @pytest.mark.asyncio
    async def test_compact_re_renders_the_memento_before_it_replaces_the_surface(self):
        """The memento must be rendered **now**, not read from the boot snapshot.

        Threshold compact stops before the tip (its span stays); a no-tail compact renders
        to the tip and the raw gap rides the supplement.
        """
        launcher = _FakeCompactLauncher(replaced=1)
        manager = _FakeCompactManager(cut_turn=7)
        ego = _compact_ego(memento_manager=manager, launcher=launcher)
        ego._pending_compact = True

        outcome = await ego.compact_if_pending()

        assert outcome is not None
        assert manager.view_calls == ["1-9"]  # the cut commit, exclusive upper bound
        assert launcher.calls                 # and it happened before the replace RPC

        manager.view_calls.clear()
        ego._pending_compact = True
        ego._compact_no_tail = True
        await ego.compact_if_pending()
        assert manager.view_calls == [None]   # no-tail: render the whole trajectory

    @pytest.mark.asyncio
    async def test_nothing_shadowed_is_not_a_compact(self):
        """plugin 返回 replaced=0 → 实际没压, 不开新 epoch."""
        ego = _compact_ego(
            memento_manager=_FakeCompactManager(cut_turn=7),
            launcher=_FakeCompactLauncher(replaced=0),
        )
        ego._pending_compact = True

        assert await ego.compact_if_pending() is None
        assert ego.take_compact_outcome() is None

    @pytest.mark.asyncio
    async def test_compact_if_pending_noop_without_pending(self):
        ego = _compact_ego(
            memento_manager=_FakeCompactManager(),
            launcher=_FakeCompactLauncher(),
        )

        assert await ego.compact_if_pending() is None

    @pytest.mark.asyncio
    async def test_cancelled_compact_leaves_outcome_for_the_next_frame(self):
        """取消落在 RPC 窗口: 插件可能已换 surface —— supplement 必须留给下一帧补开 epoch."""
        ego = _compact_ego(
            memento_manager=_FakeCompactManager(cut_turn=9, supplement=[self._supplement_message()]),
            launcher=_CancellingLauncher(),
        )
        ego._pending_compact = True
        ego._compact_no_tail = True

        with pytest.raises(asyncio.CancelledError):
            await ego.compact_if_pending()

        outcome = ego.take_compact_outcome()
        assert outcome is not None
        assert "last span" in outcome.supplement[0].to_content_string()
        assert ego.take_compact_outcome() is None  # 取走即清


class TestDoloresEgoNucleus:
    """DoloresEgoNucleus — BACKGROUND 挑战包 (发完丢), attended 加工成 INFO 运行包."""

    @pytest.mark.asyncio
    async def test_signal_produces_background_empty_impulse(self):
        from ghoshell_moss.core.blueprint.mindflow import Priority

        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleus, new_dolores_ego_signal

        nucleus = DoloresEgoNucleus()
        impulses = []
        async with nucleus:
            nucleus.with_bus(lambda signal: None, impulses.append)
            nucleus.add_signal(new_dolores_ego_signal())

        assert len(impulses) == 1
        imp = impulses[0]
        assert imp.priority == Priority.BACKGROUND
        assert imp.messages == []
        # 默认 mode (空) = 正常仲裁, 非 silent buffer.
        assert imp.mode == ""

    @pytest.mark.asyncio
    async def test_startup_kind_carries_command_and_instruction(self):
        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleus, new_dolores_ego_signal

        nucleus = DoloresEgoNucleus()
        impulses = []
        async with nucleus:
            nucleus.with_bus(lambda signal: None, impulses.append)
            nucleus.add_signal(new_dolores_ego_signal(
                kind="startup", command="<say>hi</say>", instruction="预热"
            ))

        assert len(impulses) == 1
        imp = impulses[0]
        assert imp.logos == "<say>hi</say>"
        assert len(imp.messages) == 1
        body = imp.messages[0].to_content_string()
        assert "<startup>" in body
        assert "预热" in body

    @pytest.mark.asyncio
    async def test_body_makes_it_a_delivery_on_the_buffer_path(self):
        """有正文的 ego signal 是投递, 不是唤醒: 不抢注意力, 输了仲裁也必须留下."""
        from ghoshell_moss.core.blueprint.mindflow import ChallengeMode, Priority

        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleus, new_dolores_ego_signal

        nucleus = DoloresEgoNucleus()
        impulses = []
        async with nucleus:
            nucleus.with_bus(lambda signal: None, impulses.append)
            nucleus.add_signal(new_dolores_ego_signal(
                "the answer", role="mind", description="answer from 1-1",
            ))

        assert len(impulses) == 1
        imp = impulses[0]
        # BACKGROUND: 不加挑战强度, 空闲时才作为初始 attention 赢.
        assert imp.priority == Priority.BACKGROUND
        # notify: 抢占失败时由 mindflow 整个 buffer, 而不是 suppress 掉.
        assert imp.mode == ChallengeMode.notify.value
        assert imp.role == "mind"
        assert imp.description == "answer from 1-1"
        assert [m.to_content_string() for m in imp.messages] == ["the answer"]

    @pytest.mark.asyncio
    async def test_second_delivery_does_not_overwrite_the_first(self):
        """排队, 不是单槽: 两条投递都还没被 raise 时, 后来的不能盖掉前一条."""
        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleus, new_dolores_ego_signal

        nucleus = DoloresEgoNucleus()
        async with nucleus:
            nucleus.with_bus(lambda signal: None, lambda impulse: None)
            nucleus.add_signal(new_dolores_ego_signal("first", role="mind"))
            nucleus.add_signal(new_dolores_ego_signal("second", role="mind"))
            first = nucleus.peek()
            second = nucleus.peek()
            assert nucleus.peek() is None

        assert first is not None and second is not None
        assert [m.to_content_string() for m in first.messages] == ["first"]
        assert [m.to_content_string() for m in second.messages] == ["second"]

    @pytest.mark.asyncio
    async def test_attended_rewrites_to_info(self):
        from ghoshell_moss.core.blueprint.mindflow import Impulse, Priority

        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleus

        nucleus = DoloresEgoNucleus()
        async with nucleus:
            challenge = Impulse(source="dolores_ego_nucleus", priority=Priority.BACKGROUND)
            rewritten = nucleus.attended(challenge)

        assert rewritten is not None
        assert rewritten.priority == Priority.INFO
        assert rewritten.strength == 100
        assert rewritten.priority_strength() == 100
        assert rewritten.messages == []

    @pytest.mark.asyncio
    async def test_hint_passes_through_to_the_impulse(self):
        """signal.hint is not dropped: it rides the impulse into the woken moment."""
        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleus, new_dolores_ego_signal

        nucleus = DoloresEgoNucleus()
        impulses = []
        async with nucleus:
            nucleus.with_bus(lambda signal: None, impulses.append)
            nucleus.add_signal(new_dolores_ego_signal(
                hint="moss_wait_next timeout: no next moment in 30s",
            ))

        assert len(impulses) == 1
        assert impulses[0].hint == "moss_wait_next timeout: no next moment in 30s"

    @pytest.mark.asyncio
    async def test_ignores_foreign_signal(self):
        from ghoshell_moss.core.blueprint.mindflow import Signal

        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleus

        nucleus = DoloresEgoNucleus()
        impulses = []
        async with nucleus:
            nucleus.with_bus(lambda signal: None, impulses.append)
            nucleus.add_signal(Signal(name="some/other"))

        assert impulses == []

    @pytest.mark.asyncio
    async def test_meta_factory_builds_nucleus(self):
        from ghoshell_container import Container

        from ghoshell_moss.ghosts.dolores.nucleus import DoloresEgoNucleus, DoloresEgoNucleusMeta

        nucleus = DoloresEgoNucleusMeta().factory(Container())
        assert isinstance(nucleus, DoloresEgoNucleus)
        assert nucleus.name() == "dolores_ego_nucleus"


class TestDoloresEgoSelfWake:
    """DoloresEgo 的 self-wake gate — articulate flag 决定 turn/start 是否自醒."""

    def _ego(self):
        # gate 路径不触 dsh / 不读 ghost 反参 — ctx/launcher 传最小 dummy 即可.
        return _make_ego(launcher=None)

    @pytest.mark.asyncio
    async def test_turn_start_self_wakes_when_idle(self):
        ego = self._ego()
        emitted = []
        ego.bind_signal_broadcast(emitted.append)
        await ego._on_session_activity(None)  # type: ignore[arg-type]  # gate 不读 event

        assert len(emitted) == 1
        assert emitted[0].name == "dolores/ego"

    @pytest.mark.asyncio
    async def test_turn_start_suppressed_when_articulating(self):
        ego = self._ego()
        emitted = []
        ego.bind_signal_broadcast(emitted.append)
        ego._thinking_event.set()  # 模拟 run 交易进行中 (is_thinking 只读, 直接置 event)
        await ego._on_session_activity(None)  # type: ignore[arg-type]

        assert emitted == []

    @pytest.mark.asyncio
    async def test_turn_start_records_the_in_flight_turn(self):
        """The live cursor is written even while this ghost is driving — a writer inside
        the turn must anchor on it, not on the last completed one."""
        from ghoshell_moss.deepseek_harness.v0_2_0 import event_from_dict

        ego = self._ego()
        ego.bind_signal_broadcast(lambda signal: None)
        ego._thinking_event.set()  # even while articulating, the cursor is the turn's
        await ego._on_session_activity(
            event_from_dict({"type": "turn/start", "seq": 3, "data": {"turn": 3}})
        )

        assert ego._state.turn_in_flight == 3

    @pytest.mark.asyncio
    async def test_turn_end_clears_the_in_flight_cursor(self):
        from ghoshell_moss.deepseek_harness.v0_2_0 import event_from_dict

        ego = self._ego()
        ego._state.turn_in_flight = 3
        await ego._on_turn_end(
            event_from_dict({"type": "turn/end", "seq": 4, "data": {"turn": 3}})
        )

        assert ego._state.turn == 3
        assert ego._state.turn_in_flight is None


class TestDoloresEgoWaitTimeout:
    """wait_next timeout — one-shot timer → losable `dolores/ego` self-wake knock with a hint."""

    def _ego(self, *, launcher=None):
        return _make_ego(launcher=launcher)

    @pytest.mark.asyncio
    async def test_timer_fires_a_knock_carrying_the_hint(self):
        ego = self._ego()
        emitted: list = []
        arrived = asyncio.Event()

        def _broadcast(signal):
            emitted.append(signal)
            arrived.set()

        ego.bind_signal_broadcast(_broadcast)
        ego.arm_wait_timeout(0.01)
        await asyncio.wait_for(arrived.wait(), timeout=2.0)

        assert len(emitted) == 1
        signal = emitted[0]
        assert signal.name == "dolores/ego"
        assert signal.description == "wait_next timeout"
        assert "moss_wait_next timeout" in signal.hint
        assert "0.01s" in signal.hint

    @pytest.mark.asyncio
    async def test_a_new_run_cancels_the_timer(self):
        """A next moment arrived (new thinking run) — the timeout must not knock afterwards."""
        ego = self._ego()
        emitted: list = []
        ego.bind_signal_broadcast(emitted.append)

        ego.arm_wait_timeout(0.05)
        ego.run_thinking(SimpleNamespace())  # a next moment arrived: new thinking run
        await asyncio.sleep(0.12)

        assert emitted == []

    @pytest.mark.asyncio
    async def test_a_pushed_moment_cancels_the_timer(self):
        """A moment pushed mid-run also counts as a next moment arriving."""
        class _Launcher:
            async def call(self, path, payload=None, *, timeout=None):
                return {}

        from ghoshell_moss.core.blueprint.moment import Moment

        ego = self._ego(launcher=_Launcher())
        emitted: list = []
        ego.bind_signal_broadcast(emitted.append)

        ego.arm_wait_timeout(0.05)
        await ego.push_moment(Moment(index=0), "1-1")
        await asyncio.sleep(0.12)

        assert emitted == []

    @pytest.mark.asyncio
    async def test_ego_exit_cancels_the_timer(self):
        ego = self._ego()
        emitted: list = []
        ego.bind_signal_broadcast(emitted.append)

        ego.arm_wait_timeout(0.05)
        await ego.__aexit__(RuntimeError, RuntimeError("test exit"), None)
        await asyncio.sleep(0.12)

        assert emitted == []

    @pytest.mark.asyncio
    async def test_rearming_replaces_the_previous_timer(self):
        ego = self._ego()
        emitted: list = []
        ego.bind_signal_broadcast(emitted.append)

        ego.arm_wait_timeout(0.05)
        ego.arm_wait_timeout(0.01)
        await asyncio.sleep(0.1)

        assert len(emitted) == 1, "only the latest wait_next timer fires"


class TestDoloresEgoCommit:
    """ego 的锚点 commit — 验证期 force_tokens=0 (每 turn commit) 下检查 memento 锚点数据."""

    @staticmethod
    def _turn_end(turn: int):
        from ghoshell_moss.deepseek_harness.v0_2_0 import event_from_dict

        return event_from_dict({"type": "turn/end", "seq": turn, "data": {"turn": turn}})

    @staticmethod
    def _step_end(turn: int, step: int, seq: int):
        from ghoshell_moss.deepseek_harness.v0_2_0 import event_from_dict

        return event_from_dict({"type": "step/end", "seq": seq, "data": {"turn": turn, "step": step}})

    @staticmethod
    def _set_up(tmp_path: Path, *, force_tokens: int = 0, warn_tokens: int = 50_000, lifecycle=None):
        from ghoshell_moss.ghosts.dolores._ego_memento import EgoMementoConfig, EgoMementoManager
        from ghoshell_moss.memento import new_local_memento

        memento = new_local_memento(
            tmp_path / "owner", owner="owner", logger=logging.getLogger("test"),
        )
        memento.__enter__()  # 写块: 进块的线程就是 writer, 测试结束由 GC 释放
        memento.create_branch("main")
        manager = EgoMementoManager(
            connection=_OfflineConnection(), memento=memento,
            config=EgoMementoConfig(force_tokens=force_tokens, warn_tokens=warn_tokens),
        )
        ego = _make_ego(
            launcher=None,  # commit 路径不触 dsh
            memento_manager=manager,
            lifecycle=lifecycle,
        )
        ego._ego_session_id = "s1"
        return ego, memento

    @pytest.mark.asyncio
    async def test_step_end_reaches_the_lifecycle_with_its_log_position(self, tmp_path: Path):
        """step/end 是 per-step 机制的边: 事件必须带上 turn/step 与日志位置 seq."""
        from ghoshell_moss.ghosts.dolores.mindset.ego_lifecycle import StepEndEvent
        from ghoshell_moss.ghosts.dolores.mindset.ego_lifecycle_bus import EgoLifecycleBus

        lifecycle = EgoLifecycleBus()
        ego, _ = self._set_up(tmp_path, lifecycle=lifecycle)
        seen: list[StepEndEvent] = []

        async with lifecycle:
            lifecycle.on_step_end(seen.append)
            await ego._on_step_end(self._step_end(turn=3, step=7, seq=42))
            await lifecycle.wait_all_done(timeout=1.0)

        assert seen == [StepEndEvent(session_id="s1", turn=3, step=7, seq=42)]

    @pytest.mark.asyncio
    async def test_each_turn_commit_span_is_chained(self, tmp_path: Path):
        ego, memento = self._set_up(tmp_path)
        for turn in (1, 2, 3):
            await ego._on_turn_end(self._turn_end(turn))

        metas = [c.metadata for c in memento.get_branch("main").commits()]

        # 每 turn 一锚点, 区间半开平铺: (0,1] (1,2] (2,3] —— 下界逐字抄上一个的 end_turn.
        assert [m["ref"]["start_turn"] for m in metas] == [0, 1, 2]
        assert [m["ref"]["end_turn"] for m in metas] == [1, 2, 3]
        assert [m["ref"].get("end_seq") for m in metas] == [1, 2, 3]
        assert {m["ref"]["session_id"] for m in metas} == {"s1"}

    @pytest.mark.asyncio
    async def test_exit_seals_turns_left_unratified(self, tmp_path: Path):
        """封尾的本职: 阈值没到、有已完成却没被追认的 turn → 退出时补一个锚点."""
        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9)
        await ego._on_turn_end(self._turn_end(1))
        assert memento.get_branch("main").commits() == []  # 阈值远未到 → 不落锚点

        await ego.__aexit__(None, None, None)

        commits = memento.get_branch("main").commits()
        assert len(commits) == 1
        ref = commits[0].metadata["ref"]
        assert (ref["start_turn"], ref["end_turn"]) == (0, 1)
        # 封尾是系统记录: 没有缓存的 final answer 时, 至少 title 说明这是 exit.
        assert memento.get_branch("main").notes()[commits[0].id].message == "exit: graceful shutdown"

    @pytest.mark.asyncio
    async def test_turn_end_hook_runs_after_the_anchor_lands(self, tmp_path: Path):
        """turn/end 钩子 (stop_runtime 的 flag 在此生效) 必须落在本轮记账之后."""
        ego, memento = self._set_up(tmp_path)
        seen: list[int] = []
        ego.set_turn_end_hook(lambda: seen.append(len(memento.get_branch("main").commits())))

        await ego._on_turn_end(self._turn_end(1))

        assert seen == [1]

    @pytest.mark.asyncio
    async def test_exit_adds_nothing_when_already_ratified(self, tmp_path: Path):
        """区间为空 (上一锚点就落在同一个 turn) → 不落空锚点, 也不白跑一次旁路."""
        ego, memento = self._set_up(tmp_path)
        await ego._on_turn_end(self._turn_end(1))
        await ego._on_turn_end(self._turn_end(2))
        before = len(memento.get_branch("main").commits())
        notices = len(ego._notices)

        await ego.__aexit__(None, None, None)

        assert len(memento.get_branch("main").commits()) == before
        assert len(ego._notices) == notices  # 也没有多出"已生成 commit"提醒

    @pytest.mark.asyncio
    async def test_abnormal_exit_does_not_commit(self, tmp_path: Path):
        ego, memento = self._set_up(tmp_path)
        await ego._on_turn_end(self._turn_end(1))
        committed = len(memento.get_branch("main").commits())

        await ego.__aexit__(RuntimeError, RuntimeError("boom"), None)

        # 异常退出不管: 锚点数不变.
        assert len(memento.get_branch("main").commits()) == committed

    @staticmethod
    def _assistant_message(turn: int, *, input_tokens: int, cache_read: int = 0, text: str = ""):
        from ghoshell_moss.deepseek_harness.v0_2_0 import event_from_dict

        message: dict = {"role": "assistant"}
        if text:
            message["content"] = [{"type": "text", "text": text}]
        return event_from_dict({
            "type": "assistant/message", "seq": turn * 10,
            "data": {
                "turn": turn, "step": 1, "message": message,
                "usage": {"inputTokens": input_tokens, "cacheReadTokens": cache_read},
            },
        })

    @pytest.mark.asyncio
    async def test_seed_is_a_baseline_not_uncommitted_conversation(self, tmp_path: Path):
        """首条 usage 是 seed 基线: 重启后的第一轮不该因 instruction+memory 触发锚点."""
        ego, memento = self._set_up(tmp_path, force_tokens=100, warn_tokens=50)
        await ego._on_assistant_message(self._assistant_message(1, input_tokens=10_000))
        await ego._on_turn_end(self._turn_end(1))

        assert ego._growth == 0
        assert memento.get_branch("main").commits() == []
        assert ego._notices == []

    @pytest.mark.asyncio
    async def test_usage_drives_warn_notice_once_per_window(self, tmp_path: Path):
        """增量达 K 写一次 ghost named notice `memento`; 首条只建立基线, 不计入增长."""
        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9, warn_tokens=100)
        await ego._on_assistant_message(self._assistant_message(1, input_tokens=80, cache_read=70))
        assert ego._growth == 0  # seed 基线
        await ego._on_turn_end(self._turn_end(1))
        assert memento.get_branch("main").commits() == []  # 未到 T, 不落锚点
        assert ego.memento_notice() is None

        # 窗口 200 → 增量 50, 未到 K.
        await ego._on_assistant_message(self._assistant_message(2, input_tokens=200))
        await ego._on_turn_end(self._turn_end(2))
        assert ego._growth == 50
        assert ego.memento_notice() is None

        # 窗口 300 → 增量 150 ≥ K → 写一次; 同窗口再涨也只写一次 (状态已经在那).
        await ego._on_assistant_message(self._assistant_message(3, input_tokens=300))
        await ego._on_turn_end(self._turn_end(3))
        warn = ego.memento_notice()
        assert warn is not None and warn.startswith("warn: 150 tokens uncommitted"), warn
        assert "commit at a natural boundary" in warn

        await ego._on_assistant_message(self._assistant_message(4, input_tokens=400))
        await ego._on_turn_end(self._turn_end(4))
        assert ego.memento_notice() == warn

    @pytest.mark.asyncio
    async def test_commit_writes_committed_named_notice(self, tmp_path: Path):
        """落锚后 named notice `memento` 给出 committed at <coord> (含 turn 与时间)."""
        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9)
        await ego._on_assistant_message(self._assistant_message(1, input_tokens=10_000))
        await ego._on_turn_end(self._turn_end(1))
        await ego.commit_anchor(note="a span")
        assert ego.memento_notice() is None  # queued model commit shows in its receipt only
        await ego._on_turn_end(self._turn_end(2))
        line = ego.memento_notice()
        assert line is not None and line.startswith("committed at 1-1 (turn 2, "), line
        assert ego._last_anchor_coord == "1-1"

    @pytest.mark.asyncio
    async def test_warn_notice_names_the_last_anchor_read_from_memento(self, tmp_path: Path):
        """warn 的 `since <coord>` 来自 memento branch tip, 不是只靠本 session 的记忆."""
        ego, memento = self._set_up(tmp_path, force_tokens=100, warn_tokens=150_000)
        await ego._on_assistant_message(self._assistant_message(1, input_tokens=10))
        await ego._on_assistant_message(self._assistant_message(2, input_tokens=260))
        await ego._on_turn_end(self._turn_end(2))
        assert len(memento.get_branch("main").commits()) == 1
        # a fresh session: it has committed nothing yet, but the tip is still on memento
        ego._memento_manager.config.force_tokens = 10 ** 9
        ego._last_anchor_coord = ""
        ego._memento_notice_line = None
        ego._growth = 150_000
        ego._warned = False
        await ego._on_turn_end(self._turn_end(3))
        line = ego.memento_notice()
        assert line is not None and line.startswith("warn: 150k tokens uncommitted since 1-1"), line

    @pytest.mark.asyncio
    async def test_hard_limit_requests_turn_cut_and_compacts_with_tail(self, tmp_path: Path):
        """turn 中窗口撞到 compact_tokens → 标 hard abort + pending compact + 下一帧自开."""
        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9)
        ego._memento_manager.config.compact_tokens = 800_000
        ego._memento_manager.config.compact_warn_tokens = 450_000
        await ego._on_assistant_message(self._assistant_message(1, input_tokens=100))
        await ego._on_assistant_message(self._assistant_message(2, input_tokens=800_000))
        assert ego.hard_abort_requested() is True
        assert ego._pending_compact is True and ego._compact_hard is True
        assert ego.fold_wants_next_frame() is True

    @pytest.mark.asyncio
    async def test_usage_drives_force_commit_and_resets_window(self, tmp_path: Path):
        """增量达 T 强制落锚; 提交后增量归零, 下一笔从零重新预算 (不是按绝对窗口)."""
        ego, memento = self._set_up(tmp_path, force_tokens=200, warn_tokens=100)
        await ego._on_assistant_message(self._assistant_message(1, input_tokens=250))
        assert ego._growth == 0  # 首条 = seed 基线

        # 窗口 500 → 增量 250 ≥ T → turn/end 强制.
        await ego._on_assistant_message(self._assistant_message(2, input_tokens=500))
        await ego._on_turn_end(self._turn_end(2))
        commits = memento.get_branch("main").commits()
        assert len(commits) == 1
        assert commits[0].metadata["ref"]["end_turn"] == 2
        assert ego._growth == 0  # 提交后归零

        # 窗口 600 → 增量 100, 不足 T; 预算看增量, 不看"绝对窗口还剩多少".
        await ego._on_assistant_message(self._assistant_message(3, input_tokens=600))
        await ego._on_turn_end(self._turn_end(3))
        assert len(memento.get_branch("main").commits()) == 1
        assert ego._growth == 100

        # 窗口 800 → 增量再 200 ≥ T, 区间接续 (2,4].
        await ego._on_assistant_message(self._assistant_message(4, input_tokens=800))
        await ego._on_turn_end(self._turn_end(4))
        commits = memento.get_branch("main").commits()
        assert len(commits) == 2
        assert (commits[1].metadata["ref"]["start_turn"], commits[1].metadata["ref"]["end_turn"]) == (2, 4)

    @pytest.mark.asyncio
    async def test_manual_commit_waits_for_the_turn_boundary(self, tmp_path: Path):
        """轮中登记的手动 commit 不立即落地 —— 等 turn/end, 边界才切得对."""
        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9)
        receipt = await ego.commit_anchor("the note")
        assert "queued" in receipt
        assert memento.get_branch("main").commits() == []

        await ego._on_turn_end(self._turn_end(1))
        branch = memento.get_branch("main")
        commits = branch.commits()
        assert len(commits) == 1
        assert (commits[0].metadata["ref"]["start_turn"], commits[0].metadata["ref"]["end_turn"]) == (0, 1)
        assert branch.notes()[commits[0].id].message == "the note"

    @pytest.mark.asyncio
    async def test_second_manual_note_updates_the_pending_one(self, tmp_path: Path):
        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9)
        await ego.commit_anchor("first")
        receipt = await ego.commit_anchor("second")
        assert "updated" in receipt

        await ego._on_turn_end(self._turn_end(1))
        branch = memento.get_branch("main")
        assert branch.notes()[branch.commits()[0].id].message == "second"

    @pytest.mark.asyncio
    async def test_manual_note_is_stripped_at_intake(self, tmp_path: Path):
        """CTML 的 note 从 tag body 过来会带前导换行; 收的时候就 strip, 存下来的是标题."""
        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9)
        await ego.commit_anchor("\n\n  the note  ")

        await ego._on_turn_end(self._turn_end(1))
        branch = memento.get_branch("main")
        assert branch.notes()[branch.commits()[0].id].message == "the note"

    @pytest.mark.asyncio
    async def test_replan_commit_requests_a_no_tail_compact(self, tmp_path: Path):
        """replan 的 note 落地之后, 下一 run 的压缩切在它自己的 end_turn 上 —— 整段不留."""
        ego, _ = self._set_up(tmp_path, force_tokens=10 ** 9)
        await ego.commit_anchor("replan: the next frame\n\nopen: x", replan=True)

        await ego._on_turn_end(self._turn_end(1))

        assert ego._pending_compact is True
        assert ego._compact_no_tail is True

    @pytest.mark.asyncio
    async def test_exit_note_is_a_system_record(self, tmp_path: Path):
        """优雅退出: title 是 exit op, body 是运行时缓存的 last final answer."""
        from ghoshell_moss.memento import CommitMessage

        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9)
        await ego._on_assistant_message(
            self._assistant_message(1, input_tokens=100, text="the last answer")
        )
        await ego._on_turn_end(self._turn_end(1))
        await ego.__aexit__(None, None, None)

        branch = memento.get_branch("main")
        commits = branch.commits()
        assert len(commits) == 1
        message = branch.notes()[commits[0].id].message
        assert message == "exit: graceful shutdown\n\nthe last answer"
        parsed = CommitMessage.parse(message)
        assert (parsed.op, parsed.content, parsed.body) == ("exit", "graceful shutdown", "the last answer")

    @pytest.mark.asyncio
    async def test_pending_manual_note_lands_at_exit(self, tmp_path: Path):
        ego, memento = self._set_up(tmp_path, force_tokens=10 ** 9)
        await ego._on_turn_end(self._turn_end(1))  # no threshold commit; the span stays open
        await ego.commit_anchor("manual note")
        await ego.__aexit__(None, None, None)

        branch = memento.get_branch("main")
        commits = branch.commits()
        assert len(commits) == 1
        assert branch.notes()[commits[0].id].message == "manual note"

    @staticmethod
    def _request_header(turn: int, *, provider: str, model: str, effort: str = ""):
        from ghoshell_moss.deepseek_harness.v0_2_0 import event_from_dict

        config = {"provider": provider, "model": model}
        if effort:
            config["reasoningEffort"] = effort
        return event_from_dict({
            "type": "request/header", "seq": turn * 10,
            "data": {
                "header": {"config": config},
                "reason": "change",
            },
        })

    @pytest.mark.asyncio
    async def test_first_request_header_queues_identity_notice(self, tmp_path: Path):
        """首次观测必发: 思考档决定交互礼仪, 模型开局就得知道自己在哪一档."""
        ego, _ = self._set_up(tmp_path)
        assert ego._notices == []

        await ego._on_request_header(self._request_header(1, provider="deepseek", model="m", effort="off"))

        notices = [n for n in ego._notices if n.meta.tag == "model_notice"]
        assert len(notices) == 1
        text = notices[0].to_content_string()
        assert "deepseek" in text and "m" in text
        assert "off" in text
        assert "directly" in text  # off 的礼仪提示

    @pytest.mark.asyncio
    async def test_unchanged_header_queues_nothing(self, tmp_path: Path):
        """同一身份重复上报不重复排队."""
        ego, _ = self._set_up(tmp_path)
        await ego._on_request_header(self._request_header(1, provider="deepseek", model="m", effort="high"))
        await ego._on_request_header(self._request_header(2, provider="deepseek", model="m", effort="high"))

        assert len([n for n in ego._notices if n.meta.tag == "model_notice"]) == 1

    @pytest.mark.asyncio
    async def test_effort_change_queues_notice_naming_previous(self, tmp_path: Path):
        """思考档切换 → 再排一条, 并点明从哪一档变来 (礼仪随之切换)."""
        ego, _ = self._set_up(tmp_path)
        await ego._on_request_header(self._request_header(1, provider="deepseek", model="m", effort="high"))
        await ego._on_request_header(self._request_header(2, provider="deepseek", model="m", effort="max"))

        notices = [n for n in ego._notices if n.meta.tag == "model_notice"]
        assert len(notices) == 2
        text = notices[1].to_content_string()
        assert "high" in text and "max" in text
        assert "changed" in text

    @pytest.mark.asyncio
    async def test_identity_notice_drains_into_enter_payload(self, tmp_path: Path):
        """notice 经每帧 enter 排空 — 模型在下一轮思考里看到自己的身份."""
        ego, _ = self._set_up(tmp_path)
        await ego._on_request_header(self._request_header(1, provider="deepseek", model="m", effort="low"))

        drained = ego._drain_notices()

        assert len(drained) == 1
        assert "deepseek" in drained[0]
        assert ego._notices == []  # 排空后不残留


class TestTurnEndClassification:
    """turn/end → 要不要显式退出 thinking 的判定表 (纯函数, 不依赖替身).

    这是 cancel 治理的判据面: 自然收线绝不动 attention, 中断类才 abort —— 唯一例外是 cause 属于我们自己
    的 hook cancel (moss_react / moss_wait_next / moss_reasoning 自己收的轮), 身体在返回结果前已 drain.
    2026-10-04 D04 的教训: 判据曾经挂在 turn 号上, 于是每一个 react 轮都被算成"自己人", 人点的
    aborted/user 被一起豁免, 41.3 秒语音全量播完. 端到端行为 (语音是否真停) 归
    features/regressions/dolores-ghost-prototype TC-003, 不在单测里.
    """

    @staticmethod
    def _end(kind: str, turn: int = 7, cause=None):
        from ghoshell_moss.deepseek_harness.v0_2_0 import TurnEnd, TurnEndReason
        return TurnEnd(turn=turn, reason=TurnEndReason(kind=kind, reason=cause))

    @staticmethod
    def _cause(kind: str, reason: str = ""):
        from ghoshell_moss.deepseek_harness.v0_2_0 import AgentCancelCause
        return AgentCancelCause(kind=kind, reason=reason or None)

    def test_natural_ends_do_not_touch_the_body(self):
        from ghoshell_moss.ghosts.dolores._run import _turn_end_abort_reason
        assert _turn_end_abort_reason(self._end("completed")) is None
        assert _turn_end_abort_reason(self._end("max-tokens")) is None

    def test_unknown_kind_is_treated_as_natural(self):
        from ghoshell_moss.ghosts.dolores._run import _turn_end_abort_reason
        assert _turn_end_abort_reason(self._end("something-new-from-dsh")) is None

    def test_interruption_kinds_abort_with_a_reason(self):
        from ghoshell_moss.ghosts.dolores._run import _turn_end_abort_reason
        assert _turn_end_abort_reason(self._end("aborted")) == "turn/end aborted"
        assert _turn_end_abort_reason(self._end("interrupted")) == "turn/end interrupted"
        assert _turn_end_abort_reason(self._end("blocked")) == "turn/end blocked"
        assert _turn_end_abort_reason(self._end("error")) == "turn/end error"

    def test_cause_rides_along_when_dsh_provides_one(self):
        from ghoshell_moss.ghosts.dolores._run import _turn_end_abort_reason
        assert _turn_end_abort_reason(
            self._end("aborted", cause=self._cause("user"))
        ) == "turn/end aborted (user)"
        assert _turn_end_abort_reason(
            self._end("blocked", cause=self._cause("user"))
        ) == "turn/end blocked (user)"

    def test_our_own_hook_cancel_is_not_an_interruption(self):
        """cause=hook: moss_react / moss_wait_next / moss_reasoning 自己收的轮 — 不得 abort."""
        from ghoshell_moss.ghosts.dolores._run import _turn_end_abort_reason
        assert _turn_end_abort_reason(
            self._end("aborted", cause=self._cause("hook", "moss cancel_turn"))
        ) is None
        assert _turn_end_abort_reason(self._end("blocked", cause=self._cause("hook"))) is None

    def test_error_wins_over_a_hook_cause(self):
        """故障优先: 即便这轮也被我们标过收轮, 运行时错误仍然要 abort (否则自续成环)."""
        from ghoshell_moss.ghosts.dolores._run import _turn_end_abort_reason
        assert _turn_end_abort_reason(
            self._end("error", cause=self._cause("hook"))
        ) == "turn/end error (hook)"


class TestDoloresEgoClosePreviousSessions:
    """close_previous_sessions — 一个活着的 Ψ, 其余归档; 最近 K 个先改成 Ω."""

    class _Launcher:
        def __init__(self, sessions, *, archived=(), fail_list=False):
            self.sessions = sessions
            self.archived = set(archived)
            self.fail_list = fail_list
            self.renamed: list[tuple[str, str]] = []
            self.archived_calls: list[str] = []

        async def list_sessions(self):
            if self.fail_list:
                raise RuntimeError("dsh down")
            return self.sessions

        async def archived_session_ids(self):
            return set(self.archived)

        async def rename_session(self, session_id: str, title: str) -> None:
            self.renamed.append((session_id, title))

        async def archive_session(self, session_id: str) -> None:
            self.archived_calls.append(session_id)

    @staticmethod
    def _ego(launcher, *, k: int = 10):
        from ghoshell_moss.ghosts.dolores._ego import DoloresEgoConfig

        return _make_ego(
            launcher=launcher,
            ctx=_ego_context(project_home=Path("/proj")),
            config=DoloresEgoConfig(session_archive_rename_k=k),
        )

    @staticmethod
    def _summary(sid: str, title: str | None, updated_at: int, *, cwd: str = "/proj"):
        from ghoshell_moss.deepseek_harness.v0_2_0 import SessionSummary

        return SessionSummary(
            sessionId=sid,
            updatedAt=updated_at,
            cwd=cwd,
            projections=None if title is None else {"values": {"title": title}},
        )

    def test_closes_only_the_psi_sessions_of_this_project(self):
        launcher = self._Launcher(
            [
                self._summary("s1", "Ψ · 26-11-12 16:56:52", 300),
                self._summary("s2", "Ψ · 26-11-12 15:57:56", 200),
                self._summary("s3", "some hand-named session", 100),
                self._summary("s4", "Ψ · 26-11-11 10:00:00", 50, cwd="/elsewhere"),
                self._summary("s5", "Ω · 26-11-10 09:00–10:00", 10),
            ],
            archived={"s5"},
        )
        asyncio.run(self._ego(launcher).close_previous_sessions())

        assert launcher.archived_calls == ["s1", "s2"]
        assert [sid for sid, _ in launcher.renamed] == ["s1", "s2"]
        assert all(title.startswith("Ω · ") for _, title in launcher.renamed)
        assert launcher.renamed[0][1].startswith("Ω · 26-11-12 16:56")

    def test_only_the_freshest_k_get_an_omega_title(self):
        launcher = self._Launcher(
            [
                self._summary("s1", "Ψ · 26-11-12 16:56:52", 300),
                self._summary("s2", "Ψ · 26-11-12 15:57:56", 200),
                self._summary("s3", "Ψ · 26-11-12 11:51:19", 100),
            ]
        )
        asyncio.run(self._ego(launcher, k=1).close_previous_sessions())

        assert [sid for sid, _ in launcher.renamed] == ["s1"]
        assert launcher.archived_calls == ["s1", "s2", "s3"]

    def test_an_unreachable_dsh_does_not_block_boot(self):
        launcher = self._Launcher([], fail_list=True)
        asyncio.run(self._ego(launcher).close_previous_sessions())
        assert launcher.archived_calls == []

    def test_omega_title_keeps_one_day_and_two_days_apart(self):
        from datetime import datetime

        from ghoshell_moss.ghosts.dolores._ego import _closed_session_title

        def ms(y, mo, d, h, mi):
            return int(datetime(y, mo, d, h, mi).timestamp() * 1000)

        assert (
            _closed_session_title("Ψ · 26-11-12 16:27:05", ms(2026, 11, 12, 16, 56))
            == "Ω · 26-11-12 16:27–16:56"
        )
        assert (
            _closed_session_title("Ψ · 26-11-11 22:43:32", ms(2026, 11, 12, 3, 35))
            == "Ω · 26-11-11 22:43–26-11-12 03:35"
        )

    def test_a_failed_rename_does_not_skip_the_archive(self):
        class FlakyRename(self._Launcher):
            async def rename_session(self, session_id: str, title: str) -> None:
                raise RuntimeError("v3 session cannot be loaded for rename")

        launcher = FlakyRename([self._summary("s1", "Ψ · 26-11-12 16:56:52", 300)])
        asyncio.run(self._ego(launcher).close_previous_sessions())

        assert launcher.archived_calls == ["s1"]


class _RecordingObserver:
    """The epoch boundary's observer face — records providers and their products."""

    def __init__(self):
        self.context_funcs: dict = {}
        self.epochs = 0
        self.contexts: list[dict] = []

    def with_epoch_context(self, key, func):
        self.context_funcs[key] = func

    def new_epoch(self):
        self.epochs += 1
        self.contexts.append({key: list(func()) for key, func in self.context_funcs.items()})


class TestDoloresEgoCognitionEpoch:
    """The epoch boundary belongs to the ego: compact → memento render → journal refresh → new_epoch."""

    @pytest.mark.asyncio
    async def test_first_epoch_registers_memento_and_supplement(self):
        from types import SimpleNamespace

        manager = _FakeCompactManager()
        ego = _compact_ego(memento_manager=manager, launcher=None)
        observer = _RecordingObserver()

        await ego.prepare_cognition(SimpleNamespace(observer=observer))

        assert ego._epoch_opened is True
        assert observer.epochs == 1
        assert observer.contexts[0]["memento"]  # rendered from the manager
        assert observer.contexts[0]["supplement"] == []
        assert manager.view_calls == [None]

    @pytest.mark.asyncio
    async def test_leftover_compact_opens_epoch_with_its_memento_and_supplement(self):
        from types import SimpleNamespace

        from ghoshell_moss.ghosts.dolores._ego import CompactOutcome
        from ghoshell_moss.message import Message

        ego = _compact_ego(memento_manager=_FakeCompactManager(), launcher=None)
        ego._compact_outcome = CompactOutcome(
            memento=Message.new(tag="memento").with_content("cut view"),
            supplement=[Message.new(tag="transcript").with_content("last span")],
        )
        observer = _RecordingObserver()

        await ego.prepare_cognition(SimpleNamespace(observer=observer))

        assert observer.epochs == 1
        memento_text = "".join(m.to_content_string() for m in observer.contexts[0]["memento"])
        supplement_text = "".join(m.to_content_string() for m in observer.contexts[0]["supplement"])
        assert "cut view" in memento_text
        assert "last span" in supplement_text


class TestDoloresEgoWaitExpect:
    """wait_next 的 expectation 在下一条 thinking 帧里以 <expect> notice 送达一次."""

    class _Launcher:
        def __init__(self):
            self.calls = []

        async def call(self, path, payload=None, *, timeout=None):
            self.calls.append((path, payload))
            return {}

    @staticmethod
    def _thinking():
        from ghoshell_moss.core.blueprint.moment import Moment

        return SimpleNamespace(
            moment=Moment(index=0),
            observer=SimpleNamespace(
                epoch=SimpleNamespace(id="0", index=0, context={}, baseline={}),
            ),
            effort=lambda: "",
        )

    @pytest.mark.asyncio
    async def test_expect_rides_the_next_frame_once(self):
        launcher = self._Launcher()
        ego = _make_ego(launcher=launcher)

        ego.set_wait_expect("thirdgerb 回话")
        await ego.enter_thinking(self._thinking(), 1)

        notices = launcher.calls[0][1]["notices"]
        assert len(notices) == 1
        assert "<expect>" in notices[0] and "thirdgerb 回话" in notices[0]

        await ego.enter_thinking(self._thinking(), 2)
        assert all("expect" not in n for n in launcher.calls[1][1]["notices"])


class TestGhostContextSnapshot:
    """ghost/context 的数值翻译: 从最近一次 usage + compact_tokens 算出 GhostContext."""

    @staticmethod
    def _ego(compact_tokens: int = 600_000):
        ego = _make_ego()
        ego._memento_manager.config = SimpleNamespace(compact_tokens=compact_tokens)
        return ego

    def test_context_snapshot_translates_usage(self):
        from ghoshell_moss.core.blueprint.ghost_events import GhostContext

        ego = self._ego()
        assert ego.context_snapshot() is None  # no usage yet
        ego._last_usage = SimpleNamespace(
            inputTokens=53_000, cacheReadTokens=312_000,
            cacheWriteTokens=12_000, outputTokens=2_100,
        )
        ctx = ego.context_snapshot()
        assert isinstance(ctx, GhostContext)
        assert (ctx.window, ctx.used, ctx.percent) == (600_000, 365_000, 60.8)
        assert ctx.cache_read == 312_000 and ctx.cache_write == 12_000 and ctx.output == 2_100
        assert ctx.compact_at == 600_000 and ctx.soon is False
        assert "61%" in ctx.content and "365k / 600k" in ctx.content
        assert "compact at 600k" in ctx.content and "235k left" in ctx.content

    @pytest.mark.asyncio
    async def test_context_cache_hit_is_epoch_cumulative(self):
        """cache hit 按本 epoch 累计算: 冷启动不该一上来就 100%."""
        from ghoshell_moss.deepseek_harness.v0_2_0 import event_from_dict

        def event(turn: int, input_tokens: int, cache_read: int):
            return event_from_dict({
                "type": "assistant/message", "seq": turn * 10,
                "data": {
                    "turn": turn, "step": 1, "message": {"role": "assistant"},
                    "usage": {"inputTokens": input_tokens, "cacheReadTokens": cache_read},
                },
            })

        ego = self._ego()
        await ego._on_assistant_message(event(1, input_tokens=40_000, cache_read=10_000))
        assert "cache hit 20%" in ego.context_snapshot().content
        await ego._on_assistant_message(event(2, input_tokens=100, cache_read=49_900))
        assert "cache hit 60%" in ego.context_snapshot().content

    def test_context_soon_when_at_threshold_or_pending(self):
        ego = self._ego()
        ego._last_usage = SimpleNamespace(inputTokens=600_000, cacheReadTokens=0)
        assert ego.context_snapshot().soon is True
        ego._last_usage = SimpleNamespace(inputTokens=100, cacheReadTokens=0)
        assert ego.context_snapshot().soon is False
        ego._pending_compact = True
        assert ego.context_snapshot().soon is True

    def test_compact_disabled_still_reports_tokens(self):
        ego = self._ego(compact_tokens=0)
        ego._last_usage = SimpleNamespace(inputTokens=1_000, cacheReadTokens=500)
        ctx = ego.context_snapshot()
        assert ctx.window == 0 and ctx.percent == 0.0
        assert "compact disabled" in ctx.content
        assert "1.5k tokens" in ctx.content

    def test_take_compacted_context_is_one_shot(self):
        ego = self._ego()
        ego._compacted_context = ego._compacted_context_event()
        ctx = ego.take_compacted_context()
        assert ctx is not None and "compacted" in ctx.content and ctx.used == 0
        assert ego.take_compacted_context() is None

    def test_context_soon_uses_compact_warn_tokens(self):
        ego = self._ego()
        ego._memento_manager.config = SimpleNamespace(
            compact_tokens=800_000, compact_warn_tokens=450_000)
        ego._last_usage = SimpleNamespace(inputTokens=449_000, cacheReadTokens=0)
        assert ego.context_snapshot().soon is False
        ego._last_usage = SimpleNamespace(inputTokens=450_000, cacheReadTokens=0)
        assert ego.context_snapshot().soon is True
        assert "over soft limit, 350k left to hard limit" in ego.context_snapshot().content

    def test_context_notice_baseline_soon_and_compacted(self):
        ego = self._ego()
        ego._memento_manager.config = SimpleNamespace(
            compact_tokens=800_000, compact_warn_tokens=450_000)
        ego._last_usage = SimpleNamespace(inputTokens=42_000, cacheReadTokens=0)
        assert ego._compose_context_notice() == "context: 42k / 800k (5%)"
        # baseline names the last compact when one happened before
        ego._last_compact_coord = "1-1211"
        ego._last_compact_kind = "auto"
        assert "last compact at 1-1211 (auto)" in ego._compose_context_notice()
        # crossing the soft threshold writes the one-line hint (no forced compaction)
        ego._last_usage = SimpleNamespace(inputTokens=450_000, cacheReadTokens=0)
        line = ego._compose_context_notice()
        assert "450k / 800k (56%)" in line and "compact soon" in line
        assert 'memento:commit(op="replan")' in line
        # right after a compact the new epoch opens with the compacted line
        ego._last_compact_kind = "manual"
        ego._compacted_context = ego._compacted_context_event()
        line = ego._compose_context_notice()
        assert line.startswith("context: compacted at 1-1211 (manual)")
        assert "reread the fold" in line

    @pytest.mark.asyncio
    async def test_idle_warm_ping_calls_the_injected_tasks(self):
        from types import SimpleNamespace

        ego = _make_ego()
        ego._ego_session_id = "s1"
        ego._last_turn = 3
        ego._last_turn_seq = 42
        seen = []

        class _Tasks:
            async def ping(self, anchor):
                seen.append(anchor)
                return ""

        ego._ping_tasks = _Tasks()
        await ego._warm_ping()
        assert len(seen) == 1
        assert seen[0].session_id == "s1" and seen[0].seq == 42

    def test_idle_replan_signal_requires_over_soft_and_enough_pings(self):
        sent = []
        ego = _make_ego()
        ego._memento_manager.config = SimpleNamespace(
            compact_tokens=800_000, compact_warn_tokens=450_000, idle_replan_pings=2)
        ego.bind_signal_broadcast(sent.append)
        ego._window_size = 450_000
        ego._idle_pings = 1
        ego._maybe_signal_idle_replan()
        assert sent == []
        ego._idle_pings = 2
        ego._maybe_signal_idle_replan()
        assert len(sent) == 1
        assert "replan" in sent[0].messages[0].contents[0]["text"]
        # only once per idle stretch
        ego._maybe_signal_idle_replan()
        assert len(sent) == 1
        ego._window_size = 100_000
        ego._idle_replan_sent = False
        ego._maybe_signal_idle_replan()
        assert len(sent) == 1
