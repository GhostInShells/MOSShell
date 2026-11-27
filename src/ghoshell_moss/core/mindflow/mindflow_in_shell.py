from abc import ABC, abstractmethod
import asyncio
import contextlib
from typing import Callable, Iterable
from typing_extensions import Self

from ghoshell_container import IoCContainer
from ghoshell_moss.core.concepts.shell import MOSShell
from ghoshell_moss.core.blueprint.mindflow import (
    Mindflow, Thinking, Action, Signal, StatementExitedException,
    NucleusMeta
)
from ghoshell_moss.core.blueprint.moment import Moment
from ghoshell_moss.core.blueprint.shell_trajectory import MShellTrajectory
from ghoshell_moss.core.concepts.errors import FatalError, InterpretError
from ghoshell_moss.core.concepts.shell import InterpreterKind
from ghoshell_moss.core.concepts.interpreter import Interpretation
import logging

__all__ = ["MindflowInShell"]


class MindflowInShell(ABC):
    """ Mindflow 三循环的标准装线逻辑. """

    @property
    @abstractmethod
    def mindflow(self) -> Mindflow:
        ...

    # ── 生命周期 ──────────────────────────────────

    @abstractmethod
    async def __aenter__(self) -> Self:
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        ...

    @abstractmethod
    def _collect_nuclei_metas(self) -> Iterable[NucleusMeta]:
        ...

    @property
    @abstractmethod
    def logger(self) -> logging.Logger:
        ...

    @property
    @abstractmethod
    def container(self) -> IoCContainer:
        ...

    @property
    @abstractmethod
    def shell_trajectory(self) -> MShellTrajectory:
        ...

    @abstractmethod
    def _when_signal_added(self, callback: Callable[[Signal], None]):
        ...

    @property
    @abstractmethod
    def shell(self) -> MOSShell:
        ...

    @abstractmethod
    async def _refresh_shell(self) -> None:
        ...

    @abstractmethod
    def _is_thinking_gated(self) -> bool:
        ...

    async def _approve_logos(self, logos: str) -> tuple[bool, str]:
        """gated 模式下裁决完整 logos. 返回 (approved, message). 默认放行。"""
        return (True, '')

    @abstractmethod
    async def _articulate_from_thinking(self, thinking: Thinking) -> None:
        ...

    @abstractmethod
    async def _fire_interpreter_result(
            self,
            interpretation: Interpretation
    ) -> None:
        ...

    @abstractmethod
    async def _enter_async_context(self, manager: contextlib.AbstractAsyncContextManager) -> None:
        """把 async context manager 注册到宿主生命周期, 保证退出时反卷.

        mindflow 的启动/关闭由此装线进宿主的 exit stack, 使错误/任务取消之外的
        正常关闭路径也能确定性触发 mindflow.__aexit__.
        """
        ...

    def _on_mindflow_loop_task(self, future: asyncio.Future, *, name: str | None = None) -> None:
        pass

    def _on_thinking_start(self, thinking: Thinking) -> None:
        pass

    def _on_thinking_exited(self, thinking: Thinking, err: BaseException | None) -> None:
        pass

    def _on_logos_delta(self, delta: str) -> None:
        pass

    def _on_interrupt_clear(self, thinking: Thinking) -> None:
        """interrupt 协议触发 shell.clear 前回调 — 观测挂点, 与 stop_reason 的 clear 区分."""
        pass

    def _on_mindflow_error(self, error: BaseException | str) -> None:
        pass

    # 连续 interpret error 阈值 — 达到后不再签发自愈帧, 避免模型反复吐错误 ctml 时空转.
    # N=2: 模型 (deepseek v4.1 家族) 常碎碎念"我错在哪", 第二帧仍错; 第三帧预期不会更好.
    # 类属性作默认; 运行期计数写实例属性, 不污染类.
    _interpret_failure_limit: int = 2
    _interpret_failure_count: int = 0

    def _note_interpret_failure(self, error: Exception | None) -> bool:
        """记录一次 interpret error; 返回异常计数是否在预期范围内 (未达阈值则签发自愈帧)."""
        if error:
            self._interpret_failure_count += 1
        else:
            self._interpret_failure_count = 0
        if self._interpret_failure_count > 0:
            self.logger.warning(
                "interpret failure count %d/%d on error: %s",
                self._interpret_failure_count, self._interpret_failure_limit, error,
            )
        return self._interpret_failure_count <= self._interpret_failure_limit

    async def _wire_mindflow(self) -> None:
        container = self.container
        mindflow = self.mindflow
        for nucleus_meta in self._collect_nuclei_metas():
            try:
                nucleus = nucleus_meta.factory(container)
            except NotImplementedError:
                self.logger.warning(
                    "%r nucleus %s is a stub (NotImplementedError), skipping",
                    self, nucleus_meta.name(),
                )
                continue
            except Exception as e:
                self.logger.exception(
                    "%r failed to create nucleus %s, skipping on errr: %s",
                    self, nucleus_meta.name(), e,
                )
                continue
            mindflow.with_nucleus(nucleus, override=True)

        # session signal → mindflow 路由.
        # zenoh 存活周期比 ghost/mindflow 长, 关闭期间 session 仍可能收到信号,
        # 所以闭包内检查 mindflow.is_running() 做兜底丢弃.
        def _route_signal_to_mindflow(signal: Signal):
            if mindflow.is_running():
                try:
                    mindflow.add_signal(signal)
                except Exception:
                    # 信号入口是**没有兜底**的一环: 这里的异常会直接漏进调用方 (session 的
                    # 信号接收链路), 而此前一句日志都没有 — 一次"信号进来后引擎安静停摆"
                    # 因此完全不可归因 (2026-10-13 11:37 的判据)。
                    # 只补日志、不吞异常: 行为不变, 复现路径不变。
                    self.logger.exception(
                        "routing signal to mindflow failed: %r", signal
                    )
                    raise

        # mindflow 装线 shell trajectory, 注册观测函数.
        def _on_moments_observing(moment: Moment) -> None:
            frame = self.shell_trajectory.pop_frame()
            if moment.previous is not None:
                # 将轨迹中保存的数据作为回声插入.
                messages = frame.project(with_dynamic=False)
                moment.previous.add_echoes(messages, frame.need_observe)
                # 不在这里再赋值 need_observe: add_echoes 已在 frame.need_observe 为真时置位,
                # 且从不清除; 而无条件赋值会把这**同一轮里别人写下的**标记抹成 False —
                # run 收尾的回声帧 (以及 abort_thinking 的自愈) 正是在这一轮内写的,
                # 它们会被这一行吃掉, 于是下一帧读 previous.need_observe 永远是 false。
                moment.with_dynamic_context("ShellTrajectoryDynamicContext", frame.dynamic_context_messages())

        def _notify_moments_need_observe(e):
            # 仅仅通知观测应该发生. 真实的观测数据, 会在 moment 创建时回调构建.
            mindflow.moments.add_echoes([], need_observe=True)

        # 注册回调, 当发生 observe 事件时, 通知 mindflow observer.
        self.shell_trajectory.when_need_observe(_notify_moments_need_observe)
        # 注册回调, 当 observer 触发观察动作时, 更新数据.
        mindflow.moments.on_moment_created(_on_moments_observing)
        # 反向绑定: moments.new_epoch → trajectory.new_epoch (刷新 baseline 快照).
        # 先 on_epoch_creating (刷新) 再 with_epoch_baseline (从已刷新 baseline 产字符串).
        mindflow.moments.on_epoch_creating(lambda _epoch: self.shell_trajectory.new_epoch())
        # epoch 起点全量 facade 走 baseline 槽位 (非 supplement): facade 是 shell 表面,
        # 不是开场增补. 首帧 diff 与之同源, 天然去重.
        mindflow.moments.with_epoch_baseline(
            "facade",
            lambda: self.shell_trajectory.epoch_start_point(refresh=False),
        )

        # mindflow 生命周期装线到宿主 exit stack: 启动由宿主保证, 关闭确定性反卷.
        await self._enter_async_context(mindflow)

        # 三循环托管给 matrix. mindflow 自身的内部循环已由 __aenter__ 启动,
        # 宿主只消费 thinking/action 两个生产循环.
        self._on_mindflow_loop_task(asyncio.create_task(self._thinking_loop()), name="mindflow_thinking_loop")
        self._on_mindflow_loop_task(asyncio.create_task(self._action_loop()), name="mindflow_action_loop")
        # 等待应该发生在循环外侧.
        await self.mindflow.wait_started()
        # ignore any signals before started
        self._when_signal_added(_route_signal_to_mindflow)

    # ── 三循环 ────────────────────────────────────

    async def _thinking_loop(self) -> None:
        """queue → ghost.articulate(articulator) → send_nowait + pub_logos.

        output 时序:
          - articulator 入队 → output('moment', log=...)  ghost 感知到了什么
          - delta 产出       → pub_logos(delta)           实时流, 外部通过 get_logos() 消费
          - 结束 (成功/失败) → ghost.on_articulate_exit()  调试附着点
        """
        mindflow = self.mindflow
        await mindflow.wait_started()
        # 组装 mindflow channel.
        if channel := mindflow.as_channel():
            self.shell.main_channel.add_virtual_channel(channel)
        # 首次要刷新, 获取关键帧.
        await self.shell.refresh_metas()
        try:
            while mindflow.is_running():
                last_attention_id: str | None = None
                async for thinking in self.mindflow.thinking_loop():
                    self.logger.info("%r start to run thinking with moment id %s", self, thinking.moment.id)
                    is_first_frame = thinking.attention.id != last_attention_id
                    last_attention_id = thinking.attention.id
                    # interrupt 协议: 只对 attention 首帧生效, 思考前先停身体.
                    interrupt_first = is_first_frame and thinking.attention.draw_from().interrupt
                    if interrupt_first:
                        self._on_interrupt_clear(thinking)
                    # interrupt 协议触发: 思考前先停身体.
                    # 这里**不再**带 previous_stop_reason() —— 那条是状态机想通之前写的, 正是
                    # "cancel 之后没有下一帧来 clear" 漏掉的那类. 现在"身体该不该停"统一在 thinking
                    # 运行退出时按 abort reason 判定 (见 _run_thinking 的 finally); 模型侧的感知仍走
                    # moment.previous.stop_reason, 与这里无关.
                    if interrupt_first:
                        await self.shell.clear()
                    # thinking effort == none 仍然会传入.
                    await self._run_thinking(thinking)
                    self.logger.info("%r run thinking with moment id %s end", self, thinking.moment.id)
        finally:
            self.logger.info("%r thinking loop finished", self)

    async def _run_thinking(self, thinking: Thinking) -> None:
        err = None
        try:
            # 每次开始运行时必须刷新, 但如果刚刚刷新过, 在阈值内, 可以快速跳过.
            await self._refresh_shell()
            # 启动 thinking 生命周期.
            self._on_thinking_start(thinking)
            async with thinking:
                tasks = []
                moment = thinking.moment
                # 发送已经执行的命令.
                if moment.command_logos:
                    # 发送 command logos 作为第一波.
                    async with thinking.articulator(replan=False, wait_action_done=False) as articulator:
                        command_logos = moment.command_logos
                        articulator.send_nowait(command_logos)
                        self._on_logos_delta(command_logos)
                        await articulator.wait_compiled()
                # 如果
                if thinking.effort() == 'none':
                    return

                # gate 只闸本轮 articulate 的产物; 上面的 command_logos 反射弧先行 replay, 不进闸.
                if self._is_thinking_gated():
                    thinking.register_gate(self._approve_logos)

                # -- 需要阻塞执行完的逻辑完成 -- #

                fut = asyncio.create_task(self._articulate_from_thinking(thinking))
                tasks.append(fut)
                # 同步阻塞到结束. 如果 thinking 提前结束, 也会中断所有的 tasks.
                await thinking.wait_until_done(*tasks)

        except FatalError as e:
            err = e
            self.logger.error("%r run thinking fatal error", self)
            raise
        except asyncio.CancelledError as e:
            err = e
            pass
        except BaseException as e:
            err = e
            self.logger.error("%r thinking loop error: %s", self, e)
            self._on_mindflow_error(e)
        finally:
            # thinking 运行退出: 若这次退出意味着"身体不该再跑", 在这里急停一次.
            # 判据是电平 — attention 已被 abort 且带 reason (interrupt / error / user cancel);
            # shell.clear() 自身用 _clearing_task 合流, 重复调用安全.
            # 不做在 _on_thinking_exited 上: 那是通知位点, 不是生命周期位点.
            # todo: 区分 done / fail / cancel / abort / preempted 的退出语义
            #      (回归: features/regressions/dolores-ghost-prototype TC-003)
            abort_reason = thinking.attention.abort_reason()
            if thinking.attention.is_aborted() and abort_reason is not None:
                # 判据可见性 (regressions/dolores-ghost-prototype TC-000 / TC-003):
                # 这次急停必须能从日志读出来 — 否则"语音到底停没停"没有可复核的外部证据.
                self.logger.info(
                    "thinking exited on abort (%s) — clearing the shell", abort_reason,
                )
                try:
                    await self.shell.clear()
                except Exception as e:
                    self.logger.warning("%r shell.clear on thinking exit failed: %s", self, e)
            self._on_thinking_exited(thinking, err)

    async def _action_loop(self) -> None:
        """queue → action.received_logos() → interpreter → action.outcome().

        Interpreter 三阶段:
          1. feed    — 流式送入 delta, throw=True 确保异常立刻打断循环
          2. compile — commit() + wait_compiled() 检查 CTML 语法/语义
          3. execute — wait_stopped() 等待所有 CommandTask 执行完毕

        异常分级 (决定 as_messages 内容和 observe 返回值):
          1. InterpretError — 可管理中断 (模型 CTML 错误 / shell.clear).
             interpreter 内部设 observe=True + 取消 pending tasks.
             模型在下一轮 Moment 看到错误后可自我纠正.
          2. Task 级失败 — 单个命令执行异常. 捕获在 failed_tasks,
             task_result().observe 决定是否触发观察. 不中断整体解释.
          3. 静默失败 — 非关键组件异常. 应 log 到 matrix 但不呈现给模型.
          4. 致命异常 — shell/matrix 崩溃. 向外传播, 由 matrix task 管理器处理.
        """
        mindflow = self.mindflow
        await mindflow.wait_started()
        last_task = None
        exit_error: BaseException | None = None
        try:
            while mindflow.is_running():
                async for action in mindflow.action_loop():
                    # 同一时间, 只能有一个 action task 运行.
                    if last_task is not None and not last_task.done():
                        last_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await last_task

                    # 为每个 action 创建 task, 然后继续拉最新的 action.
                    # 永远都是最新的 action 顶掉旧的.
                    last_task = asyncio.create_task(self._run_action(action))
                    # 由于是队列逻辑, 仍然要在编译完成后就开始拉下一帧.
                    await action.wait_compiled()
        except asyncio.CancelledError as e:
            exit_error = e
            raise
        except FatalError as e:
            exit_error = e
            self.logger.error("%r action loop fatal error", self)
            raise
        except Exception as e:
            exit_error = e
            self.logger.exception("%sr action loop error: %s", self, e)
            self._on_mindflow_error(e)
        finally:
            if last_task is not None and not last_task.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await last_task
            # 与 _thinking_loop 的 "thinking loop finished" 对称: 此前 action loop 结束时
            # 一行日志都没有, 而它的结束同样会停掉整个引擎 (host 侧注册为
            # stop_matrix_on_error=True)。缺这一行时, "哪个循环先退出"无法从日志区分 ——
            # 一次静默停摆的因果与回声就此不可分辨 (2026-10-13 11:37 的判据)。
            self.logger.info(
                "%r action loop finished — error=%r, mindflow_running=%s",
                self, exit_error, mindflow.is_running(),
            )

    async def _run_action(self, action: Action) -> None:
        try:
            async with action:
                # 是否要 shield 到这里?
                await action.wait_ready()
                if action.is_aborted():
                    # 在产生副作用之前关闭.
                    return
                # 启动 interpreter.
                await self._run_interpreter_with_action(action)
        except FatalError:
            self.logger.exception("%r action fatal error", self)
            raise
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # 未捕获的异常都要导致停止.
            self.logger.exception(
                "%r action loop error: %s", self, e, exc_info=True,
            )
            self._on_mindflow_error(e)
            # 未兜底异常需要清空状态.
            await self.shell.clear()

    # 执行期提权心跳的节拍 (秒). 强度顶平台长 min(strength_decay_seconds * 0.5, 10.0) 秒,
    # 一拍就足够让强度一直停在平台值上; 再密只是徒增调度噪声.
    _escalation_interval: float = 1.0

    async def _run_interpreter_with_action(self, action: Action) -> None:
        """流式执行: action.received_logos() → interpreter.feed(delta) → 结算.

        返回 (as_messages, observe) 闭合 observe 回路.
        logos 已走 session stream 实时广播, 此处只发射 command-output/result.
        InterpretError 被捕获 — interpretation 已保留 partial results.

        Attention abort 传播: 在 feed/compile/execute 各阶段结束后检查
        action.is_aborted(), 发现后调用 shell.clear() 取消 pending command,
        返回部分结果.
        """
        shell = self.shell
        if not shell.is_running():
            self.logger.error(
                "%sr ghost runtime received action but shell is not running",
                self,
            )
            self._on_mindflow_error('received action but shell is not running')
            return

        if action.replaned:
            kind: InterpreterKind = 'clear'
        else:
            kind: InterpreterKind = 'append'

        interpreter = await shell.interpreter(
            kind=kind,
            clear_after_exit=False,
            task_context=action.context,
        )
        interpretation = interpreter.interpretation()

        logger = self.logger

        async def _abort_clear() -> bool:
            """action 已 abort 时取消**本动作范围**持有的命令. 返回是否触发.

            interpreter 以 ``clear_after_exit=False`` 退出, 不会取消运行中的 task; 取消是 action loop
            的责任 —— 但粒度归 interpreter: ``close(cancel_managing=True)`` 只清它自己 managed_tasks
            里的命令, 不动 shell 里别处在跑的东西. ``shell.clear()`` 是"整具身体"的粒度, 留在 thinking
            退出那一处 (见 _run_thinking 的 finally): 那里才是"该不该停整个身体"的位点, 未来 shell 支持
            多路 interpreter 时也不会误伤别的轨道.
            """
            if not action.is_aborted():
                return False
            await interpreter.close(cancel_managing=True)
            return True

        try:
            async with interpreter:
                try:
                    first_delta = True
                    # ── 阶段 1: feed — 流式送入 ──
                    async for delta in action.logos():
                        if first_delta:
                            logger.debug("action loop received first logos delta")
                            first_delta = False
                        interpreter.feed(delta)
                    interpreter.commit()
                    logger.debug("logos stream committed, waiting compile")
                    # ── 阶段 2: wait compiled — 等待编译完成 ──
                    await interpreter.wait_compiled()
                    # 通知编译已经完成. 编译成功 = 模型这一帧 ctml 合法, 复位连续失败计数.
                    action.set_compiled()
                    self._note_interpret_failure(None)
                except InterpretError as err:
                    # 级别 1: 可管理中断 (模型 CTML 错误 / shell.clear). interpretation
                    # 已保留 partial results + observe=True, 同步产出到 output 总线.
                    #
                    # 契约: 行动不可执行异常要主动停止思考 (Action.abort_thinking). 停当前
                    # 这一帧思考, 并由本次 abort **显式**提交 need_observe 驱动下一帧 —— 下一帧
                    # 携带错误, 模型看到并自愈. 入场券由 abort_thinking 自己发, 不依赖解释器
                    # close() 落盘的时序 (那样 need_observe 的先后会随时间片抖动, 实机丢帧).
                    action.set_interpret_error(err)
                    allow_to_observe = self._note_interpret_failure(err)
                    action.abort_thinking(need_observe=allow_to_observe)
                    self._on_mindflow_error(err)
                    return
                except StatementExitedException:
                    # feed 阶段 action 退出 (action.logos 抛 ActionExitedException):
                    # 仍需 clear 取消已启动的命令.
                    await _abort_clear()
                    return

                # 阶段 2 后检查 abort — 取消已解析但未执行完的命令.
                if await _abort_clear():
                    return

                # ── 阶段 3: wait stopped — 等待执行完成 ──
                async def _escalation_heartbeat() -> None:
                    """执行期心跳 — 命令在跑 = 有动静, 按节拍为 attention 保持强度.

                    feed 阶段结束后不再有 logos delta, Action._deliver_logos 这条唯一的提权
                    来源已经停了. 不提权, 强度就按衰减曲线一路归零, 同优先级的 deliver 包
                    (INFO, 强度 100) 在顶平台过去之后就能抢占当前 attention —— 表现为
                    "动作还在跑, 却被一句话打断".

                    Impulse.strength_decay_seconds 的契约是"如果没有任何动静, 最迟这个时间
                    强度归零"; 执行期有动静, 所以由这里替它说话.

                    生命周期跟着 _wait_interpreter_done 走: 它正常退出或被取消, 都在下面的
                    finally 里 cancel 掉; 循环条件本身也只看 "action 还活着", 所以 action
                    被抢占/中止之后它就自己停, 不再为一个已经不属于自己的 attention 保持强度.
                    """
                    while not action.is_aborted():
                        await asyncio.sleep(self._escalation_interval)
                        action.attention.escalate()

                async def _wait_interpreter_done():
                    heartbeat = asyncio.create_task(_escalation_heartbeat())
                    try:
                        await interpreter.wait_tasks(
                            throw=False,
                            throw_task_error=False,
                            clear_undone=False,
                            to_be_observed=True,
                        )
                        action.set_observed_done()
                        await interpreter.wait_stopped()
                    except StatementExitedException:
                        pass
                    except asyncio.CancelledError:
                        pass
                    except asyncio.TimeoutError:
                        pass
                    except FatalError as e:
                        raise e
                    except Exception as e:
                        self.logger.warning("wait interpreter done failed: %s", e)
                    finally:
                        heartbeat.cancel()

                task = asyncio.create_task(_wait_interpreter_done())
                # 等待任务结束.
                await action.wait_until_done(task)

                # 阶段 3 后检查 abort — 兜底 execute 阶段的中断.
                if await _abort_clear():
                    return
        except asyncio.CancelledError:
            raise
        finally:
            # 这里**不做** clear: "身体该不该停"是 thinking 级的事 (见 _run_thinking 的 finally).
            # 中途取消本范围 pending command 仍归上面的 _abort_clear() —— 它同时是控制流, 不能删.
            # fire and forget
            asyncio.create_task(self._post_action_refresh())
            asyncio.create_task(self._fire_interpreter_result(interpretation))

    async def _post_action_refresh(self) -> None:
        """fire-and-forget refresh, 内部捕获异常防 task 静默崩溃.
        未来时序敏感点会加统一关键字 trace, 这里只做 warning 兜底.
        """
        try:
            await self._refresh_shell()
        except Exception as e:
            self.logger.warning(
                "%r post-action refresh_metas failed: %s",
                self,
                e,
                exc_info=True,
            )
