"""
MOSS Host layer — the high-level runtime facade built on environment discovery.

This module defines the Host-layer abstractions — ``IHost`` (discover project capability
from environment conventions and create a runtime), ``MOSShellRuntime`` (the unified
runtime facade over shell / interpreter / matrix), and ``IGhostRuntime`` (Ghost lifecycle
orchestration layered over the runtime) — plus the SafeMode approval gate (``SafeMode``,
``Verdict``, ``PendingApproval``) and the three-loop health snapshot (``LoopHealth``,
``LoopStatus``).

本模块定义 Host 层的三个核心抽象:

- ``MossHost``: 基于环境约定发现项目能力, 创建运行时的入口.
  不需要环境发现时, 应直接使用 ``ghoshell_moss.core.ctml.new_ctml_shell``
  实例化 ``MOSShell``, 不必经过本层.
- ``MossRuntime``: MossHost 发现产物的统一运行时门面. 屏蔽 shell / interpreter /
  matrix 等底层抽象, 对外暴露 moss_exec / moss_observe / moss_interrupt 这一组
  高阶指令接口, instruction / dynamic / static 三类 messages 的访问, 以及
  shell / matrix / session / project / env / container / logger 直通.
- ``GhostRuntime``: 在 MossRuntime 之上叠加 Ghost 的生命周期编排.
  组合优于伪装 — 不实现 MossRuntime ABC, 通过 ``.moss`` 暴露完整 moss 能力.

以及两个辅助类型:

- ``MossSystemPrompter``: 约定的 instruction 层次命名访问器, 供 system prompt 组装.
- ``LoopHealth`` / ``LoopStatus``: GhostRuntime 三循环健康度的可观测快照.
"""

from typing import Callable, Literal, Optional
from typing_extensions import Self, TypedDict
from abc import ABC, abstractmethod
from concurrent.futures import Future
from dataclasses import dataclass
from ghoshell_moss.core.concepts.shell import MOSShell
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.session import Session, OutputItem
from ghoshell_moss.core.blueprint.mindflow import Mindflow, Signal
from ghoshell_moss.core.blueprint.project import Project, HostMode, NetworkMetadata
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.ghost import Ghost, GhostMeta
from ghoshell_moss.message import Message
from ghoshell_moss.contracts import SystemPrompter
from ghoshell_container import IoCContainer
from .shell_trajectory import MShellTrajectory
import asyncio
import json
import logging
import time

__all__ = [
    'MOSShellRuntime', 'IHost',
    'MossSystemPrompter', 'IGhostRuntime', 'LoopHealth', 'LoopStatus',
    'SafeMode', 'PendingApproval', 'Verdict',
    'HostTarget', 'HostMessage', 'HostsKeyspace',
    'NetworkHosts', 'HostSubscription',
    'HOST_ADDRESS_SEPARATOR',
]


# --- MossSystemPrompter --- #

class MossSystemPrompter(SystemPrompter, ABC):
    """MOSS 约定的 instruction 层次 — 命名访问器.
    通过组装的方式, 从环境 (workspace) 中生成 moss 的系统提示词. 通常包含三部分:
    1. Logos: 提示模型输出的 text chunks 用何种方式 (比如 ctml) 驱动它所控制的躯体.
    2. Project: moss workspace 下 MOSS.md 里定义的提示词, 用来告知模型处在 moss 系统内部.
    3. Mode:
    """

    # 约定的 prompt slots.
    MOSS_SLOT = 'logos'
    PROJECT_SLOT = 'project'
    MODE_SLOT = 'mode'
    MOSS_STATIC_SLOT = 'static'

    def moss_meta_instruction(self) -> str:
        """当前系统所使用的 Logos 语法本身的提示词(通常是 ctml). 是 moss 运行基础."""
        return self.child_instruction(self.MOSS_SLOT)

    def project_instruction(self) -> str:
        """项目级提示词, 定义在 workspace 的 MOSS.md, 所有模式共享."""
        return self.child_instruction(self.PROJECT_SLOT)

    def mode_instruction(self) -> str:
        """模式级别的提示词. 定义在 workspace 的不同模式中 (MODE.md), 每个模式独有."""
        return self.child_instruction(self.MODE_SLOT)


    def moss_static_instruction(self) -> str:
        """moss 运行时的静态提示词. 来自 shell 构建后的 moss static."""
        return self.child_instruction(self.MOSS_STATIC_SLOT)

    def base_instruction(self) -> str:
        """由 moss mode 决定的基础 instruction, 和运行时 channel 的组装情况无关."""
        return self.linear([
            self.MOSS_SLOT,  # Logos 使用策略的提示词.
            self.PROJECT_SLOT,  # moss 环境的根提示词.
            self.MODE_SLOT,  # 每个模式下独有的提示词.
        ])

    def full_instruction(self) -> str:
        """
        Moss StaticMessages + DynamicMessages 组合上下文时, 使用的 instruction.
        在 base instruction 之外, 增加了 moss static 讯息, 呈现所有 Channel 不变部分的讯息.
        然后模型下每一帧请求前, 再提供 moss channel 树动态部分的讯息. 这部分信息不进入对话历史.

        对话历史形如 (full_instruction + turns[without dynamic] + dynamic + input.
        依赖 LLM Agent 有能力在每一轮请求时, 将上一轮历史消息中的动态部分拿掉.
        """
        return self.linear([
            self.MOSS_SLOT,
            self.PROJECT_SLOT,
            self.MODE_SLOT,
            self.MOSS_STATIC_SLOT,
        ])


# --- MossRuntime --- #

class MOSShellRuntime(ABC):
    """MOSShell 运行时整体
    完成 matrix / shell 等所有模块装线, 提供统一的交互界面.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """返回整个环境自定义的名字."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """返回整个环境默认的自解释描述.

        覆盖逻辑: 创建时传参定义 > Host 环境定义描述.
        """
        ...

    @property
    @abstractmethod
    def mode(self) -> HostMode:
        """当前 runtime 所处的模式."""
        ...

    @abstractmethod
    def instruction(self, with_static: bool = True) -> str:
        """返回所有的 instruction 信息, 可以加入到 agent 的 instruction.

        :param with_static: 是否包含 moss static messages.
        """
        ...

    @abstractmethod
    def static_messages(self) -> str:
        """返回 Shell 包含 Channel 体系在运行时不变的信息. 合适无 cache 的上下文组装.  和 dynamic messages 组成完成讯息."""
        ...

    @abstractmethod
    async def dynamic_messages(self, refresh: bool = True, max_wait: float = 2.0) -> list[Message]:
        """返回 Shell 运行时的变化信息. 适合无 cache 的上下文组装. 每轮变化, 和 static messages 组成完整讯息. """
        ...

    @abstractmethod
    async def refresh_metas(self) -> None:
        """刷新 channel metas 缓存, 让 static / dynamic 消息反映最新状态."""
        ...

    def trajectory(self) -> MShellTrajectory:
        """
        创建 shell 运行时的轨迹讯息. 这是针对 LLM Agent 基于 append only 治理上下文时提供的策略.
        用前缀缓存命中率, 代替动态上下文治理策略.

        通过两部分更新 Shell Channel 树的上下文变化:
        1. trajectory.epoch_start_point: 每次重建当前运行状态时, 返回全量信息. 通常在新上下文, 或 compact 之后刷新 epoch.
        2. trajectory.pop_frame: 适合在多轮交互的每一帧返回 delta (shell 运行时返回值 + shell 状态 + facade 变更)

        使用 trajectory 的场景不需要使用 static + dynamic 方式.
        所有的 frame delta 都应该进入历史, 让 cache 命中.
        需要 async with 的方式启动, 伪代码如下:

        >>> async def append_only_agent_loop(trajectory: MShellTrajectory, llm_agent):
        >>>     async with trajectory:
        >>>         async for epoch in llm_agent:
        >>>             llm_agent.inject_percepts(trajectory.epoch_start_point(refresh=True))  # 注入新上下文.
        >>>             async for step_inputs in epoch:  # 周期性拿到请求.
        >>>                 llm_agent.inject_percepts(trajectory.pop_frame().project_percepts())  # 注入每一帧的上下文.
        >>>                 async for logos in llm_agent.run_step(step_inputs)
        >>>                     yield logos   # 返回对躯体的控制.
        """
        return MShellTrajectory(self.shell)

    @abstractmethod
    async def exec_logos(
            self,
            logos: str,
            call_soon: bool = True,
            wait_done: bool = True,
    ) -> list[Message]:
        """适合函数化地执行 logos. 适合调试, 正常的 logos 用法应该是流式的.
        :param logos: 驱动躯体运行的字符串.
        :param call_soon: 为 True 时立刻中断任何运行中的命令. 为 False 时将 logos 追加到执行序列后.
        :param wait_done: 为 True 时阻塞到所有命令执行结束后.
        :return: logos 的运行结果, 不包含 Shell 的状态.
        """
        ...

    @abstractmethod
    async def observe(
            self,
            timeout: float | None = None,
            with_dynamic: bool = True,
    ) -> list[Message]:
        """观察等待到 moss 运行状态变更.

        通常包含:

        1. 新的高优消息输入.
        2. 当前有命令在执行, 并且已经执行完或发生了异常.
        3. 等待超时, 仍然返回最新的观察结果.

        :param timeout: 指定一个等待时间, 否则会持续等待到有任何事件为止.
        :param with_dynamic: 观察的结果里是否包含最新的 moss dynamic 信息.
        """
        ...

    @abstractmethod
    async def interrupt(self) -> list[Message]:
        """立刻中断所有运行中的命令, 并且返回中断的情况."""
        ...

    @property
    def system_prompter(self) -> MossSystemPrompter:
        """获取运行时提供的各种提示词声明, 可用于组装."""
        return self.matrix.container.force_fetch(MossSystemPrompter)

    @property
    @abstractmethod
    def shell(self) -> MOSShell[PrimeChannel]:
        """全双工运行时.

        可以在它没启动时做一些操作.
        运行时可以直接通过它的 API 去控制 clear / pause 等操作.
        """
        ...

    @property
    def container(self) -> IoCContainer:
        """直通 matrix.container — IoC 容器的来源."""
        return self.matrix.container

    @property
    def session(self) -> Session:
        """直通 matrix.session — 当前会话."""
        return self.matrix.session

    @property
    def project(self) -> Project:
        """直通 matrix.project — 当前项目."""
        return self.matrix.project

    @property
    @abstractmethod
    def matrix(self) -> Matrix:
        """环境通讯的总线."""
        ...

    @property
    @abstractmethod
    def env(self) -> Environment:
        """环境发现的 api."""
        ...

    @property
    def logger(self) -> logging.Logger:
        """运行时 logger. 未启动时回退到 project.logger, 启动后用 matrix.logger."""
        if not self.is_running():
            return self.project.logger
        return self.matrix.logger

    @abstractmethod
    def is_running(self) -> bool:
        """runtime 是否处于已启动且未关闭的状态."""
        ...

    @abstractmethod
    def close(self) -> None:
        """发送关闭触发信号 (closing)."""
        ...

    @abstractmethod
    def wait_close_sync(self, timeout: float | None = None) -> bool:
        """阻塞等待关闭触发信号 (closing)."""
        ...

    @abstractmethod
    async def wait_close(self) -> None:
        """异步阻塞等待关闭触发信号 (closing)."""
        ...

    @abstractmethod
    def wait_closed_sync(self, timeout: float | None = None) -> bool:
        """阻塞等待关闭完成 (closed)."""
        ...

    @abstractmethod
    async def wait_closed(self) -> None:
        """异步阻塞等待关闭完成 (closed)."""
        ...

    def run_until_closed(self) -> None:
        """同步阻塞入口: 管理完整 MossRuntime 生命周期直到 close() 被调用.

        对标 Matrix.run — code as prompt: 调用者无需手写 loop / AsyncExitStack /
        cancel+gather. 内部 = runtime.__aenter__ → wait_close → runtime.__aexit__
        + graceful teardown.

        注册 SIGINT/SIGTERM handler → self.close() → _closing_event → wait_close()
        自然唤醒 → async with 退出 → __aexit__ teardown. 不走 asyncio.run 的暴力取消,
        __aexit__ 保证跑完.

        适用场景: 命令行无交互运行 (moss-shell log 等); 也覆盖 headless 被 kill
        (模型自迭代场景) 时的优雅退出.
        """
        import asyncio
        import signal

        loop = asyncio.new_event_loop()

        async def _run() -> None:
            async with self:
                await self.wait_close()

        handler = lambda signum, frame: self.close()
        prev_int = signal.signal(signal.SIGINT, handler)
        prev_term = signal.signal(signal.SIGTERM, handler)
        try:
            loop.run_until_complete(_run())
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
            loop.close()

    @abstractmethod
    async def __aenter__(self) -> Self:
        """正式启动."""
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """运行结束."""
        ...


# --- LoopHealth / LoopStatus --- #

LoopStatus = Literal["running", "stopped", "not_started"]
"""三循环中单一循环的健康状态."""


class LoopHealth(TypedDict):
    """三循环健康状态快照, 三个 key 始终存在."""

    mindflow: LoopStatus
    thinking: LoopStatus
    action: LoopStatus


# --- SafeMode — articulator→action 之间的人工审批闸口 --- #


class PendingApproval(TypedDict):
    """SafeMode 挂起的审批快照, TUI 拉取用. 只读语义, 请勿修改字段.

    - ``uuid``: 本次审批的唯一标识. TUI 提交 approve/reject 时必须回传, 用于 stale 比对.
    - ``logos``: articulator 完整产出的文本, 作为裁决依据. 用户实时读到的流即此文本.
    """

    uuid: str
    logos: str


@dataclass(frozen=True)
class Verdict:
    """SafeMode verdict — a three-state label the gate dispatches on.

    - ``approved``: the gate replays the buffered logos into
      ``articulator.send_nowait``; if ``message`` is non-empty (approve-with-note), it
      then ``raise_observe``s so the human's added note enters the next frame as
      introspection.
    - ``rejected``: the gate calls ``articulator.raise_observe(message)``; the message
      enters `moment` with the next frame's Echoes as the rejection reason.
    - ``cancelled``: on abort the gate idempotently cancels in `finally`; the TUI never
      produces this state.

    ``message`` means the same thing in both live states: it always travels the attention
    introspection channel, never the external outcome channel.
    """

    kind: Literal['approved', 'rejected', 'cancelled']
    message: str = ''


class SafeMode(ABC):
    """The manual approval gate for a GhostRuntime — a lazily created singleton obtained
    from ``GhostRuntime.safe_mode()``.

    Scoped governance: it gates only the logos produced by the articulator, not input
    (routing input through or off is pause's job). ``moment.command_logos`` — the impulse
    reflex arc — bypasses the gate.

    Lifecycle:
      - ``enabled``: the switch. It only affects the next articulation round's mode check
        (evaluated once when generation starts) and does not touch in-flight logic; an
        already-pending approval stays pending until the human settles it.
      - ``pending``: the currently suspended approval. While one is pending the articulate
        loop blocks serially, and there is at most one pending at any time — which is why
        the uuid is used for comparison, not selection.
    """

    @abstractmethod
    def is_enabled(self) -> bool:
        """开关状态."""
        ...

    @abstractmethod
    def set_enabled(self, enabled: bool = True) -> bool:
        """翻转开关. 返回 True = 状态变更, False = 幂等无变化.

        只影响下一轮 articulation 的模式判定; 已在等待的 pending 不受影响.
        """
        ...

    @abstractmethod
    def pending(self) -> PendingApproval | None:
        """当前挂起的审批. 无 pending 时返回 None. 只读快照, 供 TUI toolbar 拉取."""
        ...

    @abstractmethod
    def submit(self, logos: str) -> Future[Verdict]:
        """拦截侧提交审批 — 由 ``_run_articulator`` 在开启态下调用.

        生成 uuid, 写入 pending, 触发 ``on_pending_changed`` 回调.
        返回的 Future 由 TUI 侧 ``approve``/``reject`` 或内部 ``cancel_current`` 结算.
        articulate loop 通过 ``asyncio.wrap_future(...)`` await; abort 时挂靠
        ``articulator.create_task(...)`` 联动取消.

        任意时刻至多一个 pending — 上一个未结算时禁止再次 submit.
        """
        ...

    @abstractmethod
    def approve(self, uuid: str, note: str = '') -> bool:
        """Approve the pending matching ``uuid``. True = applied, False = uuid mismatch
        (stale, silent no-op).

        A stale uuid is a silent no-op — it never rolls forward to the next frame.

        When ``note`` is non-empty the gate ``raise_observe``s it *after* replaying the
        logos, so the human's added note enters the ghost's perception as the next frame's
        introspection. The default empty argument keeps the clean approve path unchanged.
        """
        ...

    @abstractmethod
    def reject(self, uuid: str, reason: str) -> bool:
        """否决 uuid 匹配的 pending. 返回 True = 生效, False = uuid 不匹配 (stale, no-op).

        否决走 ``articulator.raise_observe(reason)`` 反馈, 不 abort attention.
        reason 会随下一帧 Echoes 进 moment, ghost 感知后重新 articulate.
        """
        ...

    @abstractmethod
    def cancel_current(self) -> bool:
        """撤销当前 pending, 结算为 ``cancelled``. 返回 True = 生效, False = 无 pending.

        供拦截点 ``finally: safe_mode.cancel_current()`` 幂等收尾; TUI 不调用.
        """
        ...

    @abstractmethod
    def on_pending_changed(self, callback: Callable[[], None] | None) -> None:
        """注册 pending 变更回调 (进入 pending / 离开 pending 都触发).

        callback 无参; 消费方通过 ``pending()`` 拉取最新快照.
        传入 None 清除回调. callback 必须自行保证线程安全 —
        pending 变更可能来自 articulate loop 或 TUI 线程.
        镜像 pause 的 callback 契约, 不引入队列 / ThreadSafeEvent.
        """
        ...


# --- GhostRuntime --- #

class IGhostRuntime(ABC):
    """编排 MossRuntime + Ghost 的生命周期.

    GhostRuntime 持有 MossRuntime, 在其启动前后完成 Ghost 的注册和生命周期管理.
    不实现 MossRuntime ABC — 组合优于伪装.
    ghost + mindflow 的 main loop 作为内部 async 函数, 通过 matrix.create_task 托管,
    Matrix 退出时自动 cancel.

        ghost_runtime.moss          → MossRuntime (全部 moss 能力)
        ghost_runtime.ghost         → Ghost (运行时实例)
        ghost_runtime.meta          → GhostMeta (启动前即可访问)
        ghost_runtime.mindflow      → Mindflow (运行时三循环中枢)
        ghost_runtime.container     → IoCContainer (快捷路径)
    """

    @property
    @abstractmethod
    def moss(self) -> MOSShellRuntime:
        """持有的 MossRuntime. 调用方通过 .moss 访问全部 Moss 能力."""
        ...

    @property
    @abstractmethod
    def ghost(self) -> Ghost:
        """由 GhostMeta.factory(container) 产出的 Ghost 运行时实例."""
        ...

    @property
    @abstractmethod
    def meta(self) -> GhostMeta:
        """Ghost 的元信息. MossHost.run_ghost 时即已发现, 启动前即可访问."""
        ...

    @property
    @abstractmethod
    def mindflow(self) -> Mindflow:
        """GhostRuntime 持有的 Mindflow. 启动后可用, 未启动时抛出 RuntimeError."""
        ...

    @property
    def container(self) -> IoCContainer:
        """快捷路径: moss.matrix.container."""
        return self.moss.matrix.container

    @abstractmethod
    def is_running(self) -> bool:
        """是否已完成启动 (__aenter__ 返回). 启动前 False, 启动后 True."""
        ...

    @abstractmethod
    def on_output(self, callback: Callable[[OutputItem], None]) -> None:
        """注册 output 监听 — 生命周期无关, 启动前可注册.

        启动前注册: 缓冲, __aenter__ (matrix 就绪后) 优先装线到 session.
        启动后注册: 直接挂到 session.
        """
        ...

    @abstractmethod
    def on_signal(self, callback: Callable[[Signal], None]) -> None:
        """注册 signal 监听 — 生命周期无关, 启动前可注册. 语义同 on_output."""
        ...

    @abstractmethod
    async def __aenter__(self) -> Self:
        """编排生命周期:

        1. 预注入 ghost providers / nuclei manifests → container.
        2. MossRuntime.__aenter__ (matrix → shell → mindflow).
        3. GhostMeta.factory(container) → ghost.
        4. ghost.__aenter__ (注册 main loop 为 matrix.create_task).
        """
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """逆序清理: ghost.__aexit__ → moss.__aexit__."""
        ...

    @abstractmethod
    def is_paused(self) -> bool:
        """查询 pause 状态."""
        ...

    @abstractmethod
    def pause(self, toggle: bool = True, callback: Callable[[], None] | None = None) -> None:
        """急停 — 幂等, 设值. callback 在级联完成后同步 fire (done 语义).

        callback 必须自行保证线程安全 (可能跨 loop 或跨线程调用).
        """
        ...

    @abstractmethod
    def safe_mode(self) -> SafeMode:
        """Lazy singleton entry for SafeMode — the manual approval gate between the
        articulator and action.

        Each GhostRuntime instance holds exactly one SafeMode; disabled, it costs nothing.
        The first call creates it and later calls return the same instance. See the
        ``SafeMode`` ABC.
        """
        ...

    def close(self) -> None:
        """发送关闭信号. 委托给 MossRuntime."""
        self.moss.close()

    @abstractmethod
    def inspect_loop_health(self) -> LoopHealth:
        """返回三循环运行状态快照, 供 REPL / debug 脚本观察. 无副作用.

        三个 key 始终存在.
        """
        ...


# --- MossHost --- #

class IHost(ABC):
    """MOSS (model-oriented operating system shell) 基于环境发现的高阶抽象.

    如果不需要环境发现, 可以直接使用 ghoshell_moss.core.ctml.new_ctml_shell 来实例化 MOSShell.
    Host 用来管理和发现环境, 从环境中创建 Moss 的一切.

    1. 它屏蔽了 shell/interpreter 等内核模块.
    2. 它管理 Shell 的环境发现与运行. 核心目标包含:
      - 基于约定发现能力.
      - 屏蔽生命周期注册逻辑.
      - 屏蔽底层抽象, 只暴露实体.
      - 将 Shell 的高阶封装作为 MossRuntime 提供.
    3. 它通过 Matrix 解决并行思考网络内的通讯体系.
    4. 它缝合 Ghost 和 Shell, 作为一个独立的认知实体架构:
      - 支持 Ghost in MOSShell 的实现, 不与 Shell 直接耦合.
      - 通过 MossRuntime / GhostRuntime 的分层呼应 Ghost In Shells 理念.

    架构拓扑的设计, 延续自 2019~2020 年的实现.
    https://github.com/thirdgerb/chatbot/blob/dba62e1337559c327d27ec4300366cd890a18ebc/src/Host/IHost.php#L4
    """

    @property
    @abstractmethod
    def env(self) -> Environment:
        """环境变量."""
        ...

    @property
    @abstractmethod
    def project(self) -> Project:
        """当前所见的项目."""
        ...

    @classmethod
    def discover(cls, env: Environment | None = None) -> Self:
        """通过环境发现, 使抽象本身基于约定足以使用.

        # 举例
        async with MossHost.discover().run() as moss:
            ...
        """
        from ghoshell_moss.factory import create_host, create_project
        env = env or Environment.discover()
        project = create_project(env)
        project.bootstrap()
        # 使用反范式定义项目的默认约定.
        return create_host(env, project)

    @abstractmethod
    def run(
            self,
            *,
            run_shell: bool = True,
            name: str | None = None,
            description: str | None = None,
    ) -> MOSShellRuntime:
        """启动并返回 MossRuntime.

        :param run_shell: 为 True 时, 在 runtime aenter 时启动 shell.
        :param name: 指定 moss 名字, 否则使用 meta 中的配置.
        :param description: 指定 moss 描述, 否则使用 meta 中的配置.
        """
        ...

    @abstractmethod
    def run_ghost(
            self,
            ghost: str | GhostMeta,
            *,
            run_shell: bool = True,
    ) -> IGhostRuntime:
        """启动并返回 GhostRuntime — 编排 MossRuntime + Ghost 的生命周期.

        :param ghost: ghost 名称 (从 all_ghost_manifests 查找) 或 GhostMeta 实例.
                      传入实例时环境无关, 可用于测试.
        :param run_shell: 传递给 MossRuntime.
        """
        ...


# --- NetworkHosts — the scope-less host bus --- #

HOST_ADDRESS_SEPARATOR = '|'
"""Separator between project_id and host_name in a host address (`<project_id>|<host_name>`)."""

_HOSTS_ROOT = 'MOSS/hosts'
"""Key root of the host bus. Deliberately scope-less: every host on the same network
joins it regardless of its network scope (scopes partition the matrix; the host bus does not)."""


@dataclass(frozen=True)
class HostTarget:
    """A host's bus address — its project id and its host (moss) name.

    The printed form is ``<project_id>|<host_name>``; parse it back with ``HostTarget.parse``.
    """

    project_id: str
    host_name: str

    def __str__(self) -> str:
        return f'{self.project_id}{HOST_ADDRESS_SEPARATOR}{self.host_name}'

    @classmethod
    def parse(cls, address: str) -> 'HostTarget':
        """Parse ``<project_id>|<host_name>``; raises ValueError on a malformed address."""
        parts = address.split(HOST_ADDRESS_SEPARATOR)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f'invalid host address {address!r}: expected <project_id>{HOST_ADDRESS_SEPARATOR}<host_name>'
            )
        return cls(project_id=parts[0], host_name=parts[1])


class HostsKeyspace:
    """Key layout of the scope-less host bus.

    ``MOSS/hosts/{project_id}/{host_name}/alive``  — liveness token (presence).
    ``MOSS/hosts/{project_id}/{host_name}/inbox``  — that host's inbox (pub/sub).
    """

    ROOT = _HOSTS_ROOT

    def host_key(self, target: HostTarget) -> str:
        return f'{self.ROOT}/{target.project_id}/{target.host_name}'

    def alive_key(self, target: HostTarget) -> str:
        return f'{self.host_key(target)}/alive'

    def inbox_key(self, target: HostTarget) -> str:
        return f'{self.host_key(target)}/inbox'

    def alive_wildcard(self) -> str:
        return f'{self.ROOT}/*/*/alive'

    def inbox_wildcard(self) -> str:
        return f'{self.ROOT}/*/*/inbox'

    def target_from_key(self, key: str) -> Optional[HostTarget]:
        """Recover the host from an ``.../{project_id}/{host_name}/{alive|inbox}`` key."""
        prefix = self.ROOT + '/'
        if not key.startswith(prefix):
            return None
        parts = key[len(prefix):].split('/')
        if len(parts) != 3 or not parts[0] or not parts[1]:
            return None
        return HostTarget(project_id=parts[0], host_name=parts[1])


@dataclass
class HostMessage:
    """One message sent over the host bus.

    ``protocol`` names the wire format of the payload:
    - ``jsonl`` — one JSON object per message, keys ``from``/``to``/``text``/``ts``/``protocol``.
    - ``text`` — the raw utf-8 text only (the sender is then unknown; ``sender`` is None).
    """

    text: str
    sender: Optional[HostTarget] = None
    receiver: Optional[HostTarget] = None
    ts: float = 0.0
    protocol: str = 'jsonl'

    def to_payload(self) -> bytes:
        if self.protocol == 'jsonl':
            data = {
                'from': str(self.sender) if self.sender is not None else '',
                'to': str(self.receiver) if self.receiver is not None else '',
                'text': self.text,
                'ts': self.ts,
                'protocol': self.protocol,
            }
            return (json.dumps(data, ensure_ascii=False) + '\n').encode('utf-8')
        if self.protocol == 'text':
            return self.text.encode('utf-8')
        raise ValueError(f'unsupported host bus protocol: {self.protocol!r}')


def _try_parse_target(value) -> Optional[HostTarget]:
    if not isinstance(value, str) or not value:
        return None
    try:
        return HostTarget.parse(value)
    except ValueError:
        return None


def decode_host_message(
        payload: bytes,
        *,
        protocol: str,
        receiver: Optional[HostTarget] = None,
) -> HostMessage:
    """Decode one payload with the named protocol; raises ValueError when malformed."""
    if protocol == 'jsonl':
        try:
            data = json.loads(payload.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f'malformed jsonl host message: {error}') from error
        if not isinstance(data, dict) or 'text' not in data:
            raise ValueError('malformed jsonl host message: expected an object with `text`')
        return HostMessage(
            text=str(data.get('text', '')),
            sender=_try_parse_target(data.get('from')),
            receiver=_try_parse_target(data.get('to')) or receiver,
            ts=float(data.get('ts', 0.0)),
            protocol=str(data.get('protocol', protocol)),
        )
    if protocol == 'text':
        try:
            text = payload.decode('utf-8')
        except UnicodeDecodeError as error:
            raise ValueError(f'malformed text host message: {error}') from error
        return HostMessage(text=text, receiver=receiver, protocol=protocol)
    raise ValueError(f'unsupported host bus protocol: {protocol!r}')


class HostSubscription:
    """An async iterator of ``HostMessage`` — one subscription on the host bus.

    Created by ``NetworkHosts.subscribe``. Iterate with ``async for``; ``close`` undeclares
    the underlying zenoh subscriber. Malformed payloads are logged and skipped.
    """

    def __init__(
            self,
            *,
            session,
            keyspace: HostsKeyspace,
            protocol: str,
            own_target: HostTarget,
            subscribe_all: bool,
            logger: logging.Logger,
    ):
        self._protocol = protocol
        self._own_target = own_target
        self._keyspace = keyspace
        self._logger = logger
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._closed = False
        wildcard = keyspace.inbox_wildcard() if subscribe_all else keyspace.inbox_key(own_target)
        self._subscriber = session.declare_subscriber(wildcard, self._on_sample)

    def _on_sample(self, sample) -> None:
        # zenoh callback thread → loop-side queue.
        try:
            key = str(sample.key_expr)
            payload = sample.payload.to_bytes() if sample.payload else b''
        except Exception:
            self._logger.exception('hosts subscription failed to read a sample')
            return
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, (key, payload))
        except RuntimeError:
            pass  # loop is gone during teardown

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> HostMessage:
        while True:
            key, payload = await self._queue.get()
            receiver = self._keyspace.target_from_key(key) or self._own_target
            try:
                return decode_host_message(
                    payload, protocol=self._protocol, receiver=receiver,
                )
            except ValueError as error:
                self._logger.warning('skip malformed host message on %s: %s', key, error)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._subscriber.undeclare()
        except RuntimeError:
            pass


class NetworkHosts:
    """The scope-less host bus inside one network.

    One host = one ``(project_id, host_name)``. Hosts of *different* network scopes (the
    default scope is the project id) still share the same network transport, so this bus
    lets them list, message and subscribe to each other without a matrix runtime:

        async with NetworkHosts.discover() as hosts:
            online = await hosts.list()            # [HostTarget(...), ...]
            await hosts.send('<project_id>|<host_name>', 'hello')
            async for message in hosts.subscribe():
                print(message.sender, message.text)

    ``discover()`` resolves the environment and its network metadata (the same resolution
    the matrix uses) and opens a zenoh session in the worker (client) role. It never
    starts a matrix. All bus keys live under ``MOSS/hosts`` (see ``HostsKeyspace``).

    Lifecycle: ``await start()`` / ``await close()``, or ``async with``. ``start()`` opens
    the session and declares this host's liveness token (so ``list()`` sees it).
    """

    def __init__(
            self,
            *,
            env: Environment,
            network: NetworkMetadata,
            session=None,
            logger: Optional[logging.Logger] = None,
    ):
        self._env = env
        self._network = network
        self._target = HostTarget(project_id=env.project_id, host_name=env.moss_meta.name)
        self._session = session
        self._logger = logger or logging.getLogger('moss.hosts')
        self._keyspace = HostsKeyspace()
        self._started = False
        self._closed = False
        self._liveness_token = None

    # -- identity / discovery -------------------------------------------

    @classmethod
    def discover(
            cls,
            *,
            env: Optional[Environment] = None,
            project: Optional[Project] = None,
            logger: Optional[logging.Logger] = None,
    ) -> 'NetworkHosts':
        """Build a bus handle for this workspace's network (no session opened yet)."""
        from ghoshell_moss.factory import create_project, resolve_network

        if env is None:
            env = Environment.discover()
        if project is None:
            project = create_project(env)
        network = resolve_network(env, project)
        return cls(env=env, network=network, logger=logger)

    @property
    def target(self) -> HostTarget:
        """This host's own bus address."""
        return self._target

    @property
    def network(self) -> NetworkMetadata:
        """The network metadata the bus joins (its ``scope`` is not applied to bus keys)."""
        return self._network

    @property
    def keyspace(self) -> HostsKeyspace:
        return self._keyspace

    # -- lifecycle -------------------------------------------------------

    def _require_started(self) -> None:
        if not self._started or self._session is None:
            raise RuntimeError('NetworkHosts is not started — await start() or use `async with`')

    async def start(self) -> None:
        """Open the network session and declare this host's liveness token."""
        if self._started or self._closed:
            return
        from ghoshell_moss.matrix.networks.zenoh_network import (
            create_zenoh_session_from_metadata,
        )

        session = await asyncio.to_thread(
            create_zenoh_session_from_metadata, self._network, is_host=False,
        )
        if session is None:
            raise RuntimeError(
                f'network driver {self._network.driver!r} is not supported by the host bus'
            )
        self._session = session
        self._liveness_token = session.liveliness().declare_token(
            self._keyspace.alive_key(self._target),
        )
        self._started = True
        self._logger.debug(
            'hosts bus joined: target=%s network=%s',
            self._target, self._network.name,
        )

    async def close(self) -> None:
        """Undeclare the liveness token and close the network session (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._started = False
        if self._liveness_token is not None:
            try:
                self._liveness_token.undeclare()
            except RuntimeError:
                pass
            self._liveness_token = None
        if self._session is not None:
            try:
                await asyncio.to_thread(self._session.close)
            except Exception:
                self._logger.exception('hosts bus session close error')
            self._session = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    # -- bus verbs -------------------------------------------------------

    async def list(self) -> list[HostTarget]:
        """List the hosts currently online on this network's bus (sorted)."""
        self._require_started()

        def _probe() -> list[HostTarget]:
            found: list[HostTarget] = []
            for sample in self._session.liveliness().get(self._keyspace.alive_wildcard()):
                if not sample.ok:
                    continue
                target = self._keyspace.target_from_key(str(sample.result.key_expr))
                if target is not None:
                    found.append(target)
            return found

        targets = await asyncio.to_thread(_probe)
        return sorted(set(targets), key=lambda t: (t.project_id, t.host_name))

    async def send(
            self,
            target: str | HostTarget,
            text: str,
            *,
            protocol: str = 'jsonl',
    ) -> HostMessage:
        """Send one message to ``target``'s inbox. Returns the message as sent."""
        self._require_started()
        from ghoshell_moss.matrix.zenoh_helper import zenoh_put

        receiver = target if isinstance(target, HostTarget) else HostTarget.parse(target)
        message = HostMessage(
            text=text,
            sender=self._target,
            receiver=receiver,
            ts=time.time(),
            protocol=protocol,
        )
        payload = message.to_payload()
        await asyncio.to_thread(
            zenoh_put, self._session, self._keyspace.inbox_key(receiver), payload,
        )
        return message

    def subscribe(self, *, protocol: str = 'jsonl', all: bool = False) -> HostSubscription:
        """Subscribe to the host bus — own inbox by default, every inbox with ``all=True``.

        Returns an async iterator of ``HostMessage``; call ``await subscription.close()``
        when done (or iterate inside ``async with ``).
        """
        self._require_started()
        return HostSubscription(
            session=self._session,
            keyspace=self._keyspace,
            protocol=protocol,
            own_target=self._target,
            subscribe_all=all,
            logger=self._logger,
        )
