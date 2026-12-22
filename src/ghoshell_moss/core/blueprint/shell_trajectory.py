"""ShellTrajectory — a pull-based observation track over shell runtime frames.

A frame carries events + status + context + facade delta:
- ``MShellTrajectory``: the stateful track. peek/commit advance the baseline;
  ``pop_frame`` pulls each frame's delta.
- ``MShellContextFacade``: the channel-operation surface facade
  (full_facade / per-channel / delta).
- ``MShellEventTracer``: subscribes to the Shell Tracer to collect task-done and
  interpreter-stopped events.
"""

# Supersedes the earlier observation surface (ContextMonitor / ShellContext /
# InterleavedThinking).

import datetime
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, TypeAlias, Callable

from pydantic import BaseModel, Field
from typing_extensions import Self
import logging
from dateutil import tz

from ghoshell_moss.core.concepts.channel import ChannelMeta, ChannelFullPath
from ghoshell_moss.core.concepts.shell import MOSShell, Tracer
from ghoshell_moss.core.concepts.interpreter import Interpreter
from ghoshell_moss.core.concepts.command import CommandTask
from ghoshell_moss.core.ctml.v1_0.prompts import ChannelMetaPrompter
from ghoshell_moss.message import Message, format_timestamp

__all__ = [
    'Tracer',
    'MShellContextFacade', 'MShellTrajectory',
    'ShellKeyFrame',
    'MShellEventTracer', 'MShellEvent', 'InterpreterStoppedEvent', 'ShellTaskDoneEvent',
]

MShellState: TypeAlias = Literal[
    'not_running',
    'paused',
    'running',
    'idle',
]

# 状态每帧都进上下文, 所以只给"我此刻卡在哪一条"这一条证据, 外加两行进度.
# 条数本身不是判据: 一条命令的 tokens 里已经含着它是哪一段 CTML —— 认出来, 就知道
# 我的计划执行到了第几步.
_PREVIEW_CHARS = 20
_PROGRESS_LINES_LIMIT = 2


def _command_preview(task: CommandTask | None) -> str:
    """The shortest honest answer to "which command is this" — its own CTML, truncated.

    A name says ``say``; the tokens say ``<say>好，我掉 interpret…``. The second one lets
    the reader locate itself inside the plan it wrote, which is the whole point of
    carrying it in every frame. Angle brackets are folded to ``‹ ›`` because the status
    rides inside an XML-shaped frame.
    """
    if task is None:
        return ''
    text = ' '.join(task.tokens.split())
    if len(text) > _PREVIEW_CHARS:
        text = text[:_PREVIEW_CHARS] + '…'
    return text.replace('<', '‹').replace('>', '›')


class MShellStatus(BaseModel):
    """shell 的运行状态"""
    state: MShellState = Field(description="state")
    executing: list[str] = Field(
        default_factory=list,
        description="executing commands, as `chan:command` (no call id)",
    )
    need_observe: int = Field(
        default=0,
        description="need observe"
    )
    progresses: dict[str, str] = Field(
        default_factory=dict,
        description="command task with progress",
    )
    pending: int = Field(
        default=0,
        description="pending task count",
    )
    executing_preview: str = Field(
        default='',
        description="the most recently started command, as a clipped `tokens` preview — "
                    "where the plan currently is",
    )
    pending_head: str = Field(
        default='',
        description="the next task to run — the one a newly emitted command would queue "
                    "behind — as a clipped `tokens` preview",
    )
    cancelled: int = Field(
        default=0,
        description="cancel task count",
    )
    completed: int = Field(
        default=0,
        description="completed task count",
    )
    failed: int = Field(
        default=0,
        description="failed task count",
    )

    @classmethod
    def new(cls, shell: MOSShell, interpreter: Interpreter | None = None) -> 'MShellStatus':
        """返回 shell 的运行时状态快照 """
        interpreter = interpreter or shell.interpreting()
        if not shell.is_running():
            state = 'not_running'
        elif shell.is_paused():
            state = 'paused'
        elif interpreter is not None and interpreter.is_running():
            state = 'running'
        elif shell.is_idle():
            state = 'idle'
        else:
            state = 'running'
        if interpreter is None:
            return MShellStatus(state=state)

        completed = 0
        cancelled = 0
        failed = 0
        observe = 0
        progresses = {}
        pending = 0
        pending_head: CommandTask | None = None
        executing = []
        last_executing: CommandTask | None = None
        for task in interpreter.managing_tasks().values():
            if task.observe():
                observe += 1
            if task.cancelled():
                cancelled += 1
            elif e := task.exception():
                failed += 1
            elif task.done():
                completed += 1
            elif task.state == "executing":
                executing.append(task.caller_name())
                last_executing = task
                if task.progress:
                    progresses[task.caller_name()] = task.progress
            else:
                pending += 1
                # 只留队头: 它决定"我刚发的命令要等谁". 往后几条会随着人的插话重排, 记了也不准.
                if pending_head is None:
                    pending_head = task

        return MShellStatus(
            state=state,
            need_observe=observe,
            completed=completed,
            cancelled=cancelled,
            failed=failed,
            pending=pending,
            pending_head=_command_preview(pending_head),
            executing=executing,
            executing_preview=_command_preview(last_executing),
            progresses=progresses,
        )

    def description(self, tag: str = "status") -> str:
        if self.state != 'running':
            return f"<{tag} {self.state}/>"
        body_lines = []
        if self.cancelled:
            body_lines.append('cancelled: %d' % self.cancelled)
        if self.failed:
            body_lines.append('failed: %d' % self.failed)
        if self.completed:
            body_lines.append('completed: %d' % self.completed)
        if self.need_observe:
            body_lines.append('need_observe: %d' % self.need_observe)
        if self.executing:
            # 只给最新那一条的原文: 认出它是哪一段 CTML, 就知道自己的计划跑到哪儿了.
            # 比命令名有用 —— 名字说 "say", 原文说 "say 的哪一句".
            last = f' — {self.executing_preview}' if self.executing_preview else ''
            body_lines.append('executing: %d%s' % (len(self.executing), last))
            for caller, progress in list(self.progresses.items())[:_PROGRESS_LINES_LIMIT]:
                progress = progress.replace("\n", ' ')
                body_lines.append(f" {caller}: {progress}")
        if self.pending:
            next_note = f' — {self.pending_head}' if self.pending_head else ''
            body_lines.append('pending: %d%s' % (self.pending, next_note))
        if not body_lines:
            return f"<{tag} {self.state}/>"
        body = "\n".join(body_lines)
        return f"<{tag} {self.state}>\n{body}\n</{tag}>"


def _today_anchor() -> str:
    """绝对日期锚, 形如 2026-08-20+8. 帧里的 D 短时间戳由它补全年月."""
    now = datetime.datetime.now(tz.gettz())
    offset = now.utcoffset()
    tz_str = ""
    if offset is not None:
        total = int(offset.total_seconds())
        sign = '+' if total >= 0 else '-'
        total = abs(total)
        hours, minutes = divmod(total, 3600)
        tz_str = f"{sign}{hours}" if minutes == 0 else f"{sign}{hours}:{minutes:02d}"
    return now.strftime('%Y-%m-%d') + tz_str


class MShellContextFacade:
    """
    Shell 上下文获取函数的 Facade
    """

    def __init__(self, shell: "MOSShell", *selected_channels: ChannelFullPath):
        self.shell = shell
        _selected_channels = []
        _selected_channel_wildcards = []
        for channel_path_match_pattern in selected_channels:
            # 允许后缀通配符匹配.
            if channel_path_match_pattern.endswith('*'):
                _selected_channel_wildcards.append(channel_path_match_pattern[:-1])
            else:
                _selected_channels.append(channel_path_match_pattern)

        self._selected_channels = _selected_channels
        self._selected_channel_wildcards = _selected_channel_wildcards
        self._accept_all = len(self._selected_channels) == 0 and len(self._selected_channel_wildcards) == 0

    def _select(self, metas: dict[ChannelFullPath, ChannelMeta]) -> dict[ChannelFullPath, ChannelMeta]:
        if self._accept_all:
            return dict(sorted(metas.items(), key=lambda item: item[0]))
        result = {}
        for path in self._selected_channels:
            if path in metas:
                result[path] = metas[path]
        if len(self._selected_channel_wildcards) > 0:
            for path in metas.keys():
                if path in result:
                    continue
                for wildcard in self._selected_channel_wildcards:
                    if path.startswith(wildcard):
                        result[path] = metas[path]
                        break
        # 确保排序符合预期.
        return dict(sorted(result.items(), key=lambda item: item[0]))

    def meta_instruction(self) -> str:
        """返回 shell 自己的 meta instruction, 通常主要是 ctml (logos) 语法"""
        return self.shell.meta_instruction()

    def channel_metas(self, available_only: bool = True) -> dict[ChannelFullPath, ChannelMeta]:
        """有序排列 metas. 每次向 shell 动态取活数据."""
        # 不走快照: shell 的 meta 重生成不止发生在 shell 层的 refresh_metas 上 ——
        # node/tree 级刷新、virtual children 变化、channel 自刷都会改 tree 里的 meta,
        # 快照会漏掉这些变化, 让帧差分把已经变了的表面当成未变而吞掉.
        metas = self.shell.channel_metas(available_only=False)
        result = self._select(metas)
        if available_only:
            return {key: meta for key, meta in result.items() if meta.available}
        return result

    def get_channel_meta(self, path: ChannelFullPath) -> ChannelMeta | None:
        """获取指定的 channel meta"""
        return self._select(self.shell.channel_metas(available_only=False)).get(path)

    @staticmethod
    def render_full_facade(metas: dict[ChannelFullPath, ChannelMeta]) -> str:
        """从给定的 metas 快照渲染完整操作表面 (不读 live 缓存)."""
        lines = [f'<today>{_today_anchor()}</today>']
        for path, channel_meta in metas.items():
            prompter = ChannelMetaPrompter(path, channel_meta)
            lines.append(prompter.full_facade())
        return "\n".join(lines)

    def full_facade(
            self,
            available_only: bool = True,
    ) -> str:
        """shell 当前状态的完整操作表面. 包含 instruction 和运行时信息."""
        return self.render_full_facade(self.channel_metas(available_only=available_only))

    def get_channel_full_facade(self, path: ChannelFullPath) -> str:
        """指定channel 的操作表面, 包含除 context messages 之外的全量信息. """
        meta = self.get_channel_meta(path)
        if meta:
            return ChannelMetaPrompter(path, meta).full_facade()
        return ''

    def dynamic_context(self) -> dict[ChannelFullPath, list[Message]]:
        """获取动态上下文"""
        metas = self.channel_metas(
            available_only=True,
        )
        result = {}
        for path, channel_meta in metas.items():
            prompter = ChannelMetaPrompter(path, channel_meta)
            result[path] = prompter.dynamic_context_messages()
        return result

    def channels_description(self) -> str:
        """全量 channel 的 name + description 描述信息. 通常用于筛选. """
        from ghoshell_common.helpers import yaml_pretty_dump
        metas = self.channel_metas(available_only=True)
        kv = {path: meta.description or "(no desc)" for path, meta in metas.items()}
        return yaml_pretty_dump(kv)

    def status(self) -> MShellStatus:
        """返回当前的状态. """
        return MShellStatus.new(self.shell)


class MShellEvent(ABC):
    """shell 的流式运行时事件. """
    index: int
    created: float
    need_observe: bool

    @abstractmethod
    def as_messages(self) -> list[Message]:
        ...


@dataclass
class ShellTaskDoneEvent(MShellEvent):
    """一个 command task 完成了. """
    index: int
    created: float
    caller: str
    task_id: str
    messages: list[Message]
    need_observe: bool

    @classmethod
    def from_command_task(cls, task: CommandTask) -> Self | None:
        if not task.done():
            return None
        return ShellTaskDoneEvent(
            index=0,
            task_id=task.cid,
            caller=task.caller_name(),
            messages=task.task_result().as_messages(),
            created=time.time(),
            need_observe=task.task_result().observe,
        )

    def as_messages(self) -> list[Message]:
        return self.messages


def _last_caller(callers: dict[str, str]) -> str:
    """取 cid → caller_name 映射的最后一个 (插入序 = 编译序), 即模型最后写下的那条."""
    if not callers:
        return ""
    return next(reversed(callers.values()))


@dataclass
class InterpreterStoppedEvent(MShellEvent):
    index: int
    created: float
    state: str  # done / interrupted / error, 来自 Interpretation.state()
    error: str = ""  # exception 文本, 无异常时为空
    completed: int = 0
    cancelled: int = 0
    failed: int = 0
    last_cancelled: str = ""  # 最后被砍的 task 身份 (caller_name())
    last_failed: str = ""  # 最后失败的 task 身份 (caller_name())
    need_observe: bool = False

    @classmethod
    def from_interpreter(cls, interpreter: Interpreter) -> Self:
        interpretation = interpreter.interpretation()
        return InterpreterStoppedEvent(
            index=0,
            created=time.time(),
            state=interpretation.state(),
            error=interpretation.exception,
            completed=len(interpretation.success_tasks),
            cancelled=len(interpretation.cancelled_tasks),
            failed=len(interpretation.failed_tasks),
            last_cancelled=_last_caller(interpretation.cancelled_tasks),
            last_failed=_last_caller(interpretation.failed_tasks),
            need_observe=interpreter.interpretation().observe,
        )

    def as_messages(self) -> list[Message]:
        body_lines = []
        if self.completed:
            body_lines.append(f"completed {self.completed}")
        if self.cancelled:
            body_lines.append(f"cancelled {self.cancelled}")
            if self.last_cancelled:
                body_lines[-1] += f", last {self.last_cancelled}"
        if self.failed:
            body_lines.append(f"failed {self.failed}")
            if self.last_failed:
                body_lines[-1] += f", last {self.last_failed}"
        if self.error:
            body_lines.append(f"error: {self.error}")
        if not body_lines:
            # 空结算 (无 completed/cancelled/failed/error) 无投影价值, 返回空列表.
            return []
        # state 折进标签作裸词: <logos done|interrupted|error>. 空值属性渲染为裸词 (MessageMeta.gen_attributes_str).
        message = Message.new(
            tag='logos',
            attributes={self.state: ''},
            timestamp=False,
        ).with_content('\n'.join(body_lines))
        return [message]


@dataclass
class ShellKeyFrame:
    """ Shell 运行时的关键帧数据, 它记录了 shell 的瞬间状态. """

    epoch_index: int  # 在一个 shell trajectory 中的第几个 epoch.
    index: int  # 帧序号 (在 trajectory epoch 中的位置), 由 commit 递增; 推进 diff 基线用.
    events: list[MShellEvent]  # 这一帧 会要提取出来的 shell events
    need_observe: bool
    status: MShellStatus  # 生产 Frame 瞬间的状态.
    previous_metas: dict[ChannelFullPath, ChannelMeta]  # 上一帧持有的关键帧 shell metas.
    metas: dict[ChannelFullPath, ChannelMeta]  # 当前帧获取时的 shell 状态.
    created: float  # 创建的 timestamp
    tracer_index: int = 0  # 抓帧瞬间的事件水位, 仅用于 tracer.drain; 与帧序号 index 正交.
    committed: bool = False  # 是否已经完成了确认. 如果没有完成确认, 缓冲不会更新.

    def facade_delta(self) -> str:
        """比较 metas 后返回 shell 变更后的数据表面.

        上一帧有而当前帧没有的 channel, emit 墓碑标记, 让模型知道它已下线.
        """
        lines = []
        for path in sorted(set(self.previous_metas) | set(self.metas)):
            meta = self.metas.get(path)
            if meta is None:
                lines.append(f'<channel path="{path}" removed/>')
                continue
            previous_meta = self.previous_metas.get(path)
            if previous_meta is None:
                facade = ChannelMetaPrompter(path, meta).full_facade()
            else:
                facade = ChannelMetaPrompter(path, previous_meta).diff_facade(meta)
            if facade:
                lines.append(facade)
        return "\n".join(lines)

    def drained_event_messages(self) -> list[Message]:
        """从历史中抽取的命令事件消息. 无事件时返回空列表; 有事件时外包 <events> 容器."""
        result = []
        for event in self.events:
            # 每个 event 的 as_messages 自带空事件规则: 无投影价值的 event 返回空列表.
            result.extend(event.as_messages())
        if result:
            return [
                Message.new().with_content("<events>"),
                *result,
                Message.new().with_content("</events>"),
            ]
        return []

    def dynamic_context_messages(self) -> list[Message]:
        result = []
        for path, meta in self.metas.items():
            if meta.available and meta.context:
                messages = ChannelMetaPrompter(path, meta).dynamic_context_messages()
                result.extend(messages)
        return result

    def project(
            self,
            *,
            now: float | None = None,
            with_dynamic: bool = True,
            with_status: bool = True,
    ) -> list[Message]:
        """投影本帧为消息列表.

        :param now: 发送时刻, 作帧级时间锚. 请求重试时应重新传入当前时间,
            避免模型把上次发送时刻误认为 now. 缺省用帧的 created.
        :param with_dynamic: 是否携带 channel 的动态讯息 (每轮都可能不一样, 属于 hot 数据).
        :param with_status: 是否携带 status 状态信息.
        """
        result = []
        # 返回 drain 的事件.
        drained_event_messages = self.drained_event_messages()
        if drained_event_messages:
            result.extend(drained_event_messages)

        # 返回 shell status 数据.
        if with_status:
            result.append(Message.new().with_content(self.status.description()))

        # 返回当前 context messages (channel 运行时数据, 有则发).
        if with_dynamic:
            if context := self.dynamic_context_messages():
                result.append(Message.new().with_content("<context>"))
                result.extend(context)
                result.append(Message.new().with_content("</context>"))
        # 返回 facade delta
        delta = self.facade_delta()
        if delta:
            result.append(Message.new(tag="facade-delta").with_content(delta))
        if len(result) == 0:
            return result

        at_ts = now if now is not None else self.created
        at = format_timestamp(datetime.datetime.fromtimestamp(at_ts, tz.gettz()))
        result = [
            Message.new().with_content(f'<mosshell at="{at}">'),
            *result,
            Message.new().with_content("</mosshell>"),
        ]
        return result


class MShellEventTracer(Tracer):
    """
    自动注册到 Shell, 观测 shell 的运行状态. 
    """

    def __init__(
            self,
            shell: MOSShell,
            index: int = 0,
            max_shell_events: int = 1000,
            logger: logging.Logger = None,
    ):
        self.shell = shell
        self._last_event_index: int = index
        self._closed = False
        self._shell_events: list[MShellEvent] = []
        self._shell_events_lock = threading.Lock()
        self._max_shell_events = max_shell_events
        self._need_observe_callbacks: set[Callable[[MShellEvent], None]] = set()
        self.shell.add_tracer(self)
        self._logger = logger or logging.getLogger(self.__class__.__name__)

    @property
    def index(self) -> int:
        return self._last_event_index

    def close(self):
        self._closed = True

    def peek(self) -> tuple[list[MShellEvent], int]:
        with self._shell_events_lock:
            return self._shell_events.copy(), self._last_event_index

    def drain(self, index: int) -> list[MShellEvent]:
        with self._shell_events_lock:
            events = self._shell_events.copy()
            result = []
            for event in events:
                if event.index > index:
                    break
                result.append(event)
            self._shell_events = self._shell_events[len(result):]
        return result

    def is_running(self) -> bool:
        return not self._closed

    def is_closed(self) -> bool:
        return self._closed

    def when_need_observe(self, callback: Callable[[MShellEvent], None]) -> Callable[[], None]:
        self._need_observe_callbacks.add(callback)

        def _disposer():
            if callback in self._need_observe_callbacks:
                self._need_observe_callbacks.discard(callback)

        return _disposer

    def on_task_pushed(self, task: CommandTask) -> None:
        return None

    def on_task_done(self, task: CommandTask) -> None:
        if self._closed:
            return
        self._append_event(ShellTaskDoneEvent.from_command_task(task))

    def on_interpreter_stopped(self, interpreter: Interpreter) -> None:
        if self._closed:
            return
        self._append_event(InterpreterStoppedEvent.from_interpreter(interpreter))

    def _append_event(self, event: MShellEvent | None) -> None:
        if event is None:
            return
        with self._shell_events_lock:
            self._last_event_index += 1
            event.index = self._last_event_index
            self._shell_events.append(event)
            while len(self._shell_events) > self._max_shell_events:
                self._shell_events.pop(0)
        # need_observe 事件触发通知回调. 在锁外 fire, 避免回调回入 tracer 造成死锁.
        if event.need_observe:
            for callback in self._need_observe_callbacks:
                callback(event)


class MShellTrajectory:
    """有状态的观测轨迹."""

    def __init__(
            self,
            shell: "MOSShell",
            selected_channels: list[ChannelFullPath] | None = None,
    ):
        """
        :param shell: 持有一个 MOSShell 
        :param selected_channels: 约束 Trajectory 的追踪面, 可以用来做注意力. 
        """
        self._selected_channels = selected_channels or []
        self.facade = MShellContextFacade(shell, *self._selected_channels)
        self.shell = shell
        self.logger = shell.container.get(logging.Logger) or logging.getLogger(__name__)
        self._epoch_index = 0
        self._tracer: MShellEventTracer | None = None
        # peek/commit 前均有 _check_running (要求已 aenter), 而 aenter -> new_epoch
        # 才真正初始化 _last_frame; 此处留 None 即可, 无需制造 dummy 帧.
        self._last_frame: ShellKeyFrame | None = None
        # 帧序号游标 (ack_id 语义) — 每 commit 一帧递增, 驱动 diff 基线推进;
        # 与 tracer 的事件水位 (_last_event_index) 正交, 见 ShellKeyFrame.index/tracer_index.
        self._frame_index: int = 0
        # epoch 起点的 metas 快照 — epoch_start_point 与首帧 diff 的同源基准.
        self._baseline_metas: dict[ChannelFullPath, ChannelMeta] = {}
        # need_observe 订阅 — 归属轨迹生命周期, 不随 epoch 重建丢失.
        self._need_observe_callbacks: set[Callable[[MShellEvent], None]] = set()
        self._started = False
        self._stopped = False

    def is_running(self) -> bool:
        return self._started and not self._stopped and self._tracer is not None

    def _check_running(self):
        if not self.is_running():
            raise RuntimeError(f"ShellTrajectory is not running.")

    def new_epoch(self) -> None:
        """从头开始观测, 清空观测结果, 进入新的 epoch.

        一次性快照 ``_baseline_metas``, 同时赋给 ``_last_frame`` 的
        ``previous_metas`` 与 ``metas`` (对称): 全量 facade 由 ``epoch_start_point``
        渲染并交由 epoch 在"第零帧"交付一次; 首帧 ``peek`` 以 ``_baseline_metas`` 为
        ``previous_metas`` (经 ``_last_frame.metas``), 与 live metas 内容比对,
        未变更时 diff 为空 — 不重复渲染全量 facade.
        """
        if self._tracer:
            self._tracer.close()
            self._tracer = None
        self._epoch_index += 1
        # create new tracer.
        self._tracer = MShellEventTracer(self.shell)
        # 新 tracer 重新挂上轨迹级 dispatcher; 否则 need_observe 订阅在新 epoch 静默失效.
        self._tracer.when_need_observe(self._dispatch_need_observe)
        self._baseline_metas = self.facade.channel_metas(available_only=True)
        # 新 epoch 重置帧序号游标; 第零帧 (baseline) 帧号 = 0.
        self._frame_index = 0
        self._last_frame: ShellKeyFrame = ShellKeyFrame(
            index=0,
            events=[],
            previous_metas=self._baseline_metas,
            status=self.facade.status(),
            metas=self._baseline_metas,
            created=time.time(),
            epoch_index=self._epoch_index,
            tracer_index=self._tracer.index,
            need_observe=False,
        )

    def epoch_start_point(self, refresh: bool = True) -> str:
        """返回本 epoch 起点的全量 facade (从 ``_baseline_metas`` 快照渲染, 非 live).

        ``refresh=True`` 先 ``new_epoch()`` 重新快照 baseline 再渲染; ``refresh=False``
        渲染当前 epoch 的 baseline. 首帧 ``peek`` 的 ``previous_metas`` 同用这份
        baseline, 因此首帧 facade_delta 天然是 delta, 不与 ``<epoch>`` 重复.
        """
        if refresh:
            self.new_epoch()
        return self.facade.render_full_facade(self._baseline_metas)

    def _dispatch_need_observe(self, event: MShellEvent) -> None:
        """转发 need_observe 事件到轨迹级订阅者.

        tracer 是事件的触发点, 而 new_epoch 每次都会换一个新 tracer 实例; 所以新
        tracer 只挂这一个稳定 dispatcher, 订阅集由轨迹持有, 跨 epoch 不丢.
        """
        for callback in self._need_observe_callbacks:
            callback(event)

    def when_need_observe(self, callback: Callable[[MShellEvent], None]) -> Callable[[], None]:
        """订阅 need_observe 事件 — 订阅归属轨迹生命周期, 跨 epoch 重建存活."""
        self._need_observe_callbacks.add(callback)

        def _disposer():
            if callback in self._need_observe_callbacks:
                self._need_observe_callbacks.discard(callback)

        return _disposer

    def peek(self) -> ShellKeyFrame:
        """生成一个当前帧的快照. 非破坏: 不推进帧序号, 也不 drain 事件."""
        self._check_running()
        events, event_index = self._tracer.peek()
        need_observe = False
        for e in events:
            if e.need_observe:
                need_observe = True
                break
        return ShellKeyFrame(
            # 帧序号是"待 commit"的下一帧; 只有 commit 才真正推进游标.
            index=self._frame_index + 1,
            epoch_index=self._epoch_index,
            events=events,
            previous_metas=self._last_frame.metas,
            status=self.facade.status(),
            metas=self.facade.channel_metas(available_only=True),
            created=time.time(),
            tracer_index=event_index,
            need_observe=need_observe,
        )

    def commit(self, frame: ShellKeyFrame) -> bool:
        """ack 一个 snapshot: drain 事件 + 无条件推进 diff 基线.

        返回 False 仅表示该帧已过时 (帧号 ≤ 上次已 ack 帧号), 重复 ack 同一帧或更旧的帧.
        """
        self._check_running()
        if frame.index <= self._last_frame.index:
            return False
        _ = self._tracer.drain(frame.tracer_index)
        frame.committed = True
        self._last_frame = frame
        self._frame_index = frame.index
        return True

    def pop_frame(self) -> ShellKeyFrame:
        """"""
        snapshot = self.peek()
        self.commit(snapshot)
        return snapshot

    async def __aenter__(self) -> 'MShellTrajectory':
        if self._stopped:
            raise RuntimeError(f"ShellTrajectory is stopped, create a new one.")
        if not self.shell.is_running():
            raise RuntimeError(f"Shell is not running for ShellTrajectory.")
        if self._started:
            return self
        self._started = True
        self.new_epoch()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._tracer:
            self._tracer.close()
            self._tracer = None
        self._stopped = True
