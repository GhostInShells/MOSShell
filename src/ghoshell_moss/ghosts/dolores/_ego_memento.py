"""EgoMementoManager — ghost 级的 memento 旁路服务 (由 ghost 持有, 注入 ego).

职责边界 (决策落点):

- **锚点**: ``commit()`` 组 ``DshSessionRef`` + 写 memento. metadata = ``{ref, prev_turn}``,
  memento 只存不解析. 区间取「已完成的 turn」(追认): 签发时 turn/end 已知, usage 齐整.
- **view / 切点**: ``aview_message()`` 给 ghost 的 memories; ``compact_cut_turn()`` 给 compact 的
  安全切点 (SCS = tip commit 的 start_turn).
- **阈值**: ``evaluate()`` 是纯算法. **窗口状态 (window_base / warned) 在 ego**, 不在这里 ——
  manager 不托管 ego 的运行时状态. 每个 commit 重置滑动窗口.
- **旁路 note 生产**: ``schedule_note()`` 为每个锚点排一个一次性 ``asyncio.Task``; task 在
  commit 的 ``end_seq`` 上跑一轮 ``chat_off_record`` (effort off; 保留会话自己的 tools —— 清空
  tools 会另起一条前缀缓存族, 整段上下文重读), 消息体是 ``<emanation-reminder task="memento.note">``
  容器: 静态格式规则在 memento channel 的 instruction 里, 应身身份与输出契约在容器里.
  取回 plain text 写进 note. 重试 / 失败 / fallback 全在 task 内: 模型不可用按 ``note_retry_timeout``
  退避重试, 到 deadline 仍失败就留空 + named notice; 内容失败写 terminal error note.
  **没有第二次补写机制** —— task 是唯一写入者; 关停时在飞的 task 取消, 空 note 就空着.
- **补漏**: 退役. 空 note 由 named notice 暴露; 不再有开机回扫 / 第二套派发.

dep 只有不可变项 (connection / memento / config / logger / prompt_manager) —— 这些是它干活的
工具, 不是 ego 状态.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import itertools
import logging
import shutil
from collections.abc import Callable
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

from pydantic import BaseModel, Field
from typing_extensions import Self

from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    ContentBlock,
    DshSessionAnchor,
    DshSessionRef,
    TokenUsage,
    event_from_dict,
    render_transcript,
)
from ghoshell_moss.ghosts.dolores.constants import NIRMANAKAYA, NIRMANAKAYA_REMINDER
from ghoshell_moss.ghosts.dolores.emanation.task import (
    EmanationChatError,
    EmanationTasks,
    emanation_position,
    log_emanation_usage,
)
from ghoshell_moss.ghosts.dolores.mindset.ego_lifecycle import CommitEvent, CommitNoteEvent
from ghoshell_moss.ghosts.dolores.mindset.prompter import (
    DefaultPrompterKeys,
    PromptManager,
)
from ghoshell_moss.ghosts.dolores.mindset.seeds import MEMENTO_CHAT_SEED
from ghoshell_moss.memento.abcd import (
    MAIN,
    BranchAddr,
    BranchEvent,
    BranchRef,
    BranchView,
    CommitRef,
    CommitView,
    Note,
    StagedFile,
)
from ghoshell_moss.memento.aio import AioBranch, AioMemento
from ghoshell_moss.message import Message, format_zone

from .mementos import DoloresMementoManager

if TYPE_CHECKING:
    from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection

__all__ = [
    "BrokenCommitError", "BypassCommit", "BypassState",
    "CommitDecision", "CommitDigest", "EgoMementoConfig", "EgoMementoManager",
    "SourceUnreadableError",
    "validate_branch_name",
]

# metadata 约定 (memento 只存不解析).
_REF_KEY = "ref"
_PREV_TURN_KEY = "prev_turn"

# read 路由: 收 {ref} 回 {events}, 源 log 的 turn 区间原始切片 (live-or-cold).
_READ_ROUTE = "/moss-api/ghost/dolores/read"

# 旁路的思考强度. 不是"越省越好": `off` 会把 reasoning 块从 prompt 里拿掉, 请求因此换一条前缀
# 缓存族 (实测同一会话: 179k → 141k, 主回合的热一点吃不到). `low` 与主回合 (max) 同族, 又只付
# 少量思考 token —— 在 deepseek 家族上, 这是唯一"快、且命中"的档.
_BYPASS_EFFORT = "low"
# 旁路摘要前置上下文: 只展开最近 1 条已就绪的 commit message 作前文.
_NOTE_PRIOR_COUNT = 1
# 旁路治理表的保留窗口: 只留最近 N 条运行记录 (笔记本身在 memento, 这里只是观测面).
_BYPASS_KEEP = 64

# Branch names become `{name}.ref.json` under the owner root, so they must stay path-safe.
# The ego's own main line is reserved: a name reused after archive would make two identities
# answer to one word in the branch list.
_FORBIDDEN_BRANCH_NAMES = {".", ".."}


def validate_branch_name(name: str, *, reserved: set[str] | None = None) -> str:
    """Keep a branch name safe as a file stem and out of the ego's reserved words."""
    cleaned = (name or "").strip()
    if not cleaned:
        raise ValueError("branch name must not be empty")
    if cleaned in _FORBIDDEN_BRANCH_NAMES or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise ValueError(f"branch name '{name}' is not a safe file name")
    if cleaned.startswith("."):
        raise ValueError(f"branch name '{name}' must not start with '.'")
    if reserved and cleaned in reserved:
        raise ValueError(f"branch name '{name}' is reserved")
    return cleaned


def _local(created: datetime) -> datetime:
    """The record's instant on the body's clock — the OS zone, read at render time.

    Records store an absolute instant; which clock a reader sees is a rendering question,
    and the answer is always "the body's current clock". Nothing here freezes a frame.
    """
    return created.astimezone()


def stamp_zone(created: datetime) -> str:
    """``+8`` / ``-5`` / ``+5:30`` — the offset of the clock being displayed; empty when naive."""
    return format_zone(created)


def stamp_day(created: datetime) -> str:
    """``2026-11-13+8`` — the calendar day on the body's clock, zone attached.

    Absolute on purpose: the branch spans months, and a bare ``D13`` cannot say which
    month it belongs to. The zone rides along so a bare clock underneath it stays
    unambiguous.
    """
    local = _local(created)
    return f"{local.strftime('%Y-%m-%d')}{stamp_zone(local)}"


def stamp_clock(created: datetime) -> str:
    """``15:09`` — time of day on the body's clock; the day above already carries the zone."""
    return _local(created).strftime("%H:%M")


def stamp(created: datetime) -> str:
    """``2026-11-13 15:09+8`` — the whole stamp, for things that sit outside a ``<day>``."""
    local = _local(created)
    return f"{local.strftime('%Y-%m-%d %H:%M')}{stamp_zone(local)}"


class BrokenCommitError(RuntimeError):
    """chat 的目标 commit 的 message 是坏占位 (非真摘要), 不可对话."""


class SourceUnreadableError(RuntimeError):
    """源 session 读不出来: 当前 dsh 拒绝这份存档, 且上游没有兼容接口.

    不是 commit 内容坏, 是**存储格式与当前 harness 不兼容** —— 典型是 0.1.5 时代写的 ego
    session 在 0.2.0 的 v4 不变式 (surface 首节点必须是受保护的 system/message) 下不合法,
    冷读时被 dsh 的格式校验拒掉 (``stored log is corrupt: … requires a protected first
    surface head`` / ``migration refuses the transformed artifact``).

    处置: **显式抛出, 不回落不猜**. 每读一次就报一次 —— 让调用方看见"这里确实没了", 而不是
    拿到一段像正文的半成品. 上游没有兼容读接口 (0.2.1-rc.2 里这条规则一字未改), 所以这是
    终态, 不是待修项.
    """


class EgoMementoConfig(BaseModel):
    """``.dolores.yml`` 的 ``memento:`` 段. Field 默认即兜底."""

    branch_name: str = Field(default="main", description="ego 提交的 memento branch (ghost 启动时取其/建).")
    view_limit: int = Field(
        default=6,
        description="Branch.view(n=..) — 最近 n 条进 memory view (详展窗口).",
    )
    digest_titles: int = Field(
        default=20,
        description=(
            "折叠段 (earlier) 保留多少条 title. 其余只有 count + 坐标区间 —— 这是个预算, "
            "不是渲染全部 commit 的承诺."
        ),
    )
    warn_tokens: int = Field(
        default=50_000,
        description="K: 距上次 commit 的窗口增量 token 达此值, 插**一次** commit 提醒 (每窗口).",
    )
    force_tokens: int = Field(
        default=100_000,
        description="T: 达此值强制建锚点. 置 0 = 每 turn commit (验证期用).",
    )
    compact_tokens: int = Field(
        default=600_000,
        description=(
            "C: 上下文**绝对**窗口上限 (最近一次调用的 prompt 大小). 达此值且上一 run 有效时, "
            "下一个 run 启动前做 compact (原地 surface replace, 替换内容 = memory 视图). "
            "应设成实际模型 context window 的某比例 (架构师量级 400k-800k, 取中位). 0 = 关闭自动 compact."
        ),
    )
    note_max_tokens: int = Field(
        default=4096,
        description=(
            "note 请求的输出上限 (thinking + title + body). low 档下思考与正文共享这个天花板; "
            "正文预算另见 note_body_tokens."
        ),
    )
    note_body_tokens: int = Field(
        default=1500,
        description=(
            "note 正文的预算 —— 写进 commit note 规则 (channel instruction 与旁路请求共用). "
            "title 另计. 与 note_max_tokens 分开: 前者是给模型看的约束, 后者是请求的硬天花板."
        ),
    )
    note_retry_timeout: float = Field(
        default=180.0,
        description="note task 对模型不可用的总重试窗口 (秒); 到点仍失败 → 留空 + named notice.",
    )
    note_backoff_base: float = Field(
        default=5.0,
        description="note task 退避基数 (秒), 指数增长, 单次等待封顶 60s.",
    )


class BypassState(str, Enum):
    """旁路任务的运行状态 (manager 持有的治理状态; note 本身的真值在 memento, 不在这里)."""

    RUNNING = "running"  # 旁路任务在飞
    READY = "ready"  # note 已落
    FAILED = "failed"  # 内容失败已写 error note; 模型不可用到 deadline 则留空 (内容仍可 read)


@dataclasses.dataclass
class BypassCommit:
    """一个被旁路治理的 commit: 切点 ref + 状态 + 在飞任务."""

    commit_id: str
    ref: DshSessionRef
    state: BypassState = BypassState.RUNNING
    task: asyncio.Task | None = None


class CommitDigest(BaseModel):
    """一条 commit 的列表条目 —— ``git log --oneline`` 的 seq + title, 带 body 做详情."""

    coord: str = Field(description="坐标 ``{branch_index}-{seq}``, read/chat 都用它。")
    seq: int = Field(default=0, description="branch 内 commit 序号。")
    title: str = Field(default="", description="message 首行。")
    body: str = Field(default="", description="message 其余部分 (详情)。")
    created: datetime | None = Field(default=None)
    broken: bool = Field(default=False, description="message 是坏占位 (chat 不可用)。")


class CommitDecision(str, Enum):
    """turn/end 一次阈值判定的结果 (纯算法输出, 由 ego 执行)."""

    NONE = "none"
    WARN = "warn"
    FORCE = "force"


def _input_size(usage: TokenUsage) -> int:
    """一次调用的窗口输入大小 = 未缓存 input + cache read (两者都进了 prompt)."""
    return usage.inputTokens + (usage.cacheReadTokens or 0)


# 源存档读不出来时, dsh 的两类错误文本 (错误码不可控, 只认稳定关键字):
# 1. 格式代际不支持 —— 迁移/解码层直接 refuse;
# 2. 存档不满足当前格式不变式 —— 校验层判它 corrupt, 但字节没坏.
_UNREADABLE_MARKERS = (
    "SessionFormatUnsupported",
    "reads only v3",
    "log format v4",
    "stored log is corrupt",
    "requires a protected first surface head",
    "refuses the transformed artifact",
)


def _is_unreadable_source(exc: Exception) -> bool:
    """这个错误是不是"源存档读不出来" (格式不兼容), 而不是"旁路本身失败".

    读不了 ≠ commit 内容坏: 前者是版本漂移, 后者是摘要没产出. 读侧要显式抛
    (:class:`SourceUnreadableError`), 旁路则走 ``_skip`` —— 不写 error note, 不标 broken.
    """
    text = str(exc)
    return any(marker in text for marker in _UNREADABLE_MARKERS)


def _unreadable_reason(exc: Exception) -> str:
    """压一行可读原因: 去掉 dsh 的 (raw log: /abs/path) 尾巴 —— 路径不进模型上下文."""
    text = str(exc)
    cut = text.find("(raw log:")
    if cut >= 0:
        text = text[:cut].rstrip(" ;:")
    return text


_DEFAULT_BRANCH_GROUND = """\
# this line has no cognitive face yet

Write one only when it earns its place. Until then this is a skeleton, not content — do not
mistake it for someone's thinking.

- **Why this line exists** — the direction, in a paragraph; not a task list.
- **Where it stands** — what is done, decided, open.
- **What it waits on** — time, a reply, a meeting; naming the wait keeps an idle line from
  reading as a stalled one.
- **Next** — one concrete move, if there is one.

Keep it short: it is read every time the line opens, and its value is density, not coverage.
When something stops mattering it belongs in a commit — the drawer — not in this file; a
surface that only grows is worse than none.
"""


class EgoMementoManager:
    """ghost 级的 memento 旁路服务. 见模块 docstring."""

    def __init__(
            self,
            *,
            connection: DshConnection,
            memento: AioMemento,
            config: EgoMementoConfig | None = None,
            prompt_manager: PromptManager | None = None,
            emanation_tasks: EmanationTasks | None = None,
            mementos: DoloresMementoManager | None = None,
            seed_ground: Path | None = None,
            on_note_ready: Callable[[CommitNoteEvent], None] | None = None,
            on_commit: Callable[[CommitEvent], None] | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        self._connection = connection
        self._memento = memento
        # The process's owner registry: reads may name another owner, writes never do.
        self._mementos = mementos
        self._config = config or EgoMementoConfig()
        # The line the ego lives on **now**. The config only answers "where do I wake up";
        # a checkout moves this, not the config, so every read of the current line goes here.
        self._active_branch: str = config.branch_name or 'main'
        self._prompt_manager = prompt_manager
        # The shared off-record caller; None builds one from the same connection/prompt manager
        # (embedded tests), so the chat path stays one implementation.
        self._emanation_tasks = emanation_tasks
        # ``seed_ground`` is the directory a new line's ground is planted from — a ghost-home
        # asset (§ego-branch-ground). None = no seeding; the render falls back to absence.
        self._seed_ground = Path(seed_ground) if seed_ground is not None else None
        self._on_note_ready = on_note_ready
        self._on_commit = on_commit
        self._grounds = None  # DefaultGroundSet over the owner's branches/, built on first use
        self._unsubscribe = None
        self._logger = logger or get_moss_logger()
        # 旁路治理状态: 每个排过旁路的 commit → 它的切点 / 状态 / 在飞任务 (见 BypassCommit).
        self._bypass: dict[str, BypassCommit] = {}
        # The current line's lease: the manager holds it strongly so its caches stay warm;
        # other branches are only weakly referenced by the owner and are collected unused.
        self._current_branch: AioBranch | None = None

    @property
    def config(self) -> EgoMementoConfig:
        return self._config

    @property
    def active_branch(self) -> str:
        """The line the ego lives on now — runtime state; empty falls back to ``config.branch_name``.

        Config is "where I wake up"; this is "where I am". They differ between a checkout and
        the next restart, so nothing outside boot may read the config for the current line.
        """
        return self._active_branch

    def _scoped(self, owner: str | None) -> AioMemento:
        """The memento a read resolves against — this owner when nothing is named."""
        if owner is None:
            return self._memento
        if self._mementos is None:
            raise LookupError("memento owners are not wired into this runtime")
        return self._mementos.get(owner)

    def _default_branch(self, owner: str | None, name: str | None) -> str:
        """An unnamed line: the ego's current one, or the reference `main` for another owner."""
        if name:
            return name
        return self.active_branch if owner is None else MAIN

    def switch_branch(self, name: str) -> None:
        """Move the ego's identity onto another line — identity only; the transition is the caller's."""
        self._active_branch = validate_branch_name(name)
        # The lease belongs to the old line: drop it so the next read re-leases the new one.
        self._current_branch = None

    # ── 生命周期 (由 ghost 开启/关闭; 旁路任务归它治理) ───────────────

    async def __aenter__(self) -> Self:
        # The ego owns the per-branch conventions, so it is the one that plants a new line's
        # ground. memento only announces; it does not know what a ground is.
        if self._memento.readonly:
            # Someone forgot to hold the owner's write block: every anchor and note from here on
            # is refused, and the refusal would otherwise surface deep inside a task.
            self._logger.warning(
                "ego memento is read-only: the write block is not held — anchors and notes "
                "will be refused",
            )
        if self._unsubscribe is None:
            self._unsubscribe = self._memento.on_event(self._on_branch_event)
        self._current_branch = await self._memento.aget_branch(self.active_branch)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """关停: 取消在飞的旁路任务, 不等它们收尾.

        旁路 note 是 best-effort —— 缺 note 的 commit 就空着 (内容仍可 read), 为一个 LLM 调用把
        ghost 关闭拖住几秒不值得. 运行期排的旁路早就跑完了, 通常只有退出前刚排的那个会丢.
        丢下的空 note 不是永久空洞: named notice 会把它暴露给 ghost —— 没有第二次补写机制.
        """
        running = [run for run in self._bypass.values() if run.task is not None and not run.task.done()]
        for run in running:
            run.task.cancel()
        if running:
            await asyncio.gather(*(run.task for run in running), return_exceptions=True)
            self._logger.info("memento bypass: %d in-flight note run(s) dropped at shutdown", len(running))
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None

    @property
    def bypass(self) -> dict[str, BypassCommit]:
        """旁路治理状态的只读面 (观测/测试); note 本身的真值在 memento, 不在这里."""
        return self._bypass

    def active_branch_count(self) -> int:
        """How many lines are live — the switch that decides whether line verbs are worth showing.

        With one line there is nowhere to move, nothing to list and nothing to archive, so the
        memento channel keeps those verbs out of the ego's face until a fork earns them. A count
        that cannot be read answers 1: a failed read must never hide a verb that works.
        """
        try:
            return len(self._memento.list_branches())
        except Exception:
            return 1

    # ── 锚点 (写 memento) ────────────────────────────────────────

    async def commit(
            self,
            *,
            session_id: str,
            start_turn: int,
            end_turn: int,
            message: str = "",
            branch: str | None = None,
    ) -> CommitRef | None:
        """落一个锚点. 区间 = ``(start_turn, end_turn]`` —— **下界开、上界闭**, start = 上个 commit 的 end_turn.

        下界开意味着 turn ``start_turn`` 归**上一个** commit (它就是上一个的 ``end_turn``), 本段不重复
        覆盖它; 于是相邻 commit 严丝合缝 (``(0,1] (1,2]``), 新区间逐字抄旧的 ``end_turn`` 即可, 不需要 +1.
        ``start_turn == end_turn`` = 空区间 (没有新追认的 turn) → **不落锚点, 返回 None**.
        ``metadata.prev_turn`` 即 ``start_turn``.
        ``message`` 非空时顺便种子一条 note (便捷); 默认只落锚点 —— authoritative message 归 sidecar.
        ``branch`` 写在指定的线上而不是当前线 —— checkout 的两半必须在身份移动之前各就各位,
        到达那一半还住在别的线里。
        返回本 commit 的 ``CommitRef`` (``id``/``seq`` 供排 sidecar + 造 notice); 空区间返回 None.
        """
        if start_turn == end_turn:
            return None
        ref = DshSessionRef(session_id=session_id, start_turn=start_turn, end_turn=end_turn)
        target = await self._branch(branch)
        commit = await target.acommit(
            message=message,
            metatype="session",
            metadata={_REF_KEY: ref.model_dump(mode="json"), _PREV_TURN_KEY: start_turn},
        )
        # The anchor is durable now: hand the fact to the lifecycle. The callback is
        # synchronous (the bus spawns listeners), so a slow journal append never holds
        # the commit path.
        if self._on_commit is not None:
            self._on_commit(CommitEvent(
                commit_id=commit.id,
                coord=f"{target.index}-{commit.seq}",
                at=commit.created,
                branch=branch or self.active_branch,
                owner=self._memento.owner,
            ))
        return commit

    # ── 节点空间 (写者自己的地盘) ─────────────────────────────────

    async def memento_dir(self, coord: str, *, owner: str | None = None) -> str:
        """某条 commit 自己的目录地址 —— 只算地址, 不建、不读、不列.

        目录内容归写者; store 只遵守 ``MEMENTO.md`` 这个索引约定 —— 它的存在就是"这条锚点
        有 memento"的标记, 也是 ``_probe_memento`` 认的东西. 坐标不存在抛 ``KeyError``
        (命令侧转文本提示, 与 read/chat 同一条约定).
        """
        view = await self._require_commit(coord, owner=owner)
        return str(view.memento_file(self._scoped(owner).root).parent)

    # ── 旁路 (慢腿: 排任务归 manager, 生命周期同 ghost) ───────────────

    async def schedule_note(self, commit_id: str) -> None:
        """commit 后调用: 排一个一次性 note task —— 在 commit 的 end_seq 上跑一轮
        ``chat_off_record``, 产 message 写回 note.

        同一个 commit 只排一次 (幂等). **已经有 note 的不排** —— 旁路只补空白: ghost 自己
        写了 note (``commit(message=...)``), 那条 commit 就已经有作者了. 找不回切点 ref 的
        commit 跳过 (note 留空, 可 read).
        """
        if commit_id in self._bypass or await self._note_of(commit_id) is not None:
            return
        commit = await self._find_commit(commit_id)
        ref = self._ref_of(commit) if commit is not None else None
        if ref is None:
            self._logger.warning("memento bypass: commit %s has no cut ref, note stays empty", commit_id)
            return
        run = BypassCommit(commit_id=commit_id, ref=ref)
        self._bypass[commit_id] = run
        run.task = asyncio.create_task(self._guarded_note(run), name=f"memento-note-{commit_id}")
        self._prune_bypass()

    def _prune_bypass(self) -> None:
        """Keep the note-task registry bounded.

        The registry is an observation surface (per-commit run state), not the note itself —
        the note lives in memento. A long-running ghost schedules one entry per commit, so an
        unbounded dict is a slow leak. Keep the newest ``_BYPASS_KEEP`` and drop the oldest
        finished runs; a running task is never dropped.
        """
        if len(self._bypass) <= _BYPASS_KEEP:
            return
        for commit_id, run in list(self._bypass.items()):
            if len(self._bypass) <= _BYPASS_KEEP:
                break
            if run.task is None or run.task.done():
                del self._bypass[commit_id]

    async def _guarded_note(self, run: BypassCommit) -> None:
        """The note task's last resort — every escape from ``_run_bypass`` ends here.

        ``_run_bypass`` paves its own failures (model unavailable / unreadable source / empty
        reply), but a tail of it runs **outside** that paving: the usage log, the shape of the
        reply, and the note write itself. A death there used to vanish. The task is fire-and-
        forget, and the shutdown path only gathers tasks that are *still running* — so a task
        that had already died with an exception was never retrieved: one
        ``Task exception was never retrieved`` line at GC time, no commit id, not in the log.

        So the task carries its own catch. Nothing here changes the outcome — the note stays
        empty and the commit is still readable — it only makes the outcome visible and settles
        the run state instead of leaving it "running" forever.
        """
        try:
            await self._run_bypass(run)
        except asyncio.CancelledError:
            # 关停取消不算失败: 不写 error note, 不改状态 —— 直接穿透.
            raise
        except Exception:
            self._logger.exception("memento note task died: commit=%s", run.commit_id)
            run.state = BypassState.FAILED

    async def _run_bypass(self, run: BypassCommit) -> None:
        """跑一轮 note task 并写 note.

        成功 → 写 message. 内容失败 (空文本) → 写一条 terminal error note (``_fail``).
        模型不可用 (传输/API) → 在 ``note_retry_timeout`` 内退避重试; 到点仍失败就留空 +
        日志 —— named notice 是唯一外部记录. 源不可读 → ``_skip``.
        **取消不算失败** —— 关停时 CancelledError 直接穿透, 不写 error.
        """
        # follow=False: 这是一次性把手, 不开 `session/follow`. 这个 ref 常常就是 ego 自己的会话,
        # 而 ego 早已 follow 着它 —— 再开一条同 streamId 的流, 宿主判违规并关掉整条 mux (1008).
        session = self._connection.attach_session(run.ref.session_id, self._logger, follow=False)
        try:
            try:
                reply = await self._note_reply_with_retry(session, run)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _is_unreadable_source(exc):
                    await self._skip(run, str(exc))
                    return
                self._logger.warning(
                    "memento note: model unavailable for commit %s; note stays empty: %s",
                    run.commit_id, exc,
                )
                run.state = BypassState.FAILED
                return
        finally:
            with contextlib.suppress(Exception):
                await session.close()
        log_emanation_usage(
            self._logger, kind="note", subject=f"commit={run.commit_id}", usage=reply.usage,
        )
        message = reply.text.strip()
        if message == "":
            await self._fail(run, "run returned no text")
            return
        await (await self._branch()).anote(run.commit_id, message)
        run.state = BypassState.READY
        if self._on_note_ready is not None:
            self._on_note_ready(
                CommitNoteEvent(
                    commit_id=run.commit_id,
                    note=message,
                    branch=self.active_branch,
                )
            )

    async def _note_reply_with_retry(self, session, run: BypassCommit):
        """One note call, retried while the model is unavailable.

        Content failures (no text) are not retried here — they are the caller's ``_fail``.
        The retry window is bounded by ``note_retry_timeout``; backoff is exponential and
        capped at 60s. CancelledError always propagates.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._config.note_retry_timeout
        attempt = 0
        while True:
            try:
                return await self._note_call(session, run)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _is_unreadable_source(exc):
                    raise
                now = loop.time()
                if now >= deadline:
                    raise
                delay = min(
                    self._config.note_backoff_base * (2 ** attempt),
                    60.0,
                    deadline - now,
                )
                attempt += 1
                await asyncio.sleep(delay)

    async def _note_call(self, session, run: BypassCommit):
        anchor = DshSessionAnchor(
            session_id=run.ref.session_id, seq=run.ref.end_seq, turn=run.ref.end_turn,
        )
        # No `readonly`: the flag empties the tools menu, which starts a *new* prefix family and
        # costs the whole conversation cache (measured: 34,432 → 6,912 cacheReadTokens on the
        # same session) — and a model without its tool declarations emits tool-call syntax as
        # plain text. An off-record call cannot execute a tool anyway (the plugin's one-shot is
        # a bare llm.stream), so keeping the session's tools costs nothing and keeps the cache.
        text = await self._note_message(run.commit_id)
        return await session.chat_off_record(
            [[ContentBlock(type="text", text=text)]],
            anchor=anchor,
            llm={"reasoningEffort": _BYPASS_EFFORT},
            max_tokens=self._config.note_max_tokens,
        )

    async def _fail(self, run: BypassCommit, reason: str) -> None:
        """把一次内容失败写成终态: 落一条 error note (不是留空), 并记日志.

        error note 是终态 (memento 契约: never retried), 同时让读侧 ``CommitView.is_broken``
        成立, view 会把连续的 broken commit 折起来. 没有第二次补写机制 —— 写盘本身再失败就
        只能记日志了, 这已经是最后一道.
        """
        run.state = BypassState.FAILED
        try:
            await (await self._branch()).anote(run.commit_id, message="", error=reason)
        except Exception:
            self._logger.exception("memento bypass: cannot mark commit %s broken", run.commit_id)
        self._logger.warning("memento bypass failed, commit %s marked broken: %s", run.commit_id, reason)

    async def _skip(self, run: BypassCommit, reason: str) -> None:
        """源 session 读不出来 (格式代际不兼容) —— 不是旁路失败, 是版本漂移.

        两个方向都算: 源比 harness 新 (v4 vs v3), 或源比当前不变式旧 (0.1.5 的 ego session 在
        0.2.0 的 protected head 规则下不合法). 写一条空 note (无 error), 但**不标 broken**:
        坏的是"读不了", 不是"commit 内容坏了". 读侧不折它, 只当它没摘要 (``view.message``
        空), 真去 read 时抛 :class:`SourceUnreadableError`.
        """
        run.state = BypassState.FAILED
        try:
            await (await self._branch()).anote(run.commit_id, message="", error="")
        except Exception:
            self._logger.exception("memento bypass: cannot write skip note for commit %s", run.commit_id)
        self._logger.info("memento bypass skipped (source session unreadable under the current format): %s", reason)

    async def drain_bypass(self) -> None:
        """等所有在飞的旁路任务收尾 (观测/测试用)."""
        while pending := [r.task for r in self._bypass.values() if r.task is not None and not r.task.done()]:
            await asyncio.gather(*pending, return_exceptions=True)

    async def _note_message(self, commit_id: str) -> str:
        """Build the ``<emanation-reminder>`` container for one commit note task.

        The static rules live in the memento channel instruction (read from the active
        ``memento.note`` prompt); this message carries what only the request knows: that the
        reader is an emanation (the same mind, forked for one task), when it is being asked,
        which span to record, and that the reply *is* the note — nothing is executed, so a
        tool call would be an empty answer. The prose is one task sentence; the budget and
        the position ride as container attributes, and the format rules already ride in the
        prompt — repeating them here is how the container grows.
        """
        commit = await self._find_commit(commit_id)
        seq = commit.seq if commit is not None else 0
        branch = await self._branch()
        coord = f"{branch.index}-{seq}" if commit is not None else ""
        latest_coord, prior = await self._note_context(seq)
        if latest_coord is None:
            connection = "This is the first commit: it covers the whole conversation so far."
        else:
            connection = (
                f"This commit continues right after {latest_coord} — record only what happened since then."
            )
        prior_lines: list[str] = []
        if prior:
            prior_lines.append("The most recent commit before this one, for continuity:")
            for coord, message in prior:
                prior_lines.append(f"- {coord}: {message}")
        prior_block = "\n".join(prior_lines)
        return (
            f"<{NIRMANAKAYA_REMINDER} task=\"{DefaultPrompterKeys.MEMENTO_NOTE}\""
            f" budget=\"{self._config.note_body_tokens}\""
            f"{emanation_position(coord=coord)}>\n"
            f"<connection>{escape(connection)}</connection>\n"
            f"<prior>{escape(prior_block)}</prior>\n"
            f"You are a concurrent {NIRMANAKAYA} of yourself above: write the note for the commit\n"
            "that ends this span. Your final output is the note itself; do not call tools.\n"
            f"</{NIRMANAKAYA_REMINDER}>"
        )

    async def _note_context(self, target_seq: int) -> tuple[str | None, list[tuple[str, str]]]:
        """本 commit 的轨迹上下文: 前驱坐标 (None = 首条) + 最近 N 条已就绪 message (老→新).

        branch append-only → 前驱 (seq < target_seq) 永不变, 与旁路异步执行时机无关.
        坏 commit / 空 message 跳过 —— 不是真摘要, 不能当前文.
        """
        branch = await self._branch()
        prior_refs = [c for c in await branch.acommits() if c.seq < target_seq]
        latest = prior_refs[-1] if prior_refs else None
        latest_coord = f"{branch.index}-{latest.seq}" if latest is not None else None
        prior: list[tuple[str, str]] = []
        for commit in prior_refs[-_NOTE_PRIOR_COUNT:]:
            view = await branch.aget_commit(commit.seq)
            if view is not None and not view.is_broken and view.message.strip():
                prior.append((view.coord, view.message))
        return latest_coord, prior

    # ── read / chat (旁路原语的另两个调用方; 目标用坐标引用) ──────────

    async def read(self, coord: str, *, owner: str | None = None) -> str:
        """commit 区间 → 可读文本.

        取的是源 session 的**原始 log 区间**, 不是 surface 投影 —— transcript 要 ``tool/call``
        这类只在 log 里的记录. 源 session 可以是冷的 (上次运行留下的), plugin 侧冷读兜底.
        坏 commit 照读: 坏的是摘要, 原文还在.

        源存档读不出来 (格式代际不兼容) 时抛 :class:`SourceUnreadableError` —— 不回落成空串、
        不返回一段看起来像正文的东西: 读不到就报读不到.
        """
        view = await self._require_commit(coord, owner=owner)
        ref = self._ref_of_view(view)
        try:
            raw = await self._connection.call(_READ_ROUTE, {"ref": ref.model_dump(mode="json")})
        except Exception as exc:
            raise self._read_failure(view, ref, exc) from exc
        events = [event_from_dict(event) for event in (raw or {}).get("events", [])]
        text = render_transcript(events)
        # commit_view was a process-hook slot; gone with the mechanism. The raw span is the read.
        # ground = await self._commit_ground(view)
        # return f"{text}\n\n{ground}" if ground else text
        return text

    async def asupplement(self) -> list[Message]:
        """The raw last span the memento's last summarized commit cannot cover.

        The supplement is a message record, not a produced summary: when the tip commit's
        note has not landed yet, the epoch must still open immediately. The memento renders
        the trajectory (the tip included), and this method expands the source log's span
        ``(last summarized end_turn, tip end_turn]`` into a transcript so the model keeps the
        actual words. No LLM is involved — the source session is the only producer.

        Returns ``[]`` when the tip is already summarized, when no summarized commit exists,
        when the span crosses sessions, or when the source log cannot be read — an epoch
        without a supplement is the normal case, not an error.
        """
        branch = await self._branch()
        commits = await branch.acommits()
        if not commits:
            return []
        notes = await branch.anotes()
        tip = commits[-1]
        tip_ref = self._ref_of(tip)
        if tip_ref is None:
            return []
        summary = None
        for commit in commits:
            note = notes.get(commit.id)
            if note is not None and note.message:
                summary = commit
        if summary is None or summary.id == tip.id:
            return []
        summary_ref = self._ref_of(summary)
        if summary_ref is None or summary_ref.session_id != tip_ref.session_id:
            return []
        if summary_ref.end_turn >= tip_ref.end_turn:
            return []
        ref = DshSessionRef(
            session_id=tip_ref.session_id,
            start_turn=summary_ref.end_turn,
            end_turn=tip_ref.end_turn,
        )
        try:
            raw = await self._connection.call(_READ_ROUTE, {"ref": ref.model_dump(mode="json")})
        except Exception:
            self._logger.exception(
                "dolores supplement: cannot read %s..%s — the epoch opens without it",
                await self.coord(summary), await self.coord(tip),
            )
            return []
        events = [event_from_dict(event) for event in (raw or {}).get("events", [])]
        text = render_transcript(events)
        if not text.strip():
            return []
        return [
            Message.new(
                tag="transcript",
                attributes={"from": await self.coord(summary), "to": await self.coord(tip)},
            ).with_content(text)
        ]

    async def chat(self, coord: str, prompt: str, *, owner: str | None = None) -> str:
        """和某条 commit **所属的上下文**对话一轮 (chat off record).

        坏 commit 直接失败 —— 占位 message 不是真摘要, 拿它当上下文没有意义.
        处境说明与问题走共享的 ``EmanationTasks.chat``: ``<emanation-reminder>`` 容器,
        instruction 是 ``memento.chat`` asset, question 是动态输入; 容器属性 ``at`` 是
        被问的那一刻, ``coord`` 是被问的那一段 —— 分身的视界止于锚点, 不给它这两件,
        它的「现在」就停在最后一条它见过的帧上.
        """
        view = await self._require_commit(coord, owner=owner)
        if view.is_broken:
            raise BrokenCommitError(f"commit {view.coord} has no context to talk to; read it instead")
        ref = self._ref_of_view(view)
        anchor = DshSessionAnchor(session_id=ref.session_id, seq=ref.end_seq, turn=ref.end_turn)
        try:
            return await self._emanation().chat(
                prompt,
                anchor=anchor,
                task_key=DefaultPrompterKeys.MEMENTO_CHAT,
                position=emanation_position(coord=view.coord),
                seed=MEMENTO_CHAT_SEED,
                kind="chat",
                subject=f"commit {view.coord}",
                usage_subject=f"coord={view.coord}",
            )
        except EmanationChatError:
            raise
        except Exception as exc:
            raise self._read_failure(view, ref, exc) from exc

    def _emanation(self) -> EmanationTasks:
        """The shared caller — built once from this manager's deps when not injected."""
        if self._emanation_tasks is None:
            self._emanation_tasks = EmanationTasks(
                self._connection,
                prompts=self._prompt_manager,
                logger=self._logger,
            )
        return self._emanation_tasks

    def _read_failure(self, view: CommitView, ref: DshSessionRef, exc: Exception) -> Exception:
        """读源 session 失败 → 该抛什么.

        格式不兼容映射成 :class:`SourceUnreadableError` (说明"这里确实没了, 别再试"), 其它异常
        原样返回 (传输/服务端问题是真的可重试, 不该被伪装成终态).
        """
        if not _is_unreadable_source(exc):
            return exc
        return SourceUnreadableError(
            f"memento {view.coord}: the source session {ref.session_id} cannot be read by the "
            f"current dsh — the stored log does not satisfy the current format invariants, and "
            f"there is no compatible read path. The original transcript is unavailable; the "
            f"commit's note (if any) is still in view/history. dsh said: {_unreadable_reason(exc)}"
        )

    async def _require_commit(self, coord: str, *, owner: str | None = None) -> CommitView:
        view = await self.resolve(coord, owner=owner)
        if view is None:
            raise KeyError(f"commit {coord} not found")
        return view

    def _ref_of_view(self, view: CommitView) -> DshSessionRef:
        ref = self._ref_of(view.ref)
        if ref is None:
            raise RuntimeError(f"commit {view.coord} carries no session ref")
        return ref

    # ── notice 构造 (ego 排队列, 在 thinking-enter 注入) ──────────────

    def warn_notice(self, growth: int) -> Message:
        """K 阈值提醒 (每窗口一次): 催模型在话题边界主动 commit."""
        text = (
            f"About {growth} tokens of uncommitted conversation have accumulated. If you are at a "
            f"topic boundary, commit an anchor now."
        )
        return Message.new(tag="memento_notice", attributes={"kind": "warn"}).with_content(text)

    async def coord(self, commit: CommitRef) -> str:
        """commit → 模型侧的坐标 ``{branch_index}-{seq}`` (读面 / 回执 / 落锚命令共用一种写法)."""
        return f"{(await self._branch()).index}-{commit.seq}"

    async def committed_notice(self, commit: CommitRef) -> Message:
        """某 commit 已生成 — 带地址、时间与 op 的状态增量, 让这条 notice 能和命令对上号.

        地址是模型可观测的游标; turn 区间不可观测, 不透露. ``op`` 只在 note 首行确实是 op 线时
        出现 (与读侧同一条解析规则), 于是 ``replan`` 落地和普通锚点在 notice 上就可分辨.
        """
        coord = await self.coord(commit)
        attributes = {"kind": "committed", "at": coord}
        title = ""
        view = await (await self._branch()).aget_commit(commit.seq)
        if view is not None:
            parsed = view.message_view()
            if parsed.op:
                attributes["op"] = parsed.op
            title = parsed.content or parsed.headline
            attributes["time"] = view.created.astimezone().strftime("%H:%M")
        return Message.new(tag="memento_notice", attributes=attributes).with_content(
            title or "(no note)"
        )

    async def latest_ref(self) -> DshSessionRef | None:
        """branch tip 的 ref (= 下一个 commit 的区间下界); 无 commit 返回 None."""
        branch = await self._memento.aget_branch(self.active_branch)
        if branch is None:
            return None
        commits = await branch.acommits()
        return self._ref_of(commits[-1]) if commits else None

    # ── 阈值 (纯算法; 窗口状态由 ego 持) ─────────────────────────

    def window_size(self, usage: TokenUsage) -> int:
        """这次调用的窗口大小 (ego 记下它, 与 window_base 求增量)."""
        return _input_size(usage)

    def evaluate(self, growth: int, warned: bool) -> CommitDecision:
        """按增量 token 判定: FORCE (强制 commit) / WARN (提醒一次) / NONE."""
        if growth >= self._config.force_tokens:
            return CommitDecision.FORCE
        if growth >= self._config.warn_tokens and not warned:
            return CommitDecision.WARN
        return CommitDecision.NONE

    # ── 读侧投影 (branch / commit 都是纯读, 不触 dsh) ───────────────

    async def aview_message(
            self,
            name: str | None = None,
            *,
            n: int | None = None,
            until: str | None = None,
            owner: str | None = None,
    ) -> Message | None:
        """Render a branch view into the xml-like memory block — the only entry point.

        ``name`` defaults to the branch the ego lives on; naming another one reads that line.
        ``until`` is a coordinate: render the trajectory *before* that commit — the re-render
        after a compact takes this path, because the cut commit's raw tail stays in the surface
        and must not be summarised twice.

        Async by contract, not by accident: the branch's own field is rendered here, and a
        ground's exec pins are async. A sync twin would render a face production never emits
        (no ``<ground>``), so there is none.
        """
        memento = self._scoped(owner)
        branch = await memento.aget_branch(self._default_branch(owner, name))
        if branch is None:
            return None
        view = await branch.aview(
            n=n if n is not None else self._config.view_limit,
            until=await self._seq_before(branch, until, memento),
            titles=self._config.digest_titles,
        )
        return await self._render_view(view)

    async def _seq_before(self, branch: AioBranch, coord: str | None, memento: AioMemento | None = None) -> int | None:
        """坐标 → 该 branch 上的 seq; 渲染时用它做**排他**上界.

        坐标属于别的 branch 时返回 None (整条线渲染) —— 一条线的 snapshot 不该被另一条线的
        坐标悄悄截断; 传错坐标是调用方的问题, 这里只保证不会切出半个视图.
        """
        if not coord:
            return None
        view = await (memento or self._memento).aresolve_commit(coord)
        if view is None or view.branch_index != branch.index:
            return None
        return view.seq

    async def list_branches(self, *, owner: str | None = None) -> list[tuple[int, BranchRef]]:
        """Active branches with their branch-log ordinal — owner data only.

        A listing needs the branch's identity, not its trajectory: reading commits or notes
        here made every notice refresh O(owner). The ordinal comes from the roster position,
        so it survives archive and name reuse.
        """
        return await self._scoped(owner).alist_branch_entries()

    async def branch_index(self, name: str | None = None, *, owner: str | None = None) -> int | None:
        """The branch-log ordinal of a line — the first half of every coordinate on it.

        Kept separate from ``list_branches`` so a caller can check "does this coordinate
        belong to the line I am about to scroll" without holding the roster.
        """
        target = self._default_branch(owner, name)
        for index, ref in await self.list_branches(owner=owner):
            if ref.name == target:
                return index
        return None

    async def branch_stats(self, name: str | None = None) -> tuple[int, str]:
        """``(commits_total, latest_coord)`` for **the one branch the ego lives on**.

        This is the only listing path allowed to read a branch's trajectory: the notice has
        to say where the ego is, and that is one branch, not the owner. Every other branch
        stays owner-data only (``list_branches``).
        """
        branch = await self._memento.aget_branch(name or self.active_branch)
        if branch is None:
            return 0, ""
        commits = await branch.acommits()
        if not commits:
            return 0, ""
        return len(commits), f"{branch.index}-{commits[-1].seq}"

    # ── branch lifecycle (ego's line management) ─────────────────────

    async def fork_branch(self, name: str, description: str = "", coord: str = "") -> AioBranch:
        """Open a new line from the current one — at the tip, or from a past coordinate on it.

        Ground is not created here: memento announces ``created`` and the ego seeds it.
        """
        name = validate_branch_name(name, reserved={self.active_branch})
        branch = await self._branch()
        commit_id = ""
        if coord:
            view = await self.resolve(coord)
            if view is None:
                raise ValueError(f"coordinate '{coord}' does not resolve")
            if view.branch_index != branch.index:
                raise ValueError(
                    f"coordinate '{coord}' is on branch #{view.branch_index}; "
                    "a line can only be forked from the one you are living on"
                )
            commit_id = view.ref.id
        return await branch.afork(name, description, commit_id=commit_id)

    async def archive_branch(self, name: str) -> list[BranchAddr]:
        """Close a line and its descendants — not deletion: the trajectory stays by index.

        The line the ego lives on is its main line by config, so one guard covers both: closing
        it would leave every live session of this owner on a line whose name no longer resolves.
        memento cannot know this — it is the ego's convention.
        """
        if name == self.active_branch:
            raise ValueError(
                f"branch '{name}' is your main line, the one you are living on; "
                "it cannot be archived"
            )
        return await self._memento.async_archive_branch(name)

    async def branch_catalog(
            self,
            offset: int = 0,
            limit: int = 20,
            owner: str | None = None,
    ) -> tuple[int, list[tuple[int, BranchRef, bool]]]:
        """A page of every line the owner ever opened — archived included."""
        return await self._scoped(owner).alist_branch_catalog(offset=offset, limit=limit)

    async def list_commits(
            self,
            name: str | None = None,
            *,
            from_date: datetime | None = None,
            until_date: datetime | None = None,
            owner: str | None = None,
    ) -> list[CommitDigest]:
        """按时间区间列 commit (seq + title + body), 等价 ``git log --oneline``; 详情就在同一条里."""
        branch = await self._scoped(owner).aget_branch(self._default_branch(owner, name))
        if branch is None:
            return []
        digests: list[CommitDigest] = []
        for ref in await branch.aquery_commits(from_date=from_date, until_date=until_date):
            view = await branch.aget_commit(ref.seq)
            if view is None:
                continue
            digests.append(CommitDigest(
                coord=view.coord, seq=view.seq, title=view.title, body=view.body,
                created=view.created, broken=view.is_broken,
            ))
        return digests

    async def search(
            self,
            pattern: str,
            *,
            name: str | None = None,
            limit: int = 50,
            owner: str | None = None,
    ) -> list[CommitView]:
        """Regex over one line's notes (title + body), newest first; ``ValueError`` on a bad regex."""
        branch = await self._scoped(owner).aget_branch(self._default_branch(owner, name))
        if branch is None:
            return []
        return await branch.asearch(pattern, limit=limit)

    async def stage(
            self,
            title: str,
            path: str,
            *,
            to: str = "",
            mv: bool = True,
    ) -> StagedFile:
        """Hand one file to the line the ego lives on — the next commit absorbs it."""
        branch = await self._branch()
        return await branch.astage(title, path, to=to, mv=mv)

    async def resolve(self, coord: str, *, owner: str | None = None) -> CommitView | None:
        """坐标 (如 ``1-27``) → CommitView; 格式错 / 不存在返回 None. read / chat 的入口."""
        return await self._scoped(owner).aresolve_commit(coord)

    async def compact_cut_turn(self) -> int | None:
        """安全 compact 位点 (SCS): 倒数第二个 commit 的 end_turn, 即 tip commit 的 start_turn.

        tip commit ``n`` 的 ``start_turn`` = ``end_turn(n-1)`` (半开区间 (start, end]), 所以切到它
        意味着「压到 n-1、保留最新一个 commit 的 span 作原文 tail」——「不丢最近几轮」是结构保证,
        不靠算。返回 ``None`` 表示无可压 (没有 tip / tip 就是第一个 commit, 无 n-1)。
        """
        cut = await self.compact_cut()
        return None if cut is None else cut[0]

    async def compact_cut(self, *, keep_tail: bool = True) -> tuple[int, str] | None:
        """``(cut_turn, tip_coord)`` —— 压缩点, 外加"哪一条 commit 留在 surface 里".

        两者必须一起给: commit 的 turn 决定 surface 从哪儿切, 坐标决定 memory 重渲染到哪儿停。
        只给 turn 的话, 重渲染的人还得自己反查是哪一条 —— 而那正好是最容易错的地方。

        ``keep_tail=True`` 是阈值压缩: 切在 tip 的 ``start_turn``, 把最新一个 commit 的 span
        原样留作原文 tail。``keep_tail=False`` 是 replan: 切在 tip 的 ``end_turn``, 整段对话
        都不留 —— 重启后的上下文是说明、memento 与（tip note 未就绪时的）raw last span
        supplement, 所以 replan 的 note 必须是起点
        本身, 而不能是一份摘要。
        """
        ref = await self.latest_ref()
        if ref is None:
            return None
        commits = await (await self._branch()).acommits()
        if not commits:
            return None
        if keep_tail:
            if ref.start_turn <= 0:
                return None
            return ref.start_turn, await self.coord(commits[-1])
        if ref.end_turn <= 0:
            return None
        return ref.end_turn, await self.coord(commits[-1])

    # ── branch ground (ego's convention, not memento's) ─────────────

    def _on_branch_event(self, event: BranchEvent) -> None:
        if event.kind == "created":
            self._seed_branch_ground(event.branch)

    def _seed_branch_ground(self, address: BranchAddr) -> None:
        """Plant the seed into a new line — once, never over an existing file.

        Directories are created too: a pre-made mount is structure, and structure only helps
        if it is there before the model decides what to write into it.
        """
        seed = self._seed_ground
        if seed is None or not seed.is_dir():
            return
        target = self._memento.root / "branches" / address.branch_id
        try:
            for src in seed.rglob("*"):
                rel = src.relative_to(seed)
                dst = target / rel
                if src.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                    continue
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        except OSError:
            # A failed seed must not fail the branch: the render falls back to the seed text.
            self._logger.exception("failed to seed the ground of branch %s", address.branch_name)

    def _branch_grounds(self):
        if self._grounds is None:
            from ghoshell_moss.ground import DefaultGroundSet

            self._grounds = DefaultGroundSet(root=self._memento.root / "branches")
        return self._grounds

    def _seed_text(self) -> str:
        seed = self._seed_ground
        if seed is None:
            return ""
        path = seed / "GROUND.md"
        try:
            return path.read_text(encoding="utf-8").strip() if path.is_file() else ""
        except OSError:
            return ""

    async def _render_branch_ground(self, view: BranchView) -> Message:
        """The current line's own field, or the seed's text until it grows one.

        Not a ground walk: a position without GROUND.md renders the nearest law *without its
        body*, which is the opposite of what an absence has to say here. Existence is decided
        first; a missing file renders the seed itself, marked ``default``.

        When the file exists the renderer already returns a complete ``<ground>`` container.
        Wrapping it in another one put two heads and two paths around a single field, and the
        inner face's budget paid for both — the "same shape at every level" invariant means
        *one* container, so the rendered face is carried bare. The missing-file case is the one
        the ego builds itself: there the path is the hint to the file to create.
        """
        branch_dir = self._memento.root / "branches" / view.branch_id
        path = branch_dir / "GROUND.md"
        try:
            if path.is_file():
                # Positions are filesystem paths, not names under the root.
                face = await self._branch_grounds().render(branch_dir)
                return Message.new(tag="").with_content(face)
            attributes = {"path": str(path), "default": "true"}
            # A ghost home may override the default with its own seed; the built-in one means a
            # line always opens with something to read, even in a home nobody seeded.
            face = self._seed_text() or _DEFAULT_BRANCH_GROUND
            return Message.new(tag="ground", attributes=attributes).with_content(face)
        except Exception as exc:  # memory must survive a broken field
            self._logger.exception("branch ground render failed for #%s", view.index)
            attributes = {"path": str(path), "error": str(exc)[:200]}
            return Message.new(tag="ground", attributes=attributes)

    async def _fork_point_title(self, parent: BranchView, coord: str) -> str:
        """The parent's note title at the fork point — this line's origin, immutable history."""
        try:
            seq = int(coord.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            return ""
        branch = await self._memento.aget_branch_by_index(parent.index)
        if branch is None:
            return ""
        commit = await branch.aget_commit(seq)
        if commit is None:
            return ""
        return commit.title.strip()[:120]

    # ── 渲染 ─────────────────────────────────────────────────────

    async def _render_view(self, view: BranchView) -> Message:
        """Two densities, and the count says which window this is.

        ``latest`` is the detail window (the contract's ``n``); ``history`` is
        everything older and is *folded* — one entry naming the range and the few
        titles closest to the window, never one entry per commit. The fold is what
        the contract always claimed and the renderer never did: it concatenated
        the two lists and drew every commit in full, so a 292-commit branch put
        282 of them into memory while the budget only existed in a signature.

        The container nests the line's own field first: ``<memento><branch><ground/>…``.
        Async only because the ground is (exec pins); everything else here is a cached read.
        """
        container = Message.new(
            tag="memento",
            # 容器讲一次根; 里面所有 memento 路径都相对它 —— 不再让每一条锚点背绝对路径.
            attributes={"root": str(self._memento.root)},
        )
        branch = Message.new(
            tag="branch",
            attributes={
                "name": view.name,
                "index": str(view.index),
                "total": str(view.commits_total),
            },
        )
        children: list[Message] = [await self._render_branch_ground(view)]
        fork = await self._render_fork(view)
        if fork is not None:
            children.append(fork)
        if view.history is not None:
            children.append(self._render_digest(view))
        children.extend(self._render_days(view.latest))
        return container.with_messages(branch.with_messages(*children))

    async def _render_fork(self, view: BranchView) -> Message | None:
        """父线在哪儿 —— 一条指针, 不是父线的副本.

        ``at`` 在这套 prompt 里是时间词 (``<command at="D12 18:49:30+8">``); 分叉点是
        父线上的一个**位置**, 所以写 ``coord``. 父线的内容一条坐标就能取到, 不必搬过来.
        """
        parent = view.previous
        if parent is None:
            return None
        attributes = {
            "from": parent.name,
            "index": str(parent.index),
            "total": str(parent.commits_total),
        }
        if view.fork_coord:
            attributes["coord"] = view.fork_coord
            # The origin, in one line: what the parent was doing when this line split off.
            # Immutable history, so it never goes stale — unlike the parent's latest title.
            title = await self._fork_point_title(parent, view.fork_coord)
            if title:
                attributes["title"] = title
        if (self._memento.root / "branches" / parent.branch_id / "GROUND.md").is_file():
            attributes["ground"] = "1"
        return Message.new(tag="fork", attributes=attributes)

    def _render_days(self, latest: list[CommitView]) -> list[Message]:
        """The detail window, grouped by the day each commit was written on.

        A day is the unit a reader actually folds by ("this is what that day was"), and
        this branch runs 13–25 commits a day, so the date is paid once instead of once
        per line. Commits are chronological inside a branch, so a consecutive group-by
        is enough: if the clock ever went backwards, a second ``<day>`` appears rather
        than a lie.
        """
        days: list[Message] = []
        for day, group in itertools.groupby(latest, key=lambda cv: _local(cv.created).date()):
            entries = list(group)
            days.append(
                Message.new(tag="day",
                            attributes={"date": f"{day.isoformat()}{stamp_zone(_local(entries[0].created))}"})
                .with_messages(*(self._render_commit(cv) for cv in entries))
            )
        return days

    def _render_digest(self, view: BranchView) -> Message:
        """The folded past: how much, which slice, and the titles nearest the light.

        ``digest_titles`` is the whole budget of the far side, and the view carries exactly
        those titles — rendering never walks the folded range. Anything older than the window
        is reachable by coordinate (``read`` / ``history``).
        """
        history = view.history
        assert history is not None  # the caller guards
        body = "\n".join(
            f"· {cv.coord}  {escape(cv.title)}"
            for cv in history.titles
        )
        return Message.new(
            tag="earlier",
            attributes={
                # count 是**原始 commit 数**（未折叠 broken 前）: 它和 first/last 的坐标区间、
                # total 同一套语义; errors 说明为什么标题行可能比 count 少.
                "count": str(history.total),
                "errors": str(history.errors),
                "first": history.first,
                "last": history.last,
                "titles": str(len(history.titles)),
                # 折叠段原先完全没有时间 —— "这段记忆有多老"无处可查.
                "since": stamp_day(history.since) if history.since is not None else "",
                "until": stamp_day(history.until) if history.until is not None else "",
            },
        ).with_content(body)

    def _render_commit(self, cv: CommitView) -> Message:
        attributes = {"seq": cv.coord, "at": stamp_clock(cv.created)}
        if cv.is_broken:
            attributes["error"] = "1"
        if cv.memento is not None:
            # 存在 = 这个文件在. 给出它在容器根下的相对路径, 模型直接去看, 不用再问一次.
            attributes["memento"] = str(cv.memento_file(self._memento.root).relative_to(self._memento.root))
        container = Message.new(tag="commit", attributes=attributes)
        relations = self._render_relations(cv)
        if relations:
            container.with_messages(*relations)
            container.with_content("\n")
        return container.with_content(escape(cv.message))

    def _render_relations(self, cv: CommitView) -> list[Message]:
        """汇入与分出 —— 跨线的写只有这一种形态, 所以它必须在轨迹上看得见.

        只带 title (契约里唯一被复制的内容) 与坐标; 正文留在源线, ``read`` 去取.
        放在 note 正文之前: 它们是"写这个锚点时手上已经有的东西", 不是脚注.
        """
        out: list[Message] = []
        for incoming in cv.confluences:
            attributes = {
                "branch": incoming.branch.branch_name,
                "index": str(incoming.branch.branch_index),
            }
            if incoming.coord:
                attributes["coord"] = incoming.coord
            out.append(Message.new(tag="from", attributes=attributes).with_content(escape(incoming.title)))
        for child in cv.children:
            out.append(Message.new(tag="to", attributes={
                "branch": child.branch.branch_name,
                "index": str(child.branch.branch_index),
                "at": stamp(child.created),
            }))
        return out

    # ── 内部读取 ─────────────────────────────────────────────────

    async def _branch(self, name: str | None = None) -> AioBranch:
        """Resolve a line (default: the one the ego lives on) and lease it when it is ours.

        ``name`` exists for the one transition that must write on a line it has not moved to
        yet: a checkout records both halves before the identity follows.
        """
        target = name or self.active_branch
        if name is None or name == self.active_branch:
            # Hold the current line: an owner's branch instances are weak, so this is the lease
            # that keeps this branch's read caches warm between calls.
            if self._current_branch is not None:
                return self._current_branch
            branch = await self._memento.aget_branch(target)
            if branch is None:
                raise RuntimeError(f"memento branch '{target}' not found")
            self._current_branch = branch
            return branch
        branch = await self._memento.aget_branch(target)
        if branch is None:
            raise RuntimeError(f"memento branch '{target}' not found")
        return branch

    def _ref_of(self, commit: CommitRef) -> DshSessionRef | None:
        raw = commit.metadata.get(_REF_KEY)
        return DshSessionRef(**raw) if raw else None

    async def _find_commit(self, commit_id: str) -> CommitRef | None:
        branch = await self._branch()
        commits = await branch.acommits()
        for commit in commits:
            if commit.id == commit_id:
                return commit
        return None

    async def _note_of(self, commit_id: str) -> Note | None:
        """这条 commit 有没有 note (谁写的都算) —— 旁路排不排的唯一判据."""
        branch = await self._memento.aget_branch(self.active_branch)
        if branch is None:
            return None
        return (await branch.anotes()).get(commit_id)
