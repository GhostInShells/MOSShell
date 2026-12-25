"""DoloresEgo — the ego / continuity layer: thinking transaction + external-activity self-wake.

The Python half of the ego surface, paired with the dsh-side plugin (which owns the kernel:
ego/create, thinking enter/exit, tool-result, perStep lock). This module owns the ego session
state, moment→wire serialization, and the self-wake watcher.

Two lifecycle lines:

- long-lived (ghost lifetime): a background watcher on turn/start + user/message emits self-wake
  signals; suppressed while a thinking transaction is running.
- short-lived (per thinking): run_thinking() returns a DoloresRun — an async-with transaction
  boundary plus an event stream; its lifecycle (enter/exit/observe/perStep) lives there.

Moment serialization fills four enter-injected slots, assembled Python-side (the plugin is a dumb
transport that only receives content blocks):

- context (echoes/dynamic/executing) → <moment>, injected as background;
- inputs (default-slot deliveries + optional <hint>) → <inputs>, steered to drive a turn;
- percepts (role-classified deliveries, one inner tag per role) → <percepts>, its own message;
- epoch (on epoch change) → <session-position> + <memory> + <cognition_epoch> (memento + supplement + baseline), injected as background.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import html
import logging
import re
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Iterable

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core.blueprint.ghost_events import GhostContext
from ghoshell_moss.core.blueprint.moment import Moment
from ghoshell_moss.core.blueprint.mindflow import Signal, Thinking
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    AssistantMessageEvent,
    DshLauncher,
    DshLauncherConfig,
    DshSession,
    RequestHeader,
    SessionEvent,
    SessionSummary,
    StepEnd,
    TurnEnd,
    TurnStart,
    model_from_event,
)
from ghoshell_moss.message import Content, Message
from ghoshell_moss.memento.abcd import CommitMessage, CommitRef

from ._ego_memento import (
    CommitDecision,
    EgoMementoConfig,
    EgoMementoManager,
    validate_branch_name,
)
from ._prompts import dolores_model_notice
from ._quick_replies import QuickReply, QuickReplies
from .constants import ALIVE_EGO_SESSION_SYMBOL, ARCHIVED_EGO_SESSION_SYMBOL
from .context import DoloresContext
from .position import SessionPosition
from .mindset.ego_lifecycle import StepEndEvent, ThinkingExitEvent, ThinkingStartEvent
from .mindset.ego_lifecycle_bus import EgoLifecycleBus
from .nucleus import new_dolores_ego_signal

if TYPE_CHECKING:
    from ._run import DoloresRun
    from ghoshell_moss.core.blueprint.shell_trajectory import MShellContextFacade

__all__ = [
    "DoloresConfig", "DoloresEgo", "DoloresEgoConfig", "DoloresContext",
    "EgoState", "CompactOutcome", "MindflowLogConfig",
]

# Route constants — cross-language contract with the dsh plugin.
_DOLORES_EGO_CREATE = "/moss-api/ghost/dolores/ego/create"


def _fmt_token_count(n: int) -> str:
    """365000 -> '365k', 2100 -> '2.1k', 500 -> '500' (display only)."""
    if n >= 1000:
        k = n / 1000.0
        return f"{k:.0f}k" if k >= 10 else f"{k:.1f}k"
    return str(n)
_DOLORES_THINKING_ENTER = "/moss-api/ghost/dolores/thinking/enter"
_DOLORES_THINKING_EXIT = "/moss-api/ghost/dolores/thinking/exit"
_DOLORES_TOOL_RESULT = "/moss-api/ghost/dolores/tool-result"
_DOLORES_MOMENT_PUSH = "/moss-api/ghost/dolores/moment/push"
# settle 2a: 探针 —— 检查 dsh 侧是否还有未消费的 pending moment, 有则空 steer 开下一 turn.
_DOLORES_TURN_END_PROBE = "/moss-api/ghost/dolores/turn-end-probe"
# compact: 原地把 surface 前缀替换成一条说明, cut 到 cut_turn 边界; memory 与 epoch 在新帧一起交付.
_DOLORES_COMPACT = "/moss-api/ghost/dolores/compact"

# thinking/exit confirmation timeout (fail-safe): degrade instead of hanging the exit if the plugin stalls.
_EXIT_RPC_TIMEOUT = 5.0
# 优雅退出的 note body 上限 (字符). 它不是模型生成的 —— 长度由这里保证，不为了一个退出记录
# 再跑一次摘要.
_EXIT_NOTE_MAX_CHARS = 1200


class CheckoutRequest(BaseModel):
    """A validated line switch, waiting for the turn boundary."""

    model_config = ConfigDict(frozen=True)

    name: str
    title: str
    note: str = ""


class CheckoutRejected(RuntimeError):
    """A checkout that will not happen. Raised, never returned: a quiet refusal reads as success."""


class CheckoutOutcome(BaseModel):
    """What the turn/end half of a switch produced — the face to deliver, or why it stopped."""

    model_config = ConfigDict(frozen=True)

    surface: Message | None = None
    reason: str = ""


@dataclasses.dataclass(frozen=True)
class CompactOutcome:
    """What one compact produced — the next epoch's opening.

    ``memento`` is the ``<memento>`` rendered to the compact cut **before** the surface was
    replaced (a render failure aborts the compact; trading a live surface for a stale view is
    worse than not compacting). ``supplement`` is a raw message record, not a summary: the last
    session span whose commit note has not landed yet. Empty is the normal case.
    """

    memento: Message | None
    supplement: list[Message]


@dataclasses.dataclass(frozen=True)
class EpochOpening:
    """One epoch frame's three content groups — position, then memory, then the epoch container.

    They travel as separate user messages so the 1:1 ordering is visible to the model (and
    to the overflow-cache extractor), while sharing one ``epochIndex`` for dedup.
    """

    position: list[dict]
    memory: list[dict]
    epoch: list[dict]


async def run_checkout(
        manager: EgoMementoManager,
        request: CheckoutRequest,
        *,
        session_id: str,
        start_turn: int,
        end_turn: int,
        end_seq: int | None = None,
) -> CheckoutOutcome:
    """Everything a line switch must do *before* identity moves — a function of the manager alone.

    Order is the contract. The destination's face is rendered first (a line whose ground cannot
    render is not a line to move into), then its arrival anchor becomes durable, then the
    departure anchor lands: that last write is the point of no return, which is why the caller
    moves identity only after this returns a surface. Both anchors carry the *same* session ref —
    the span the ego is closing — so the next commit on the destination starts where this one
    ended, instead of claiming the turns spent on the line being left.
    """
    source = manager.active_branch
    if start_turn == end_turn:
        return CheckoutOutcome(reason="there was no completed turn to record")
    try:
        surface = await manager.aview_message(request.name)
    except Exception:  # noqa: BLE001 — a broken destination must not half-move the ego
        get_moss_logger().exception("checkout: cannot render `%s`", request.name)
        surface = None
    if surface is None:
        return CheckoutOutcome(reason="its memory surface could not be rendered")
    source_index = await manager.branch_index(source) or 0
    target_index = await manager.branch_index(request.name) or 0
    total, _ = await manager.branch_stats(source)
    depart_coord = f"{source_index}-{total + 1}"
    arrive = await manager.commit(
        session_id=session_id,
        start_turn=start_turn,
        end_turn=end_turn,
        end_seq=end_seq,
        branch=request.name,
        message=CommitMessage(
            op="arrive",
            target=f"#{source_index} {source} @{depart_coord}",
            content=request.title,
            body=request.note,
        ).to_str(),
    )
    if arrive is None:
        return CheckoutOutcome(reason="the arrival anchor was not written")
    surface = await manager.aview_message(request.name)  # the arrival is part of the face now
    depart = await manager.commit(
        session_id=session_id,
        start_turn=start_turn,
        end_turn=end_turn,
        end_seq=end_seq,
        branch=source,
        message=CommitMessage(
            op="depart",
            target=f"#{target_index} {request.name}",
            content=request.title,
            body=request.note,
        ).to_str(),
    )
    if depart is None:
        return CheckoutOutcome(reason="the departure anchor was not written")
    if await manager.coord(depart) != depart_coord:
        get_moss_logger().warning(
            "checkout: the arrival points at %s but the departure landed at %s",
            depart_coord, await manager.coord(depart),
        )
    return CheckoutOutcome(surface=surface)


def _assistant_text(message: Any) -> str:
    """One assistant message's text blocks, joined; empty for a tool-only or reasoning-only step."""
    return "".join(
        block.text or "" for block in message.content if block.type == "text"
    ).strip()


def _last_line(text: str, limit: int = 160) -> str:
    """The last non-empty line of one assistant text, capped for a one-line notice."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    line = lines[-1]
    if len(line) > limit:
        line = line[:limit].rstrip() + "…"
    return line


# The stamp the session-title template writes: `Ψ · 26-11-12 16:56:52`.
_SESSION_STAMP = re.compile(r"(\d{2}-\d{2}-\d{2} \d{2}:\d{2})")


def _closed_session_title(title: str, updated_at_ms: int) -> str:
    """Ω title for one closed ego session: start from the Ψ title, end from the last activity.

    A span inside one day keeps only the end clock (`16:27–16:56`); a span across days keeps both
    stamps, because the date is then part of what the title has to say.
    """
    end = datetime.fromtimestamp(updated_at_ms / 1000).strftime("%y-%m-%d %H:%M")
    match = _SESSION_STAMP.search(title)
    start = match.group(1) if match is not None else ""
    if start and start != end:
        same_day = start[:8] == end[:8]
        return f"{ARCHIVED_EGO_SESSION_SYMBOL} · {start}–{end[9:] if same_day else end}"
    return f"{ARCHIVED_EGO_SESSION_SYMBOL} · {end}"


class DoloresEgoConfig(BaseModel):
    """Ego session config, loaded from the ``ego:`` section of .dolores.yml.

    Field defaults are the fallback — a missing YAML key uses the default rather than a manual .get().
    """

    session_title: str = Field(
        default="Ψ · {timestamp}",
        description="session title template ({timestamp} placeholder), the human-readable session name.",
    )
    session_archive_rename_k: int = Field(
        default=10,
        description=(
            "how many of the most recent previous sessions get an Ω title before archiving; the "
            "rest are archived as-is. Renaming loads a cold session, so the budget is deliberate — "
            "the archive is the collection, the Ω title is a convenience for the freshest history."
        ),
    )
    permission: str = Field(
        default="workspace-write",
        description="sandbox mode: read-only | workspace-write | danger-full-access.",
    )


class MindflowLogConfig(BaseModel):
    """``.dolores.yml`` 的 ``mindflow_log:`` 段 — mindflow 的 signal / impulse 追加日志.

    默认关闭; 打开后每条 signal / impulse 写进 ``<workspace>/runtime/logs/<ghost_name>/``
    下按天分文件的 jsonl (子线程写盘, 队列有界).
    """

    enabled: bool = Field(
        default=False,
        description="record every mindflow signal and impulse as dated jsonl files; off by default.",
    )
    retention_days: int = Field(
        default=5,
        description="how many days of jsonl files stay; older files are pruned once at start.",
    )
    max_queue: int = Field(
        default=4096,
        description="bounded queue between callers and the writer thread; overflow is dropped and counted.",
    )


class DoloresConfig(BaseModel):
    """Top-level .dolores.yml config. Field defaults are the fallback."""

    model_config = ConfigDict(extra="ignore")

    version: str = Field(
        default="",
        description="stub-sync version marker (matches DoloresMeta.VERSION).",
    )
    dirs: list[str] = Field(
        default_factory=list,
        description="subdirectories to materialize in ghost home.",
    )
    dsh: DshLauncherConfig = Field(
        default_factory=DshLauncherConfig,
        description="dsh launcher config (profile/port/...).",
    )
    ego: DoloresEgoConfig = Field(
        default_factory=DoloresEgoConfig,
        description="ego session config.",
    )
    memento: EgoMementoConfig = Field(
        default_factory=EgoMementoConfig,
        description="memento 旁路服务配置 (branch / view 边界 / K·T 阈值).",
    )
    mindflow_log: MindflowLogConfig = Field(
        default_factory=MindflowLogConfig,
        description="mindflow signal / impulse jsonl log (optional, off by default).",
    )
    """The wire key is ``memento`` — it is what every ghost home's ``.dolores.yml`` already
    says, and the config is read-then-rewritten on a version bump. Renaming the field would
    silently drop the section (``extra="ignore"``) and take the ghost's thresholds with it."""


class EgoState:
    """Live ego state shared through IoC — the mutable counterpart of ``DoloresContext``.

    ``DoloresContext`` is captured once before the ego enters and never written again
    (its docstring promises no back-ref). This object is the opposite: the ego updates it
    at session creation and at every turn boundary, and whoever needs "where is the ego
    right now" reads it instead of reaching into the ego.

    It is also where the next live fact goes: a component that needs one adds a field here
    rather than growing another closure.

    - ``session_id``: the current ego session, None before ``create_session``.
    - ``turn``: the last completed turn of that session — the same value ``_commit``
      anchors on, so an anchor taken here and a commit cover the same position.
    - ``turn_in_flight``: the turn currently being written, set on ``turn/start`` and
      cleared on ``turn/end``. A writer inside a turn must use this, not ``turn`` —
      anchoring on ``turn`` while the turn is still open seals the previous one.
    - ``branch``: the ego's current memento line. A checkout moves it, so a reader asks
      here instead of remembering a name it saw once.
    - ``thinking``: whether a thinking transaction is running right now.
    - ``thinking_since``: when that transaction started (``time.monotonic``), None when idle.
    """

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.turn: int = 0
        self.turn_in_flight: int | None = None
        self.branch: str | None = None
        self.thinking: bool = False
        self.thinking_since: float | None = None


class DoloresEgo:
    """The ego / continuity layer. See the module docstring."""

    def __init__(
            self,
            *,
            launcher: "DshLauncher",
            ctx: DoloresContext,
            config: DoloresEgoConfig,
            facade: 'MShellContextFacade',
            memento_manager: EgoMementoManager,
            lifecycle: EgoLifecycleBus,
            state: EgoState,
            logger: logging.Logger | None = None,
            default_thinking_effort: str = "",
            quick_replies: Iterable[QuickReply] = (),
            ping_tasks: Any = None,
    ) -> None:
        """Construct before the ghost enters its lifecycle; side-effect free (no httpx / session / matrix.processes).

        All dependencies are typed objects the ghost builds and injects — the ego never reaches
        back into the ghost. The three topological interfaces (instruction / memories /
        refresh_memory) ride ``ctx`` as callables and are read at their boundaries.

        :param launcher: dsh reasoning-core launcher, used for ego create and thinking enter/exit RPCs.
        :param ctx: one-shot session context (home/name/instruction/memories/refresh_memory).
        :param config: ego session config.
        :param facade: shell context surface (refresh meta on interleaved_ctml).
        :param memento_manager: ghost-held memento service; anchors and compact go through it.
        :param lifecycle: the ego lifecycle bus.
        :param state: live ego state shared through IoC.
        :param logger: logger; None falls back to the MOSS logger.
        :param default_thinking_effort: boot-time thinking depth declaration (from startup doc). Empty =
            declare nothing — the depth stays whatever dsh/UI holds.
        :param quick_replies: preset quick replies (from startup doc) for moss_reply_first(quick=KEY).
        :param ping_tasks: optional ``EmanationTasks`` used for the idle warm ping (the runtime
            injects its shared instance; tests pass a fake or None).
        """
        self._launcher = launcher
        self._ping_tasks = ping_tasks
        self._ctx = ctx
        self._facade = facade
        self._config = config
        self._memento_manager = memento_manager
        self._lifecycle = lifecycle
        self._state = state
        self._session: "DshSession | None" = None
        self._ego_session_id: str | None = None
        # anti-bypass token: returned by ego/create, carried by thinking enter/exit, verified by the plugin to reject non-ego calls.
        self._thinking_token: str | None = None
        # thinking 配对序 (单调, 每 session): enter/exit 带同一个, 插件只关自己那一次的 gate.
        self._thinking_seq: int = 0
        self._exit_stack = contextlib.AsyncExitStack()
        # logger: prefer the injected one (MOSS runtime logger), else fall back.
        self._logger: logging.Logger = logger or get_moss_logger()
        # self-wake gate: whether a thinking transaction is running; the turn/start watcher reads this.
        self._thinking_event = asyncio.Event()
        # self-wake signal outlet — injected by host/mindflow after bus wiring; this side never touches the nucleus directly.
        self._signal_broadcast: "Callable[[Signal], None] | None" = None
        # epoch tracking: remembers the last **delivered** epoch id/index, compared on enter to decide
        # whether to carry an <cognition_epoch> container. Stamped only after the enter RPC succeeds.
        self._moment_epoch: str | None = None
        self._moment_epoch_index: int = -1
        # whether the current ego session has opened its cognition epoch; reset at session create.
        self._epoch_opened: bool = False
        # The ego's position in the ghost's topology — the structured reading carried as the
        # first block of every epoch opening frame (ahead of memory and the epoch container).
        self._position = SessionPosition(address="ego", cwd=str(ctx.project_home))
        # 待采用的思考档声明: startup 的 boot 声明 (或 moss_reasoning 的现场声明) 放这里,
        # 由下一个**真正带上它**的思考帧下发, 采用即置回 None —— 没被采用的声明不会凭空蒸发.
        # 声明只被消费一次, 但档位本身不会一轮即丢: plugin 把它写进 request/header 的持久配置,
        # 后续帧仍从那里读到, 直到 ghost 或界面再改一次.
        self.default_thinking_effort: str | None = default_thinking_effort or None
        # 快捷回复: 预设 (startup) 表 + wait_next 留下的单个 prepared 槽; ghost notice 展示.
        self.quick_replies = QuickReplies(quick_replies)
        # wait_next 的 expectation: 下一条 moment 帧里的一次性 <expect> 便条, 送达即清.
        self._wait_expect: str = ""
        # 待采用的模型声明 (provider, model): 与档位走同一条路 —— 声明一次, 由下一个**真正带上它**
        # 的思考帧下发, 采用即置回 None. None = 不表态, 模型保持 dsh 侧现状.
        self.default_model: tuple[str, str] | None = None
        # 预期模型身份 (provider, model, reasoning_effort) — request/header 观测值与之不符时排一条
        # notice. None = 尚未观测过 (首次观测也算变化: 开局就得知道自己在哪一档).
        self._model_identity: tuple[str, str, str] | None = None
        # commit 运行时状态 (ego 持有; manager 不托管). 增长用**增量**记账: 首条 usage 只建立
        # 基线 (seed 不计入), 之后每步累加窗口增量; commit 后归零 —— 这就是"提交后预算重算".
        self._last_turn: int = 0
        # 最后一个已完成 turn 的 turn/end 事件 seq —— 让 commit 里的 DshSessionRef 带 end_seq,
        # 这样它折叠成点 anchor 无需靠 turn 猜 (见 mementos.anchor.CommitAnchor).
        self._last_turn_seq: int | None = None
        self._window_size: int = 0  # 最近一次调用的 prompt 大小 (绝对窗口; compact 读它)
        self._last_window: int | None = None  # 上一次观测到的窗口; None = 尚未观测 (seed 作基线)
        # 最近一次 assistant/message 的 usage (dsh 的 token 记账) —— 供 ghost/context 事件翻译成
        # MOSS 自己的 GhostContext (screen 只认 mosshell, 不认 dsh 的类型).
        self._last_usage: Any = None
        # 本 epoch (session 起点或上次 compact 之后) 的 prompt 账本: 每次 usage 累加未命中 input
        # 与命中 cache_read. cache hit 看这一段累计, 不看最近一次调用 —— 后者在开局几乎全是
        # 前缀命中, 会一上来就显示 100%.
        self._epoch_uncached: int = 0
        self._epoch_cache_read: int = 0
        # 本帧刚 compact 完 → 下一帧 logos 开头补一帧 GhostContext, 让屏上知道窗口已重置.
        self._compacted_context: GhostContext | None = None
        self._growth: int = 0  # 自上次 commit 以来的新增 token
        self._warned: bool = False
        # ghost named notice `memento`: 一行状态机 (warn / commit queued / committed);
        # None = 不出现. 落锚后保留到下一次状态变化 —— 它同时是"当前锚点坐标"的读面.
        self._memento_notice_line: str | None = None
        self._last_anchor_coord: str = ""
        # ghost named notice `context`: cadence 由 enter_thinking 重算 (基线 / soon / compacted),
        # 不随每次 usage 变动刷成热数据. `_last_compact_*` 供基线与 compacted 行引用.
        self._context_notice_line: str | None = None
        self._last_compact_coord: str = ""
        self._last_compact_kind: str = ""
        # 待落锚: commit 是请求, 不是写 —— 轮中登记, turn/end 才落地 (边界不切在脚下).
        self._pending_commit: bool = False
        self._pending_note: str = ""
        # 落锚后是否请求一次 replan 压缩 (整段不留 tail). 与 note 同一个边界, 只影响下一 run
        # 启动时的切点; 普通 commit 不会碰它.
        self._replan_pending: bool = False
        # 待执行的换线: 与 commit 同一个边界, 但只允许一次 —— 一轮里两个目标等于没有目标.
        self._pending_checkout: CheckoutRequest | None = None
        # 优雅退出用: 最近一条非空 assistant 文本 (运行时缓存; 退出时作 exit note 的 body;
        # 某一轮没有文本就保留上一轮的 —— 空文本不该把已有的答案抹掉).
        self._last_final_answer: str = ""
        # 本 turn 的最后一句话 (TurnStart 清零). 空 = 这一轮没有 assistant 文本,
        # 折叠 notice 就不带 last.
        self._turn_last_line: str = ""
        # fold 那一刻从 _turn_last_line 抄下来, 供下一 run 的 compact notice; 用完即清.
        self._fold_last_line: str = ""
        # 待执行的 compact (上一有效 run 决定, 下一 run 启动执行) — 只在 run 边界写入/清空.
        self._pending_compact: bool = False
        # 这次 compact 是否整段不留 tail (replan). 只在 compact 判定那一瞬间有效, 用完即清 ——
        # 否则一次 replan 会给后面的阈值压缩留下一个错误的切点.
        self._compact_no_tail: bool = False
        # 硬阈值触发: turn 中窗口撞到 compact_tokens → 当前 run 收线, 下一帧强制 compact (保留 tail).
        self._compact_hard: bool = False
        # idle warm ping: thinking 结束后静默计时器. 每次 thinking start 取消并清零计数.
        self._idle_ping_task: asyncio.Task[None] | None = None
        self._idle_pings: int = 0
        self._idle_replan_sent: bool = False
        # 进程级自省计数 (ghost:inspect): 本 session 落锚次数 / 压缩次数.
        self._session_commits: int = 0
        self._session_compactions: int = 0
        # stop_runtime 的 prepare 清理轮: 检查有 note → 推迟关机, 下一帧带清理提示自开一轮.
        self._stop_cleanup_notes: list[str] = []
        self._stop_cleanup_pending: bool = False
        self._stop_cleanup_active: bool = False
        # turn/end 钩子: 本轮的记账 (落锚 / 换线) 做完之后调用. runtime 用它消费
        # stop_runtime 的 flag —— 停机只在这一刻生效, 不在命令里掐电.
        self._turn_end_hook: Callable[[], None] | None = None
        # compact 已发往 plugin、epoch 尚未开启时的 outcome 暂存. 取消可能落在 RPC 中间:
        # 插件可能已经换了 surface, 而调用方还没拿到返回值 —— 由下一帧取走并补开 epoch.
        self._compact_outcome: CompactOutcome | None = None
        # 待注入的 notice (warn / committed); thinking-enter 时排空, 与 moment 同级注入.
        self._notices: list[Message] = []
        # 连续缺 usage 计数: 首帧 (warm-up) 的 usage 是收尾才补, live 流里常缺一条, 属预期瞬态;
        # 连续两条都缺才说明窗口增量真喂不进来. 出现 usage 即清零.
        self._usage_missing_count: int = 0
        self._self_wake_unwired_warned: bool = False
        # wait_next timeout timer — armed by moss_wait_next(timeout=...), one at a time, and
        # cancelled when a next moment arrives (new run / mid-run push) or the ego closes.
        self._wait_timeout_task: asyncio.Task[None] | None = None

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    # ── long-lived: lifecycle ────────────────────────────────────────

    async def __aenter__(self) -> Self:
        """Enter the ghost lifecycle and create the ego session."""
        await self._exit_stack.__aenter__()
        try:
            await self.create_session()
        except BaseException as error:
            # A partially entered ego must not leak its session/exit stack.
            await self._exit_stack.__aexit__(type(error), error, error.__traceback__)
            raise
        return self

    async def close_previous_sessions(self) -> None:
        """Close the ego sessions this boot replaces — one live Ψ, everything else archived.

        Every boot starts a new ego session, so any Ψ/Ω-titled session still in the active set is
        history. The K most recently used get a human-readable ``Ω · start–end`` title before
        being archived (renaming loads the session, hence the bound); the rest are archived as-is
        — the archive is the collection, the title is a convenience for the freshest history.

        The invariant is "exactly one live Ψ". Best-effort by design: a slow or unavailable dsh
        must never keep the ego from booting.
        """
        try:
            sessions = await self._launcher.list_sessions()
            archived = await self._launcher.archived_session_ids()
        except Exception:
            self._logger.warning("cannot read the session roster before boot", exc_info=True)
            return
        project = str(self._ctx.project_home)
        pending: list[tuple[SessionSummary, str]] = []
        for summary in sessions:
            if summary.sessionId in archived or summary.sessionId == self._ego_session_id:
                continue
            if summary.cwd != project:
                continue
            title = ""
            if summary.projections is not None:
                raw = summary.projections.values.get("title")
                if isinstance(raw, str):
                    title = raw
            if not title.startswith((ALIVE_EGO_SESSION_SYMBOL, ARCHIVED_EGO_SESSION_SYMBOL)):
                continue
            pending.append((summary, title))
        pending.sort(key=lambda item: item[0].updatedAt, reverse=True)
        for index, (summary, title) in enumerate(pending):
            # Rename and archive fail independently: a v3 session cannot be renamed (the title
            # service loads it) but must still be archived — otherwise it holds a seat forever.
            if index < self._config.session_archive_rename_k:
                try:
                    await self._launcher.rename_session(
                        summary.sessionId, _closed_session_title(title, summary.updatedAt)
                    )
                except Exception:
                    self._logger.warning(
                        "cannot retitle previous session %s", summary.sessionId, exc_info=True
                    )
            try:
                await self._launcher.archive_session(summary.sessionId)
            except Exception:
                self._logger.warning(
                    "cannot archive previous session %s", summary.sessionId, exc_info=True
                )
        if pending:
            renamed = min(len(pending), self._config.session_archive_rename_k)
            self._logger.info(
                "closed %d previous ego session(s): %d retitled to Ω, %d archived as-is",
                len(pending), renamed, len(pending) - renamed,
            )

    async def create_session(self) -> str:
        """Create the ego session — instruction only; memory rides the first epoch frame.

        The session payload carries the ghost's live ``instruction()``. It carries **no memory
        seed**: ``<session-position>``, ``<memory>`` and ``<cognition_epoch>`` are delivered
        together on the first pre-step by the epoch slot, so there is exactly one delivery
        path and no boot-time duplicate. A re-entrant session reads the same two Ghost interfaces at creation and
        gets the current face rather than a copy captured when this object was built.

        Returns the ego session id.
        """
        # Close the sessions this boot replaces before opening the new one; the roster stays at
        # exactly one live Ψ even after a crash of the previous process.
        await self.close_previous_sessions()
        # A session is a fresh cognitive span: the first thinking opens epoch 1, and every
        # later compact opens the next one.
        self._epoch_opened = False
        self._moment_epoch = None
        self._moment_epoch_index = -1
        title = self._config.session_title.format(
            mode=self._ctx.mode,
            timestamp=datetime.now().strftime("%y-%m-%d %H:%M:%S"),
        )
        payload = {
            "project_home": str(self._ctx.project_home),
            "project_name": self._ctx.project_name,
            "title": title,
            "instruction": self._ctx.instruction(),
            "permission": self._config.permission,
            "ghost_home": str(self._ctx.ghost_home),
            "home_title": f"{self._ctx.name} @ home",
        }
        result = await self._launcher.call(_DOLORES_EGO_CREATE, payload)
        self._ego_session_id = result["sessionId"]
        self._state.session_id = self._ego_session_id
        # The position names the concrete dsh session once it exists; the first epoch opening
        # carries it. Before create_session the position has no session_id/title yet.
        self._position = SessionPosition(
            address="ego",
            session_id=self._ego_session_id,
            title=title,
            cwd=str(self._ctx.project_home),
        )
        self._thinking_token = result.get("thinkingToken")
        if self._thinking_token is None:
            # 每个 enter/exit 都带这个 token, 插件用它拒绝非 ego 调用. 拿不到它时这里一切正常,
            # 坏在下一步 —— 于是原因看不见, 只见症状. 现在就把它说出来.
            self._logger.warning(
                "ego/create returned no thinkingToken (session %s) — thinking enter/exit will "
                "carry no anti-bypass token and the plugin may reject them",
                self._ego_session_id,
            )
        if self._session is not None:
            # 重开前先关掉旧 facade: 一个 session 只允许一个 follow owner, 旧的不关就是一条活在
            # mux 上的 `session/follow` 流加一个永远不释放的 streamId. 它还留在 exit stack 里,
            # 但 close() 幂等, 退出时再来一次是空操作.
            with contextlib.suppress(Exception):
                await self._session.close()
            self._session = None
        self._session = self._launcher.attach_session(self._ego_session_id, self._logger)
        await self._exit_stack.enter_async_context(self._session)
        # long-lived: subscribe to turn/start + user/message for silent self-wake.
        # user/message covers direct UI input — it produces only user/message (not turn/start), so
        # self-wake is still needed to observe it.
        self._session.on_session_event("turn/start", self._on_session_activity)
        self._session.on_session_event("user/message", self._on_session_activity)
        # commit: 在 completed turn 边界推进 last_turn, 并按阈值决定是否强制提交锚点.
        self._session.on_session_event("turn/end", self._on_turn_end)
        # 窗口大小: assistant/message 带 usage, 记下最近一次调用的 prompt 大小 (_maybe_commit 求增量).
        self._session.on_session_event("assistant/message", self._on_assistant_message)
        # 模型身份: request/header 是变更时记录的下一次请求配置 (provider/model/reasoningEffort).
        self._session.on_session_event("request/header", self._on_request_header)
        # step 边界: step/end 是「本步工具结果已落日志、下一步未开始」的唯一时刻;
        # per-step 机制在这里签发/消费. 分发器串行 await handler, 所以 handler
        # 只允许 fire(内部起 task), 不允许 await 模型调用.
        self._session.on_session_event("step/end", self._on_step_end)
        return self._ego_session_id

    def current_session(self) -> DshSession | None:
        """The live ego session handle — None before create_session and after close.

        Public-internal: off-record paths anchor their calls on it. A checkout replaces
        the underlying session, so callers must ask every time instead of capturing the handle.
        """
        return self._session

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit: seal the last unanchored span (封尾), then close the ego session.

        正常退出必 commit; 异常退出不管 —— 异常态的 turn 区间不可信. 封尾的 note 是
        **系统记录**: title ``exit: graceful shutdown``, body = 运行时缓存的 last final
        answer。区间为空 (上一锚点就落在最后一个 turn) 时不落锚点 —— 不造空 commit。
        """
        self.cancel_wait_timeout()
        self._cancel_idle_ping()
        if exc_type is None:
            try:
                note = (
                    self._pending_note
                    if self._pending_commit and self._pending_note.strip()
                    else self._exit_note()
                )
                self._pending_commit = False
                self._pending_note = ""
                await self._commit(message=note)
            except Exception:
                self._logger.exception("ego exit commit failed — degraded")
        await self._exit_stack.__aexit__(exc_type, exc_val, exc_tb)

    @property
    def session(self) -> "DshSession":
        """The held dsh session facade — raises a clear error before startup."""
        if self._session is None:
            raise RuntimeError("ego session not started. Call __aenter__ first.")
        return self._session

    @property
    def model_route(self) -> "tuple[str, str] | None":
        """(provider, model) this session actually requested with — the last ``request/header``.

        Deliberately **not** ``session.model_selection()``: that reads the model *catalog
        default*, and the catalog default is not session state — ``session/selectModel``
        rewrites it globally in the background. Measured 2026-10-15: one ``selectModel`` on a
        throwaway session moved the default every session reads, while the live session's own
        projection stayed put. So the catalog default must never be used to fill in "the
        session's current model": it would silently rewrite a route the human changed in the UI.

        None = no request observed yet (a session that has never run).
        """
        if self._model_identity is None:
            return None
        return (self._model_identity[0], self._model_identity[1])

    @property
    def model_identity(self) -> "tuple[str, str, str] | None":
        """(provider, model, reasoning_effort) as last observed on ``request/header`` — the warm read.

        Same source as :attr:`model_route`, one field wider: the depth is part of the identity a
        ghost needs to know about itself (it decides how it talks, not only how long it thinks).
        None = no request observed yet, so the ghost has no route of its own to report.
        """
        return self._model_identity

    def declare_model(self, provider: str, model: str, effort: str = "") -> str:
        """Declare the model (and optionally the depth) for the next thinking frame.

        Records state and nothing else — the same shape as the ``moss_reasoning`` depth
        declaration, and for the same reason: the only writer into dsh is the plugin, once per
        frame at the turn boundary. A declaration is consumed by the next frame that carries it,
        so a ``'none'`` frame (background only) cannot silently eat it.

        :param provider: dsh provider id, e.g. ``deepseek-official``.
        :param model: dsh model id from the catalog, e.g. ``deepseek-flash``.
        :param effort: optional depth to travel with the switch (off/low/high/max). Empty = the
            new model's own default (or no effort when that model exposes none).
        :return: a short receipt naming what was declared.
        """
        provider = (provider or "").strip()
        model = (model or "").strip()
        if not provider or not model:
            raise ValueError("declare_model: provider and model are both required")
        self.default_model = (provider, model)
        effort = (effort or "").strip()
        # A model declaration owns the next frame's complete selection: an omitted effort
        # clears any pending depth rather than leaking it onto the new model.
        self.default_thinking_effort = effort or None
        previous = self._model_identity
        # Switching provider/model without naming an effort must not optimistically carry the
        # old model's effort onto the new one (Astra exposes no effort options at all). The
        # plugin lets the target model resolve its own default; request/header reconciles it.
        if previous is not None and (provider, model) != (previous[0], previous[1]):
            self._set_identity(provider, model, effort)
        else:
            self._declare_identity(provider, model, effort)
        return f"declared {provider}/{model}" + (f" @ {effort}" if effort else "")

    def declare_effort(self, effort: str) -> str:
        """Declare the thinking depth for the next frame — the ``moss_reasoning`` backend.

        The depth half of :meth:`declare_model`: the model stays put, only the depth moves. Like
        the model declaration it updates the identity immediately, so the warm notice shows the
        new depth right away and ``request/header`` confirms it a frame later.

        :param effort: depth to travel with (off/low/high/max).
        :return: a short receipt naming the declared depth.
        """
        effort = (effort or "").strip()
        self.default_thinking_effort = effort
        self._declare_identity("", "", effort)
        return f"declared depth {effort}"

    def _declare_identity(self, provider: str, model: str, effort: str) -> None:
        """Merge a declaration over the observed identity and apply it immediately.

        An empty component means "keep the current value" — ``declare_effort`` leaves provider
        and model untouched while ``declare_model`` replaces them. The merged identity is the
        optimistic value the notice shows; ``request/header`` later reconciles it.
        """
        current = self._model_identity or ("", "", "")
        self._set_identity(
            provider or current[0],
            model or current[1],
            effort or current[2],
        )

    def _set_identity(self, provider: str, model: str, effort: str) -> None:
        """Record the identity and queue a notice when it changed — declaration and observation alike.

        The single mutation point for ``_model_identity``: both the optimistic declaration and
        the ``request/header`` truth flow through here, so a change is announced exactly once
        whichever source moved it.
        """
        observed = (provider, model, effort)
        if observed == self._model_identity:
            return
        previous = self._model_identity
        self._model_identity = observed
        self._notices.append(Message.new(tag="model_notice").with_content(
            dolores_model_notice(
                provider=provider,
                model=model,
                effort=effort,
                previous_effort=None if previous is None else previous[2],
            )
        ))

    # ── short-lived: run_thinking (transaction) ──────────────────────

    def run_thinking(self, thinking: "Thinking") -> "DoloresRun":
        """Return the run object for a thinking transaction — consumed by ``async with``.

        The async-with boundary is the explicit lifecycle (see DoloresRun): enter binds listeners and
        starts the enter task; exit cancels, unbinds, re-sends exit, and aborts. The consumer pulls
        events and dispatches logos/turn/end; the articulator is managed by the caller.

        :param thinking: the mindflow Thinking — moment/effort/articulator/abort all come from it.
        """
        # A next moment arrived: the wait_next timeout is no longer needed.
        self.cancel_wait_timeout()
        from ._run import DoloresRun
        return DoloresRun(
            ego=self,
            thinking=thinking,
            thinking_event=self._thinking_event,
            facade=self._facade,
            # 逐层传下去的 logger: 这个 run 属于当前 node, 日志也该落在当前 node 的 logger 上.
            logger=self._logger,
        )

    # ── cognition epoch (the ego's own boundary) ─────────────────────

    async def prepare_cognition(self, thinking: "Thinking") -> None:
        """Open the cognition epoch this run will deliver — called by ``DoloresRun.__aenter__``.

        The compact decided by the previous valid run is executed first; its ``<memento>`` was
        rendered to the cut **before** the surface replace. A mid-flight cancellation leaves the
        outcome here, and the next frame completes the epoch opening with it.

        This is the ego's lifecycle, not the ghost's: the ghost only supplies the shared units
        (context, memento manager, facade). The run calls this before its first frame, so the
        epoch, the memory snapshot and the opening are strictly ordered.
        """
        await self.refresh_anchor_coord()
        outcome = self.take_compact_outcome()
        if outcome is None:
            outcome = await self.compact_if_pending()
        if outcome is None and self._epoch_opened:
            return
        # The shared <memory> face is a snapshot at the epoch boundary; refresh it before the
        # frame is built. A render failure leaves the previous snapshot in place.
        try:
            await self._ctx.refresh_memory()
        except Exception:
            self._logger.exception("cognition epoch: memory refresh failed — using the last snapshot")
        # The workspace's field is part of the opening, not a channel the model must remember
        # to ask for. It is rendered once per epoch and cached in the bucket, the same way the
        # memento is: a cold read at the boundary, never a per-turn render.
        workspace_ground: list[Message] = []
        try:
            from .emanation.ground import render_workspace_ground

            workspace_ground = await render_workspace_ground(
                self._ctx.project_home, self._ctx, logger=self._logger,
            )
        except Exception:
            self._logger.exception(
                "cognition epoch: workspace ground failed — opening without it",
            )
        if outcome is not None:
            self._compacted_context = self._compacted_context_event()
            self._open_cognition_epoch(
                thinking,
                memento=outcome.memento,
                supplement=outcome.supplement,
                workspace_ground=workspace_ground,
            )
            return
        try:
            memento = await self._memento_manager.aview_message()
        except Exception:
            self._logger.exception("cognition epoch: memento view failed — opening without it")
            memento = None
        self._open_cognition_epoch(
            thinking,
            memento=memento,
            supplement=[],
            workspace_ground=workspace_ground,
        )

    def _open_cognition_epoch(
            self,
            thinking: "Thinking",
            *,
            memento: Message | None,
            supplement: list[Message],
            workspace_ground: list[Message] | None = None,
    ) -> None:
        """Register the epoch's buckets and open it.

        Values are captured before ``new_epoch`` because provider funcs run inside it and
        swallow their exceptions — a closure reading mutable state would fail silently.
        """
        observer = thinking.observer
        observer.with_epoch_context("memento", lambda: [memento] if memento is not None else [])
        observer.with_epoch_context(
            "supplement",
            lambda: [Message.new(tag="supplement").with_messages(*supplement)] if supplement else [],
        )
        if workspace_ground is not None:
            # Capture the rendered list, never the mutable field: the bucket is one epoch's
            # face, and the next epoch renders its own. Registering even an empty face keeps a
            # later epoch from inheriting a stale one when the workspace's field disappears.
            face = list(workspace_ground)
            observer.with_epoch_context("workspace_ground", lambda: list(face))
        observer.new_epoch()
        self._epoch_opened = True

    # ── context assembly ─────────────────────────────────────────────

    def _epoch_memory(self) -> list[Message]:
        """The ``<memory>`` container read at epoch opening — through the ghost's interface.

        The closure is the same one a re-entrant session would get from ``Ghost.memories()``;
        the ego does not hold a private copy. Empty when the ghost has no memory organ.
        """
        return [msg for msg in self._ctx.memories() if not msg.is_empty()]

    # ── background watcher (long-lived) ──────────────────────────────

    @property
    def is_thinking(self) -> bool:
        """self-wake gate — whether a thinking transaction is running (the run sets/clears the event)."""
        return self._thinking_event.is_set()

    def bind_signal_broadcast(self, broadcast: "Callable[[Signal], None]") -> None:
        """Inject the self-wake signal outlet (host/mindflow bus broadcast).

        Self-wake signals are produced here but delivered to the mindflow bus (routed by signal name).
        This gives the host a seam — the ego never holds the nucleus instance directly.
        """
        self._signal_broadcast = broadcast

    def set_turn_end_hook(self, hook: Callable[[], None]) -> None:
        """Inject the turn-boundary hook — called after the turn's bookkeeping finishes.

        The runtime consumes ``stop_runtime``'s flag here: the anchor has landed, the
        checkout (if any) has run, and only then does the matrix start closing.
        """
        self._turn_end_hook = hook

    async def _on_session_activity(self, event: "SessionEvent") -> None:
        """External session activity callback (turn/start + user/message) — silent self-wake heartbeat.

        Gate: if a thinking transaction is running, this ghost is already driving, so don't wake.
        Otherwise external activity on the dsh side means the ghost should wake — emit a self-wake
        signal. Discardable: the nucleus builds a BACKGROUND impulse; if mindflow is busy the
        challenge fails and is dropped, so it only wakes when idle.

        The turn cursor is written before the gate: a writer inside a turn needs the live turn
        even while this ghost is the one driving, and the wake decision is unrelated to it.
        """
        if event is not None:
            turn_start = model_from_event(TurnStart, event)
            if turn_start is not None:
                self._state.turn_in_flight = turn_start.turn
                # 新的一轮开始: 上一轮的最后一句不再属于"这一轮".
                self._turn_last_line = ""
        if self.is_thinking:
            return
        self._emit_self_wake()

    def _emit_self_wake(self) -> None:
        """Emit a self-wake signal (silent when no broadcast is wired, for tests/pre-wiring).

        Unwired is legitimate before host/mindflow wiring — but if it is *still* unwired at runtime,
        self-wake is dead and nothing anywhere says so. One warning, once, on the first dropped wake.
        """
        self._emit_signal(new_dolores_ego_signal())

    def _emit_signal(self, signal: Signal) -> None:
        """Emit one self-wake-family signal; warn once when nothing is wired to receive it."""
        if self._signal_broadcast is not None:
            self._signal_broadcast(signal)
        elif not self._self_wake_unwired_warned:
            self._self_wake_unwired_warned = True
            self._logger.warning(
                "self-wake dropped: no signal broadcast is wired — the ghost will not wake on "
                "external session activity or wait_next timeout"
            )

    # ── wait_next timeout (one-shot timer → self-wake knock) ─────────

    def set_wait_expect(self, expect: str) -> None:
        """Record the next wait's expectation — one-shot, delivered as an <expect> notice on the next frame."""
        self._wait_expect = (expect or "").strip()

    def take_wait_expect(self) -> str:
        """Consume the pending expectation (empty after it rode one frame)."""
        expect, self._wait_expect = self._wait_expect, ""
        return expect

    def arm_wait_timeout(self, seconds: float) -> None:
        """Arm the wait_next timeout: after ``seconds`` with no next moment, knock the ego.

        Replaces any previous timer (a second wait_next re-arms). On expiry the knock is a
        ``dolores/ego`` self-wake signal carrying a hint so the woken moment knows why — a losable
        knock: lost while busy, attended it is upgraded to Priority.INFO (strength 100).
        """
        self.cancel_wait_timeout()
        task = asyncio.create_task(self._wait_timeout_then_knock(seconds))
        self._wait_timeout_task = task

        def _log_outcome(finished: asyncio.Task[None]) -> None:
            if finished is self._wait_timeout_task:
                self._wait_timeout_task = None
            if finished.cancelled():
                return
            error = finished.exception()
            if error is not None:
                self._logger.error("wait_next timeout task died: %r", error, exc_info=error)

        task.add_done_callback(_log_outcome)

    async def _wait_timeout_then_knock(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
        self._emit_signal(new_dolores_ego_signal(
            hint=f"moss_wait_next timeout: no next moment in {seconds:g}s",
            description="wait_next timeout",
        ))

    def cancel_wait_timeout(self) -> None:
        """Disarm the wait_next timeout timer — a next moment arrived, or the ego is closing."""
        task = self._wait_timeout_task
        self._wait_timeout_task = None
        if task is not None and not task.done():
            task.cancel()

    # ── commit (锚点; 慢的 message 生产归 manager 的 sidecar) ──────────

    # ── idle warm ping (prefix cache) ─────────────────────────────────

    def _cancel_idle_ping(self) -> None:
        task, self._idle_ping_task = self._idle_ping_task, None
        if task is not None and not task.done():
            task.cancel()

    def _arm_idle_ping(self) -> None:
        """Arm the idle timer after thinking ends; thinking start cancels it."""
        self._cancel_idle_ping()
        seconds = self._idle_ping_seconds()
        if seconds <= 0 or self._ego_session_id is None:
            return
        try:
            self._idle_ping_task = asyncio.create_task(self._idle_ping_loop(seconds))
        except RuntimeError:  # no running loop (sync test helpers / shutdown)
            self._idle_ping_task = None

    async def _idle_ping_loop(self, seconds: float) -> None:
        try:
            while True:
                await asyncio.sleep(seconds)
                if self._thinking_event.is_set():
                    return
                await self._warm_ping()
                self._idle_pings += 1
                self._maybe_signal_idle_replan()
        except asyncio.CancelledError:
            pass

    async def _warm_ping(self) -> None:
        """One minimal off-record ping — keeps the ego session's prefix cache warm."""
        tasks = self._ping_tasks
        if tasks is None or self._ego_session_id is None:
            return
        try:
            from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor

            anchor = DshSessionAnchor(
                session_id=self._ego_session_id,
                turn=self._last_turn or None,
                seq=self._last_turn_seq,
            )
            await tasks.ping(anchor)
        except Exception:  # noqa: BLE001 — a warm ping never breaks the ghost
            self._logger.info("ego idle warm ping failed", exc_info=True)

    def _maybe_signal_idle_replan(self) -> None:
        """Over soft limit after enough idle pings → notify self to replan and wait."""
        if self._idle_replan_sent or self._signal_broadcast is None:
            return
        limit = self._idle_replan_pings()
        if limit <= 0 or self._idle_pings < limit or not self._over_soft_limit():
            return
        self._idle_replan_sent = True
        soft = self._compact_warn_tokens()
        content = (
            f"Context is over the soft limit ({_fmt_token_count(self._window_size)} tokens, "
            f"soft {_fmt_token_count(soft)}) and {self._idle_pings} idle warm pings have passed. "
            f"This is a quiet moment: commit a replan anchor now (memento:commit(op=\"replan\")) "
            f"and then wait_next — folding while idle is cheaper than waking into a heavy, cold context."
        )
        from ghoshell_moss.signals import NotifySignalMeta

        signal = NotifySignalMeta().to_signal(
            Message.new(tag="ego_notice").with_content(content),
            description="[ego] idle over soft context limit — replan and wait",
        )
        try:
            self._signal_broadcast(signal)
        except Exception:  # noqa: BLE001
            self._idle_replan_sent = False
            self._logger.exception("idle replan signal broadcast failed")

    async def _on_assistant_message(self, event: SessionEvent) -> None:
        """assistant/message 回调 — 缓存最后一轮文本, 并用 usage 累加增量 token.

        窗口大小是**绝对** prompt 大小; 增长是相邻两次观测的增量累加, 首条只建立基线
        (seed 不算"未提交对话"). commit 后增量归零, 下一笔从零开始重新预算.
        """
        message = model_from_event(AssistantMessageEvent, event)
        if message is None:
            self._logger.warning("assistant/message did not parse — window size unchanged")
            return
        text = _assistant_text(message.message)
        if text:
            # 最近一条非空 assistant 文本; 退出时作 exit note 的 body. 中间步骤的文本会被
            # 后续步骤覆盖 —— 留下的是最后说的那句话; 空文本不覆盖 (别把答案抹成空).
            self._last_final_answer = text
            # 折叠 notice 只带这一轮的最后一句; 没有文本的轮次留空, 下一轮 TurnStart 清零.
            self._turn_last_line = _last_line(text)
        if message.usage is None:
            # 首帧 (warm-up) 的 usage 是收尾才补的, live 流里常缺一条, 属预期瞬态, 不当故障.
            # 连续两条都缺 usage 才说明窗口增量真的喂不进来 (K/T 阈值会静默失效), 此时才告警.
            self._usage_missing_count += 1
            if self._usage_missing_count == 2:
                self._logger.warning(
                    "assistant/message carried no usage twice in a row — the growth stays 0 "
                    "and the K/T commit thresholds can never fire; automatic anchoring is silently dead"
                )
            return
        self._last_usage = message.usage
        self._epoch_uncached += int(getattr(message.usage, "inputTokens", 0) or 0)
        self._epoch_cache_read += int(getattr(message.usage, "cacheReadTokens", 0) or 0)
        window = self._memento_manager.window_size(message.usage)
        self._window_size = window
        if self._last_window is None:
            # 首条 usage = seed 基线: 它包含 instruction + ground + memory, 不是"未提交对话".
            self._last_window = window
        else:
            # 增量只取正数: compact 会把窗口改小, 那不是"负增长", 是换了一面.
            self._growth += max(0, window - self._last_window)
            self._last_window = window
        self._usage_missing_count = 0
        # 硬阈值: turn 中撞到 compact_tokens → 让当前 run 在下一个安全边界收线, 下一帧强制
        # compact (保留 tail). 这是系统兜底, 没有命令面: 软阈值已经提醒过, 这里不再给选择.
        cfg = getattr(self._memento_manager, "config", None)
        hard = int(getattr(cfg, "compact_tokens", 0) or 0)
        if hard > 0 and window >= hard and not self._pending_compact:
            self._pending_compact = True
            self._compact_hard = True
            self._logger.warning(
                "context hit hard limit %s (window=%s) — cutting this turn after the current safe boundary",
                hard, window,
            )

    # ── ghost/context (window accounting → GhostContext) ─────────────

    def _compact_threshold(self) -> int:
        """ego 配置的有效窗口 (= compact_tokens; 百分比的分母, 不是模型的真实 window)."""
        cfg = getattr(self._memento_manager, "config", None)
        return int(getattr(cfg, "compact_tokens", 0) or 0)

    def _compact_warn_tokens(self) -> int:
        """软阈值 (绝对 token): 跨过时 `context` notice 提醒 replan; 0 = 不提示."""
        cfg = getattr(self._memento_manager, "config", None)
        try:
            return int(getattr(cfg, "compact_warn_tokens", 450_000) or 0)
        except (TypeError, ValueError):
            return 450_000

    def _idle_ping_seconds(self) -> float:
        cfg = getattr(self._memento_manager, "config", None)
        try:
            return float(getattr(cfg, "idle_ping_seconds", 270.0) or 0.0)
        except (TypeError, ValueError):
            return 270.0

    def _idle_replan_pings(self) -> int:
        cfg = getattr(self._memento_manager, "config", None)
        try:
            return int(getattr(cfg, "idle_replan_pings", 2) or 0)
        except (TypeError, ValueError):
            return 2

    def hard_abort_requested(self) -> bool:
        """Whether the current run must stop at the next safe boundary (hard window cap)."""
        return self._compact_hard

    def _over_soft_limit(self) -> bool:
        soft = self._compact_warn_tokens()
        return bool(soft > 0 and self._window_size >= soft)

    async def refresh_anchor_coord(self) -> None:
        """Read the last anchor coordinate from memento — not from git, and not only from
        commits made in this session.

        After a fold/restart this session has committed nothing yet, but the warn line
        ("since 1-1211") still has to name where the last anchor sits; the branch tip is
        that truth. A manager without branch_stats (tests) is simply not refreshed.
        """
        stats = getattr(self._memento_manager, "branch_stats", None)
        if not callable(stats):
            return
        try:
            _, coord = await stats()
        except Exception:  # noqa: BLE001 — an unreadable memento never breaks the frame
            return
        if coord:
            self._last_anchor_coord = coord

    def memento_notice(self) -> str | None:
        """ghost named notice `memento` — the anchor state machine's current line."""
        return self._memento_notice_line

    def context_notice(self) -> str | None:
        """ghost named notice `context` — the last line composed at the frame boundary."""
        return self._context_notice_line

    def request_stop_cleanup(self, notes: list[str]) -> None:
        """Hold the stop for one cleanup turn — the notes ride the next frame's notices."""
        self._stop_cleanup_notes = list(notes)
        self._stop_cleanup_pending = True

    def stop_cleanup_granted(self) -> bool:
        """Whether a stop_runtime call in this turn may close (cleanup already granted)."""
        return self._stop_cleanup_pending or self._stop_cleanup_active

    def stop_cleanup_wants_next_frame(self) -> bool:
        """Whether the deferred stop needs the next frame opened for its cleanup turn."""
        return self._stop_cleanup_pending

    def clear_stop_cleanup(self) -> None:
        self._stop_cleanup_notes = []
        self._stop_cleanup_pending = False
        self._stop_cleanup_active = False

    def _compose_context_notice(self) -> str | None:
        """Recompute the `context` notice line (called once per frame at thinking enter).

        Three cadences only: the baseline, the soon warning (used >= ratio*window or a
        pending compact), and the post-compact line. Everything else is hot data that
        would not change any decision and is left to the GhostContext event on the bus.
        """
        if self._compacted_context is not None:
            coord = self._last_compact_coord
            kind = self._last_compact_kind or "auto"
            if coord:
                return (
                    f"context: compacted at {coord} ({kind}) — earlier turns folded; "
                    f"reread the fold if you need details"
                )
            return "context: compacted — earlier turns folded; reread the fold if you need details"
        usage = self._last_usage
        if usage is None:
            return None
        window = self._compact_threshold()
        used = int(getattr(usage, "inputTokens", 0) or 0) + int(
            getattr(usage, "cacheReadTokens", 0) or 0
        )
        soft = self._compact_warn_tokens()
        soon = bool(
            (window > 0 and soft > 0 and used >= soft)
            or (window > 0 and soft <= 0 and used >= window)
            or self._pending_compact
        )
        if soon:
            if window > 0:
                pct = used / window * 100.0
                return (
                    f"context: {_fmt_token_count(used)} / {_fmt_token_count(window)} "
                    f"({pct:.0f}%) · compact soon — consider "
                    f"memento:commit(op=\"replan\") at a boundary"
                )
            return (
                "context: compact soon — consider memento:commit(op=\"replan\") "
                "at a boundary"
            )
        if window > 0:
            pct = used / window * 100.0
            line = (
                f"context: {_fmt_token_count(used)} / {_fmt_token_count(window)} ({pct:.0f}%)"
            )
        else:
            line = f"context: {_fmt_token_count(used)} tokens · compact disabled"
        if self._last_compact_coord:
            line += (
                f" · last compact at {self._last_compact_coord} "
                f"({self._last_compact_kind or 'auto'})"
            )
        return line

    def context_snapshot(self) -> GhostContext | None:
        """把最近一次 usage 翻译成 MOSS 的 GhostContext; 还没有 usage 时返回 None."""
        usage = self._last_usage
        if usage is None:
            return None
        compact_at = self._compact_threshold()
        window = compact_at
        cache_read = int(getattr(usage, "cacheReadTokens", 0) or 0)
        cache_write = int(getattr(usage, "cacheWriteTokens", 0) or 0)
        output = int(getattr(usage, "outputTokens", 0) or 0)
        used = int(getattr(usage, "inputTokens", 0) or 0) + cache_read
        percent = (used / window * 100.0) if window > 0 else 0.0
        soft = self._compact_warn_tokens()
        soon = bool(
            (window > 0 and soft > 0 and used >= soft)
            or (window > 0 and soft <= 0 and used >= window)
            or self._pending_compact
        )
        # "cache write" is a provider concept (Anthropic-style); DeepSeek reports write=None and
        # only cache-hit vs uncached — a raw read/write/output breakdown is noise on a tooltip.
        # One number people understand: hit rate. It is counted over this epoch (since the
        # session started or the last compact), not the last call, so a fresh start reads cold
        # instead of pinning 100% on its first nearly-all-cached request.
        epoch_total = self._epoch_uncached + self._epoch_cache_read
        if epoch_total > 0:
            cache_hit = round(self._epoch_cache_read / epoch_total * 100.0)
        else:
            cache_hit = round(cache_read / used * 100.0) if used > 0 else 0
        if window > 0:
            left = max(window - used, 0)
            tail = (
                f"over soft limit, {_fmt_token_count(left)} left to hard limit"
                if soon else
                f"compact at {_fmt_token_count(compact_at)}, {_fmt_token_count(left)} left"
            )
            content = (
                f"Context {percent:.0f}% ({_fmt_token_count(used)} / {_fmt_token_count(window)}) · "
                f"cache hit {cache_hit}% · {tail}"
            )
        else:
            content = (
                f"Context {_fmt_token_count(used)} tokens · compact disabled · "
                f"cache hit {cache_hit}%"
            )
        return GhostContext(
            content=content,
            window=window,
            used=used,
            percent=round(percent, 1),
            cache_read=cache_read,
            cache_write=cache_write,
            output=output,
            compact_at=compact_at,
            soon=soon,
        )

    def _compacted_context_event(self) -> GhostContext:
        compact_at = self._compact_threshold()
        return GhostContext(
            content=(
                f"Context compacted — window reset "
                f"({_fmt_token_count(compact_at)} threshold)"
            ),
            window=compact_at, used=0, percent=0.0,
            cache_read=0, cache_write=0, output=0,
            compact_at=compact_at, soon=False,
        )

    def take_compacted_context(self) -> GhostContext | None:
        """Take the post-compact context frame, if a compact just happened (else None)."""
        ctx, self._compacted_context = self._compacted_context, None
        return ctx

    async def _on_request_header(self, event: SessionEvent) -> None:
        """request/header 回调 — 感知模型身份与思考档, 变化时排一条 notice (下一帧 enter 带出).

        首次观测也发: 思考档决定交互礼仪 (off 直答 / max 憋到最后), 模型开局就得知道自己在哪一档,
        否则会按错误的档位选礼仪. 上下文压缩后模型自己声明过的 effort 也不复记忆, 这条 notice 补上.
        """
        header = model_from_event(RequestHeader, event)
        if header is None:
            return
        config = header.header.config
        self._set_identity(config.provider, config.model, config.reasoningEffort or "")

    async def _on_turn_end(self, event: SessionEvent) -> None:
        """turn/end 回调 — 推进 last_turn; 待落锚优先, 否则按阈值判定.

        commit 只在 turn/end 发生: 轮中登记的手动锚点、阈值强制锚点, 都在这里落地.
        """
        turn_end = model_from_event(TurnEnd, event)
        if turn_end is None:
            return
        try:
            previous_turn = self._last_turn
            self._last_turn = max(self._last_turn, turn_end.turn)
            seq = getattr(turn_end.meta, "seq", 0) or 0
            if seq and turn_end.turn >= previous_turn:
                self._last_turn_seq = seq
            self._state.turn = self._last_turn
            self._state.turn_in_flight = None
            if self._pending_checkout is not None:
                request, self._pending_checkout = self._pending_checkout, None
                await self._run_checkout(request)
                return
            if self._pending_commit:
                note = self._pending_note
                replan = self._replan_pending
                self._pending_commit = False
                self._pending_note = ""
                self._replan_pending = False
                await self._commit(message=note)
                if replan:
                    # 新 tip 落地之后切点才存在, 而 surface 只在 run 边界安全 —— 登记给下一 run.
                    self._pending_compact = True
                    self._compact_no_tail = True
                    # 这一轮的最后一句随 fold 一起交给下一帧的 notice; 空轮次就是空.
                    self._fold_last_line = self._turn_last_line
                return
            await self._maybe_commit()
        finally:
            # 记账做完之后才通知 turn 边界 (stop_runtime 的 flag 在这里生效).
            hook = self._turn_end_hook
            if hook is not None:
                try:
                    hook()
                except Exception:
                    self._logger.exception("turn/end hook failed")

    async def _on_step_end(self, event: SessionEvent) -> None:
        """step/end 回调 — 把边界交给 lifecycle bus, 自己不做任何等待.

        The dispatcher awaits this handler serially; the bus turns it into tasks. ``seq`` is the
        event's log position, which is what a per-step reader anchors on.
        """
        step_end = model_from_event(StepEnd, event)
        if step_end is None:
            return
        self._lifecycle.fire_step_end(StepEndEvent(
            # The id this session was created with: the same value a forked emanation wants,
            # and one that stays answerable before the live object is attached.
            session_id=self._ego_session_id or "",
            turn=step_end.turn,
            step=step_end.step,
            seq=event.meta.seq,
        ))

    async def _maybe_commit(self) -> None:
        """阈值判定: 到 T 强制 commit (封一段), 到 K 提醒一次 (ghost named notice `memento`)."""
        manager = self._memento_manager
        await self.refresh_anchor_coord()
        decision = manager.evaluate(self._growth, self._warned)
        if decision is CommitDecision.FORCE:
            # 非模型直接命令的提交: 阈值强制. 状态先记为 queued, 落锚后变 committed.
            self._memento_notice_line = (
                f"commit queued (threshold, turn {self._last_turn})"
            )
            await self._commit()
        elif decision is CommitDecision.WARN:
            self._warned = True
            now = datetime.now().strftime("%H:%M")
            since = f" since {self._last_anchor_coord}" if self._last_anchor_coord else ""
            self._memento_notice_line = (
                f"warn: {_fmt_token_count(self._growth)} tokens uncommitted{since} "
                f"(turn {self._last_turn}, {now}) — commit at a natural boundary"
            )

    async def _commit(self, message: str = "") -> CommitRef | None:
        """落一个锚点并排旁路 note: 区间 = (上个 commit 的 end_turn, 最后一个已完成 turn]. 无 memento 时 no-op.

        ``message`` 非空 = 这条记忆已有作者 (手动 note / exit 记录), 旁路会让开; 留空 =
        摘要归 sidecar. 提交后增量归零, notice 排队列. 区间为空 (没有新追认的 turn, 如封尾
        时上一锚点就落在同一个 turn) → 不落锚点, 返回 None.
        """
        manager = self._memento_manager
        if self._ego_session_id is None:
            self._logger.warning("commit requested before the ego session exists — nothing anchored")
            return None
        anchor = await manager.commit(
            session_id=self._ego_session_id,
            start_turn=await self._session_start_turn(),
            end_turn=self._last_turn,
            end_seq=self._last_turn_seq,
            message=message,
        )
        if anchor is None:
            self._logger.info(
                "empty commit span (start=%s end=%s) — no anchor written",
                await self._session_start_turn(), self._last_turn,
            )
            return None
        self._growth = 0
        self._warned = False
        self._session_commits += 1
        try:
            coord = await manager.coord(anchor)
        except Exception:  # noqa: BLE001 — a manager without coord still anchors
            coord = ""
        if coord:
            self._last_anchor_coord = coord
        now = datetime.now().strftime("%H:%M")
        self._memento_notice_line = (
            f"committed at {coord} (turn {self._last_turn}, {now})"
            if coord else
            f"committed (turn {self._last_turn}, {now})"
        )
        await manager.schedule_note(anchor.id)  # 慢腿: 空 note 归旁路 sidecar (已有 note 时它自己会让开)
        return anchor

    async def _run_checkout(self, request: CheckoutRequest) -> None:
        """Run one queued switch at turn/end — identity moves only if the whole record landed."""
        manager = self._memento_manager
        if self._ego_session_id is None:
            self._logger.warning("checkout requested with no ego session — staying on the current line")
            return
        outcome = await run_checkout(
            manager,
            request,
            session_id=self._ego_session_id,
            start_turn=await self._session_start_turn(),
            end_turn=self._last_turn,
            end_seq=self._last_turn_seq,
        )
        if outcome.surface is None:
            self._logger.warning(
                "checkout to `%s` did not happen: %s", request.name, outcome.reason
            )
            self._notices.append(
                Message.new(tag="memento_notice", attributes={"kind": "checkout", "status": "aborted"})
                .with_content(f"checkout to `{request.name}` did not happen: {outcome.reason}")
            )
            return
        manager.switch_branch(request.name)
        self._state.branch = manager.active_branch
        self._emit_line_switch(outcome.surface, request)

    def _emit_line_switch(self, surface: Message, request: CheckoutRequest) -> None:
        """Deliver the new line's face as the next turn's input — a body-carrying ego delivery."""
        signal = new_dolores_ego_signal(
            surface,
            description=f"checked out to `{request.name}`",
            role="mind",
        )
        if self._signal_broadcast is None:
            self._logger.warning(
                "checkout happened but no signal broadcast is wired — the new face will not arrive"
            )
            return
        self._signal_broadcast(signal)

    def _exit_note(self) -> str:
        """The graceful-exit record: a system note, not a sidecar summary.

        Title is the op line ``exit: graceful shutdown``; the body is the cached last final
        answer, truncated so the note stays bounded without another model call.
        """
        body = self._last_final_answer.strip()
        if len(body) > _EXIT_NOTE_MAX_CHARS:
            body = body[:_EXIT_NOTE_MAX_CHARS].rstrip() + "…"
        return CommitMessage(op="exit", content="graceful shutdown", body=body).to_str()

    async def commit_anchor(self, note: str = "", *, replan: bool = False) -> str:
        """Queue an anchor for the end of this turn (memento channel 的写面后端).

        commit 是请求, 不是一次写: 区间 = (上个锚点, 最后一个已完成 turn], 而脚下这一轮
        还没完成 —— 现在落锚只会封到上一轮. 所以先登记, 等 turn/end 再落地; 手动 commit
        和阈值 commit 因此走同一个边界.

        ``replan=True`` 在落锚之后再登记一次"整段不留 tail"的压缩: anchor 落地时它才拿到
        自己的 ``end_turn``, 下一 run 启动时按它切 —— 重启后的上下文是这条 note 的 memento
        与（必要时）raw last span 的 supplement.

        The note is stripped here, at the one intake the CTML path has: a note handed over
        from a tag body usually starts with the body's newline, and the stored message is
        what the digest later reads its title from.
        """
        note = note.strip()
        if self._ego_session_id is None:
            return "[memento] the ego session is not started — nothing can be anchored"
        self._replan_pending = self._replan_pending or replan
        if self._pending_commit:
            self._pending_note = note
            return "[memento] note updated — the commit still takes effect at the end of this turn."
        self._pending_commit = True
        self._pending_note = note
        return "[memento] commit queued — it takes effect at the end of this turn."

    # ── checkout (换线; 身份在 turn/end 才动) ─────────────────────────

    async def request_checkout(self, name: str, title: str = "", note: str = "") -> str:
        """Queue a line switch — validated here, executed at turn/end.

        A second request in the same turn is a protocol violation: the first one is dropped and
        the caller gets a loud error. Honouring either silently would leave the ego unable to say
        which line it actually asked for.
        """
        manager = self._memento_manager
        target = validate_branch_name(name)
        current = manager.active_branch
        if target == current:
            raise CheckoutRejected(f"already on `{current}` — a checkout has to move somewhere else")
        active = {ref.name for _, ref in await manager.list_branches()}
        if target not in active:
            raise CheckoutRejected(
                f"no active line named `{target}` — archived lines cannot be entered, and a line "
                f"that never existed cannot either (active: {', '.join(sorted(active))})"
            )
        if not title.strip():
            raise CheckoutRejected(
                "a checkout must say why it leaves: pass `title=` — it titles both anchors"
            )
        if self._pending_checkout is not None:
            dropped = self._pending_checkout.name
            self._pending_checkout = None
            raise CheckoutRejected(
                f"a checkout to `{dropped}` was already queued this turn — it has been cleared. "
                "One transition per turn."
            )
        self._pending_checkout = CheckoutRequest(name=target, title=title.strip(), note=note)
        return f"[memento] checkout to `{target}` queued — it takes effect at the end of this turn."

    # ── compact (原地 surface replace; 上一有效 run 决定, 下一 run 启动执行) ──

    def fold_wants_next_frame(self) -> bool:
        """Whether the pending compact is a replan fold — it owns the next frame.

        A replan is self-driven and always happens mid-conversation: after the anchor lands the
        human may never speak again, so waiting for an external signal would leave the new epoch
        stranded. The run exit reads this and declares ``need_observe`` on the observer; the
        mindflow's echo loop then issues the next thinking inside the same attention — no signal,
        no timer, and no race with the closing turn.

        Threshold compaction stays out: it is a system decision, and the next frame it would
        open has no owner waiting for it.
        """
        return self._pending_compact and (self._compact_no_tail or self._compact_hard)

    async def on_run_exit(self, valid: bool) -> None:
        """run 边界回调 —— 只在**有效** run (无异常 / 无中断 abort) 之后确认是否要 compact.

        valid=False 时清空待执行位（异常 run 的上下文状态不可信，不能据此压）。valid=True 时按
        **绝对**窗口阈值 ``compact_tokens`` 判定：`window_size`（最近一次 assistant/message 的 usage）
        达标且存在 SCS（至少两个 commit）→ 置位，交给下一个 run 启动时执行。
        """
        if not valid:
            if not self._compact_hard:
                self._pending_compact = False
                self._compact_no_tail = False
            self._stop_cleanup_active = False
            return
        manager = self._memento_manager
        if self._compact_no_tail:
            # replan 不看窗口阈值, 也不需要两个锚点的 SCS —— 它切在自己的 end_turn 上.
            self._pending_compact = True
            return
        if self._window_size >= manager.config.compact_tokens and await manager.compact_cut_turn() is not None:
            self._pending_compact = True
        self._stop_cleanup_active = False

    async def compact_if_pending(self) -> CompactOutcome | None:
        """run 启动前调用：有 pending 就原地 compact，无则 no-op.

        Returns the opening the next epoch must carry, or None when nothing was compacted.
        The ``<memento>`` is rendered **before** the surface replace — a render failure aborts
        the compact, because trading a live surface for a stale view loses data. The supplement
        is a raw message record — the last session span the memento's last summarized commit
        cannot cover — captured before the RPC so a cancelled compact can be completed on the
        next frame. Nothing waits for a note to be produced: the new epoch opens immediately,
        and the raw span rides along.
        """
        if not self._pending_compact:
            return None
        self._pending_compact = False
        hard = self._compact_hard
        self._compact_hard = False
        keep_tail = not self._compact_no_tail
        self._compact_no_tail = False
        # 这一帧的 notice 用完即清: 折叠只发生一次, 上一句不能漏进后面的阈值压缩.
        fold_last = self._fold_last_line
        self._fold_last_line = ""
        manager = self._memento_manager
        cut = await manager.compact_cut(keep_tail=keep_tail)
        if cut is None:
            return None
        cut_turn, tip_coord = cut
        # Render the memento to the cut before touching the surface: if this fails, skip the
        # compact entirely. A stale view in place of the live tail is worse than no compact.
        try:
            memento = await manager.aview_message(until=tip_coord if keep_tail else None)
        except Exception:
            self._logger.exception("dolores compact skipped — memento view failed")
            return None
        supplement: list[Message] = []
        if not keep_tail:
            try:
                supplement = await manager.asupplement()
            except Exception:
                # A supplement failure must not block the cut: the epoch opens without it.
                self._logger.exception("dolores compact: supplement unavailable — opening without it")
                supplement = []
        reason = "hard" if hard else ("threshold" if keep_tail else "replan")
        notice = self._compact_notice(
            reason=reason, coord=tip_coord, last=fold_last,
        )
        self._last_compact_coord = tip_coord or ""
        self._last_compact_kind = (
            "auto·hard" if hard else ("auto" if keep_tail else "manual")
        )
        outcome = CompactOutcome(memento=memento, supplement=supplement)
        # 请求发出前先暂存: 取消落在 RPC 中间时, 插件可能已经换了 surface, 而调用方还没拿到返回值.
        self._compact_outcome = outcome
        try:
            result = await self._launcher.call(
                _DOLORES_COMPACT,
                {"notice": notice, "cut_turn": cut_turn},
            )
            if not (result or {}).get("replaced"):
                # 没有可遮蔽的节点 = 实际没压 —— 不开新 epoch, 不白复位一次 cognition.
                self._compact_outcome = None
                return None
            self._compact_outcome = None
            self._session_compactions += 1
            # 新 epoch 的 prompt 重新起账: cache hit 从这一刻重新累计.
            self._epoch_uncached = 0
            self._epoch_cache_read = 0
            self._logger.info("dolores compact at turn %s (window=%s)", cut_turn, self._window_size)
            return outcome
        except asyncio.CancelledError:
            # 取消落在 RPC 中间: 插件可能已经 appendReplace 了、结果未知. outcome 保留在
            # _compact_outcome, 下一帧 take_compact_outcome() 取走补开 epoch.
            self._logger.warning(
                "dolores compact cancelled mid-flight at turn %s — surface state unknown; "
                "keeping the supplement for the next frame",
                cut_turn,
            )
            raise
        except Exception:
            # 普通异常(连接失败/参数错)维持清理: 若保留 outcome 会让 on_run_exit 每轮重武装 pending,
            # 形成「压一次失败 → 开 epoch → 再压失败」的每两帧一次全量复位回环, 比丢 supplement 更糟.
            self._compact_outcome = None
            self._logger.exception("dolores compact failed — degraded")
            return None

    def take_compact_outcome(self) -> CompactOutcome | None:
        """取走 compact 跨取消遗留的 outcome —— 调用方据此补开 epoch; 无遗留则 None."""
        outcome, self._compact_outcome = self._compact_outcome, None
        return outcome

    def _compact_notice(self, *, reason: str = "threshold", coord: str = "", last: str = "") -> str:
        """The fold notice — the only surface content left after the prefix is replaced.

        ``reason`` 把"我按下的"和"系统替我按的"分开：replan 切在自己的 note 上，整段不留；
        threshold 切在 tip 之前，tip 的 span 仍是 live tail。说明是折叠之后唯一能解释"刚才
        发生了什么"的东西，所以它必须带地址与原因，而不是一句无人称的通用话。

        ``last`` 是折叠那一轮的最后一句（可为空：CTML 为主的轮次本来就没有
        assistant 文本）。它只是指称锚，不是摘要 —— 有就带一行，没有就算了。
        """
        attrs = f'kind="folded" reason="{reason}"'
        if coord:
            attrs += f' at="{coord}"'
        if reason == "replan":
            lead = f"You released your attention into {coord}; the conversation up to it is gone."
            if last:
                lead += f' Your last line: "{html.escape(last, quote=False)}"'
        elif reason == "hard":
            lead = (
                f"Your context hit the hard limit mid-turn; the turn was cut before the next step. "
                f"The conversation before {coord} is folded away and {coord} stays as the live tail. "
                f"Check whether your last action finished before continuing."
                if coord else
                "Your context hit the hard limit mid-turn; the turn was cut before the next step. "
                "Check whether your last action finished before continuing."
            )
            if last:
                lead += f' Your last line: "{html.escape(last, quote=False)}"'
        else:
            lead = (
                f"Your context was compacted to stay within the model window; the conversation "
                f"before {coord} is folded away, and {coord} stays as the live tail."
                if coord else
                "Your context was compacted to stay within the model window."
            )
        return f"<memento_notice {attrs}>{lead}</memento_notice>"

    async def _session_start_turn(self) -> int:
        """本 session 的区间下界 (**开**): 上个 commit 的 end_turn (同 session); 跨 session 从 0 重编号.

        下界开 → turn ``start_turn`` 归上一个锚点, 本锚点从它之后起; 于是相邻锚点严丝合缝
        (`(0,1] (1,2]`), 下界逐字抄旧的 ``end_turn``, 不需要 +1.
        """
        manager = self._memento_manager
        previous = await manager.latest_ref()
        if previous is not None and previous.session_id == self._ego_session_id:
            return previous.end_turn
        return 0

    # ── RPC (narrow bridge to the plugin) ────────────────────────────

    async def rpc_tool_result(
            self,
            call_id: str,
            result: dict | list | str | None,
            moment: dict | None = None,
            cancel: bool = False,
            turn: int | None = None,
    ) -> None:
        """Unlock a pending tool: {callId, result, moment, cancel, turn}.

        result = the tool's return value for the model (a "{epoch}-{moment}" short id for
        fetch_next_moment). moment = the moment payload to inject — the *same* ``{context, inputs,
        moment_id}`` protocol as ``thinking/enter`` uses (see ``moment_payload``), never a
        context-only slice: the moment already drained its percepts, so dropping ``inputs`` here
        would destroy them. The plugin injects the moment then resolves the result. callId is
        passed through for routing.
        cancel = cut the turn as soon as the result lands (the turn ends without a final answer; the
        plugin binds it to the turn the tool was called in).
        turn = the turn the tool was called in. It lets the plugin bind a result that arrives before
        dsh dispatched the tool's execute to the right turn, and clean such early results per turn.
        """
        await self._launcher.call(_DOLORES_TOOL_RESULT, {
            "callId": call_id,
            "result": result,
            "moment": moment,
            "cancel": cancel,
            "turn": turn,
        })

    async def push_moment(self, moment: Moment, moment_id: str) -> None:
        """Deliver one whole frame into a turn that is *already running*.

        ``thinking/enter`` is the only delivery point today — after it, the next frame
        has to wait for the turn to end. This route carries the same payload protocol
        (context + inputs, see ``moment_payload``), so a buffered impulse reaches the
        model at the next step instead of at the next turn.
        """
        # A next moment arrived mid-run: disarm the wait_next timeout.
        self.cancel_wait_timeout()
        await self._launcher.call(_DOLORES_MOMENT_PUSH, {
            "moment": self._moment_payload(moment, moment_id),
            "thinkingToken": self._thinking_token,
        })

    async def probe_pending_moment_and_steer(self) -> bool:
        """settle 2a: 探针 —— 检查 dsh 侧是否还有未消费的 pending moment, 有则空 steer 开下一 turn.

        返回 True 表示插件侧确实 steered（有新 turn 要消费）。fire-and-forget 的 ``push_moment``
        没有返回值, 这个探针就是"我 push 过、dsh 消费没有"的唯一事实来源。
        """
        try:
            result = await self._launcher.call(_DOLORES_TURN_END_PROBE, {
                "thinkingToken": self._thinking_token,
            })
        except Exception:
            self._logger.exception("turn-end-probe failed — treating as no pending moment")
            return False
        return bool(result.get("steered")) if isinstance(result, dict) else False

    def moment_payload(self, moment: Moment, moment_id: str) -> dict:
        """moment → the one wire payload **every** delivery path carries: context + inputs.

        Both delivery paths — ``thinking/enter`` and ``tool-result`` — hand over the same moment
        data protocol. The earlier split (enter = context + inputs, tool-result = context only) was
        a silent loss channel, not a simplification: ``observe()`` *drains* whatever percepts were
        injected since the last observation into the moment it produces, and a path that then
        structurally drops ``inputs`` destroys that text outright. A frame carrying a buffered
        impulse (verdict ``buffered`` rides the next observation as percepts) could therefore be
        consumed by a mid-thought ``moss_interpret`` observation and never reach the model at all.

        The consume/deliver decoupling is the defect; the invariant is "no delivery path drops
        inputs". Slot mapping (context vs inputs) lives in ``_moment_payload``.
        """
        return self._moment_payload(moment, moment_id)

    def needs_observe(self, thinking: "Thinking") -> bool:
        """Whether this frame is a self-driven observe continuation (the previous round's echo required another look).

        The shell trajectory marks ``need_observe`` when an interpreter settles (a command finished, so the ghost
        should look back at what it did); the mindflow loop turns that into the next thinking frame. Such a frame
        often carries no percepts — it is the ghost's own continuation, not a new input — so the plugin needs the
        flag to know it must open a turn instead of buffering the frame as pure background.
        """
        previous = thinking.moment.previous
        return bool(previous is not None and previous.need_observe)

    def next_thinking_seq(self) -> int:
        """铸下一个 thinking 配对序 — 单调, 每 session 一次递增.

        enter 是可取消的 task, 它的 HTTP 请求一旦在飞, 取消就收不回来 —— 插件侧的到达顺序因此
        不保证与发起顺序一致. enter 与 exit 带同一个序, 插件只关自己那一次的 gate, 迟到的
        (序号更小的) enter 一律无视. 于是 exit(N) 不可能关掉 enter(N+1) 开的那道门.
        """
        self._thinking_seq += 1
        return self._thinking_seq

    async def enter_thinking(self, thinking: "Thinking", thinking_seq: int) -> None:
        """Inject moment (context/inputs) + epoch + effort + thinkingToken + thinkingSeq to start a thinking turn.

        ``thinkingSeq`` pairs this enter with its exit (see ``next_thinking_seq``).

        ``effort`` is the frame's single thinking effort, taken from the impulse's ``thinking_effort``
        (``'none'`` = don't drive a turn, ``''`` = no opinion, a depth = apply it). Resolution:

            effort = frame_effort if frame_effort != '' else pending declaration (if any)

        A frame that carries its own effort wins and the pending declaration is untouched; the
        declaration is consumed only on the frame that actually **uses** it, so a ``'none'`` frame
        (or any other frame with its own effort) can never silently eat it.

        The depth travel is one-shot on this side but not one-turn on the model side: the plugin
        writes it as a pending model selection and releases it once ``request/header`` adopts it,
        which leaves the depth in the durable request config. The UI/settings can therefore change
        it afterwards — the ghost never pins the session.
        """
        moment = thinking.moment
        moment_ref = f"{thinking.observer.epoch.index}-{moment.index}"
        frame_effort = thinking.effort()
        if frame_effort != "":
            effort = frame_effort
        elif self.default_thinking_effort is not None:
            effort = self.default_thinking_effort
            self.default_thinking_effort = None
        else:
            effort = ""
        self._state.thinking = True
        self._state.thinking_since = time.monotonic()
        self._cancel_idle_ping()
        self._idle_pings = 0
        self._idle_replan_sent = False
        if self._stop_cleanup_pending:
            self._stop_cleanup_active = True
            self._stop_cleanup_pending = False
            notes = list(self._stop_cleanup_notes)
            body = "\n".join(f"- {n}" for n in notes) or "- (no notes)"
            self._notices.append(Message.new(tag="stop_runtime_prepare").with_content(
                "Your stop_runtime was deferred for one cleanup turn. Pre-stop checks reported:\n"
                f"{body}\n"
                "Do what is needed, then call stop_runtime again — with nothing left to report "
                "it stops at once."
            ))
        self._context_notice_line = self._compose_context_notice()
        await self._lifecycle.fire_thinking_start(
            ThinkingStartEvent(seq=thinking_seq, turn=self._last_turn, effort=effort)
        )
        # 模型声明与档位同一条路: 一次性, 由下一帧带走. 帧上没有与之竞争的第二来源, 所以任何
        # 一帧 (含 'none' 背景帧) 带上它都是有效的 —— 插件在判定 turn 驱动之前就把它写掉了.
        provider = ""
        model = ""
        if self.default_model is not None:
            provider, model = self.default_model
            self.default_model = None
        epoch = thinking.observer.epoch
        opening = self._epoch_payload(thinking)
        payload = {
            "moment": self._moment_payload(moment, moment_ref),
            "position": opening.position if opening is not None else None,
            "memory": opening.memory if opening is not None else None,
            "epoch": opening.epoch if opening is not None else None,
            # epoch 幂等键: plugin 据此丢弃迟到/重复的 epoch 帧 (epochIndex <= 已见到的最大 index).
            # 送达后打戳必然允许重发, 重发与乱序到达都由这一键去重.
            "epochIndex": epoch.index if opening is not None else None,
            # notices (commit 提醒 / 已提交告知 / wait_next 的 expect) — 与 moment 同级注入, 每帧排空.
            "notices": self._frame_notices(),
            "effort": effort,
            # 模型声明 (provider/model) — 与档位同一个写入口: 插件在 turn 边界写一次
            # selectForNextRequest. 空串 = 不表态, 模型保持在 dsh 侧现状.
            "provider": provider,
            "model": model,
            "thinkingToken": self._thinking_token,
            "thinkingSeq": thinking_seq,
            # observe continuation: empty inputs still drive a turn — see needs_observe().
            "needsObserve": self.needs_observe(thinking),
        }
        await self._launcher.call(_DOLORES_THINKING_ENTER, payload)
        # 送达后才打戳: enter 丢失/被取消时, 下一帧必须能重发 epoch (含 memory 与整个 opening).
        # index 单调, 迟到的旧 enter 不会把戳退回去.
        if opening is not None and epoch.index >= self._moment_epoch_index:
            self._moment_epoch = epoch.id
            self._moment_epoch_index = epoch.index

    def _drain_notices(self) -> list[str]:
        """排空 notice 队列 → 纯文本 (与 moment 同级, 由 plugin 挂载到本步历史; notice 无图)."""
        notices, self._notices = self._notices, []
        return [notice.to_content_string() for notice in notices if not notice.is_empty()]

    def _frame_notices(self) -> list[str]:
        """The frame's notices: drained queue + the pending wait expectation (one-shot, first)."""
        notices = self._drain_notices()
        expect = self.take_wait_expect()
        if expect:
            notices.insert(0, Message.new(tag="expect").with_content(expect).to_content_string())
        return notices

    async def exit_thinking(self, thinking_seq: int) -> None:
        """Reverse the thinking state; the plugin does the relevant teardown.

        A non-idle agent is cancelled by the plugin. Blocks for confirmation with a fail-safe timeout
        so a stalled plugin degrades instead of hanging the exit. ``thinking_seq`` is the one this
        frame's enter carried — the plugin closes only that enter's gate.
        """
        ok = True
        try:
            await self._launcher.call(
                _DOLORES_THINKING_EXIT,
                {
                    "thinkingToken": self._thinking_token,
                    "thinkingSeq": thinking_seq,
                },
                timeout=_EXIT_RPC_TIMEOUT,
            )
        except Exception:
            ok = False
            self._logger.exception("thinking/exit failed — degraded; state may be stale")
        finally:
            self._state.thinking = False
            self._state.thinking_since = None
            self._lifecycle.fire_thinking_exit(
                ThinkingExitEvent(seq=thinking_seq, ok=ok)
            )
            self._arm_idle_ping()

    def _context_message(self, moment: Moment, moment_id: str) -> Message | None:
        """context slot — as_moment_message excluding percept/hint (echoes/dynamic/executing).

        Folded into one ``<moment moment_id=...>`` message, injected as background. moment_id is a
        "{epoch.index}-{moment.index}" composite id (not a uuid). None when there is no context content.
        """
        return moment.as_moment_message(
            always_return=False,
            with_moment_id=False,
            with_percepts=False,
            with_inputs=False,
            with_hint=False,
            attributes={'moment_id': moment_id},
        )

    def _inputs_message(self, moment: Moment) -> Message | None:
        """inputs slot — default-slot deliveries + hint wrapped into one ``<inputs>`` message.

        Reuses moment.inputs_messages with executing excluded — executing belongs to the context
        slot, not the inputs slot. None when there are no deliveries and no hint.
        """
        messages: list[Message] = list(moment.inputs_messages(with_command_executing=False))
        if not messages:
            return None
        return Message.new(tag='inputs').with_messages(*messages)

    def _percepts_message(self, moment: Moment) -> Message | None:
        """percepts slot — role-classified deliveries, one inner tag per role.

        A delivery that carries an identity of its own (a tool callback, another context's
        answer, a node's inbox) must not mix into ``<inputs>``: it gets a bucket the model can
        tell apart. None when nothing carried a role.
        """
        blocks: list[Message] = []
        for role, bucket in moment.percepts.items():
            delivered = [
                msg for messages in bucket.values() for msg in messages if not msg.is_empty()
            ]
            if delivered:
                blocks.append(Message.new(tag=role).with_messages(*delivered))
        if not blocks:
            return None
        return Message.new(tag='percepts').with_messages(*blocks)

    def _moment_payload(self, moment: Moment, moment_id: str) -> dict:
        """moment → wire content of three slots: context + inputs + percepts.

        context = the <moment> fold (echoes/dynamic/executing, inject); inputs = the <inputs>
        fold (default-slot deliveries + hint, steer); percepts = the <percepts> fold (each role
        its own inner tag, steer). The mapping is done Python-side; the plugin receives ready
        content blocks. Text is passed through; images are converted to base64
        EncodedImageAttachment (multimodal preserved). moment_id = "{epoch.index}-{moment.index}".
        """
        context_msg = self._context_message(moment, moment_id)
        inputs_msg = self._inputs_message(moment)
        percepts_msg = self._percepts_message(moment)
        return {
            "context": [
                self._content_payload(content)
                for content in context_msg.as_contents(with_meta=True)
            ] if context_msg is not None else [],
            "inputs": [
                self._content_payload(content)
                for content in inputs_msg.as_contents(with_meta=True)
            ] if inputs_msg is not None else [],
            "percepts": [
                self._content_payload(content)
                for content in percepts_msg.as_contents(with_meta=True)
            ] if percepts_msg is not None else [],
            "moment_id": moment_id,
        }

    def _content_payload(self, content: Content | dict) -> dict[str, Any]:
        """MOSS content → dsh wire content. Images keep their base64, reshaped as EncodedImageAttachment."""
        if content.get("type") == "image":
            source = content.get("source") or {}
            return {
                "type": "image",
                "mediaType": source.get("media_type"),
                "data": source.get("data", ""),
            }
        return content

    def _position_blocks(self) -> list[dict]:
        """The ego's session position as wire blocks — first group of the epoch opening."""
        return [
            self._content_payload(content)
            for content in self._position.as_message().as_contents(with_meta=True)
        ]

    @property
    def session_position(self) -> SessionPosition:
        """The ego's position in the ghost's topology — structured, shared with emanations."""
        return self._position

    def _epoch_payload(self, thinking: "Thinking") -> EpochOpening | None:
        """epoch slot — position + memory + <cognition_epoch> content blocks, on epoch change.

        The frame carries the session position first, then memory, then one
        ``<cognition_epoch index=N>`` container: the context buckets' messages (each carries its
        own tag, buckets sorted by key), then the ``<baseline>`` block. Memory is the ghost's
        shared long-term face (journal today); the epoch is this cognition span's opening. All
        are rebuilt on every epoch change, so a compact replaces the previous set instead of
        appending a second copy. The plugin is a dumb transport — it only receives content
        blocks, it does not parse structure. Returns on the first frame and on every epoch
        change; None when unchanged.

        Pure peek: it does not stamp ``_moment_epoch``. The stamp happens only after the enter
        RPC succeeds (see ``enter_thinking``) — a lost enter must not burn the epoch, or the
        pair would never be re-sent.
        """
        epoch = thinking.observer.epoch
        if epoch.id == self._moment_epoch:
            return None
        children: list[Message] = []
        # 桶间没有顺序: 容器声明"平级", 渲染者负责把它落成确定的字节 — 按 key 排序,
        # 不依赖注册顺序. 桶内顺序仍然是提供者的.
        for context_key in sorted(epoch.context):
            children.extend(epoch.context[context_key])
        if epoch.baseline:
            baseline_msgs = [
                Message.new(tag=key).with_content(value)
                for key, value in epoch.baseline.items()
                if value
            ]
            children.append(Message.new(tag="baseline").with_messages(*baseline_msgs))
        memory_blocks = [
            self._content_payload(content)
            for message in self._epoch_memory()
            for content in message.as_contents(with_meta=True)
        ]
        position_blocks = self._position_blocks()
        if not children:
            # An empty epoch container must not suppress the rest of the opening frame.
            return EpochOpening(position=position_blocks, memory=memory_blocks, epoch=[])
        container = Message.new(tag="cognition_epoch", attributes={"index": str(epoch.index)}).with_messages(*children)
        epoch_blocks = [
            self._content_payload(content)
            for content in container.as_contents(with_meta=True)
        ]
        return EpochOpening(position=position_blocks, memory=memory_blocks, epoch=epoch_blocks)
