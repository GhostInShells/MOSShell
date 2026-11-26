"""
DshSession — 持有 dsh session 句柄的会话级 facade.

与 DshClient(全局管理面) 分工: DshClient 回答「dsh 全局有哪些东西」, DshSession 回答
「某一个 session 自己能做什么」。两者同走 apiproxy http 面, 但 DshSession 绑定单个
sessionId, 把身份与原始 rpc 入参对象屏蔽掉。

屏蔽约定 (facade 的立身之本):
- 入参屏蔽: 方法收 plain args, 不收 Session*Params; sessionId 由 facade 自动填充,
  调用方永远不用传。
- 返回值不屏蔽: 原始动词方法直接返回 types/ 里已建的 pydantic value 模型 (SessionPromptValue
  等), 不做二次封装。唯一例外是 run() — 它组合多帧产出 DshRunResult (对齐官方 SDK RunResult)。

两个驱动层次 (对齐官方 dsh SDK 的 client.session_prompt / Session.run 分层):
- 原始动词: prompt() / cancel() 是 dsh 原生动词的薄透传 (fire-and-return, 返回 accepted),
  不阻塞在 turn 上。适合"发出去就不管"的异步驱动。
- 单轮对话: run() 是组合出的阻塞单轮 (官方 SDK Session.run 的语义) — 发 prompt,
  等本轮 turn/end, 返回 final_response + finish_reason + events。这是"可以 loop 它的关键"。
  cancel() 是它对称的标准中断: 中断在跑的 turn, 使 pending run() 以 turn/end 结算。

依赖方向 (不互绑, 防治理循环):
- DshSession 只持有 DshClient(叶子) 与 sessionId, 不持有 launcher。
- 帧流依赖被反转: session 暴露 accept_host_event ($events 运行态) + accept_session_event
  (session 事件) 两个入口, 由 owner 单向注册喂帧 — $events 流收运行态, session/follow 流收
  session event。
- 退出解绑: session 关闭时 fire on_exit 回调, owner 借回调解绑喂帧入口, 引用链断。

生命周期:
- async with: __aenter__ 起消费 task, __aexit__ 拆除; 可提前 close() 幂等关闭。
- is_running() -> bool: 本对象的生命周期激活态 (_started and not _closed), 是消费门控,
  不是 dsh 运行态。
- close() 幂等: 停消费 task → fire on_exit 回调 (异常隔离)。

状态:
- 消费门控用 is_running() — 没启动就不监听, 防 queue 爆炸。
- dsh 运行态 (api-session/status{running}) 被 session 消费, 经 running 属性读取,
  经 when_running/when_idle 等待翻转 (状态镜像事件, 非生命周期态)。

事件消费:
- 线性消费: accept_host_event / accept_session_event 只入队不处理(无背压, append + Event.set),
  消费 task 逐帧处理。
- session/event 帧按事件名分派到 on_session_event* 注册的分派闭包 (阻塞消费, 逐 handler await)。
- 本文件经 on_session_event_model 注册 token 记账 (assistant/message usage); instruction /
  surface 走 plugin 路由 pull (见 instruction() / surface_messages())。
- close() 清空分派闭包集合, 释放回调引用 (消费方 aexit 时主动 close 帮助回收)。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, TypeVar

from ghoshell_dsh.blueprint.agent import ChatReply, ForkResult, InjectResult
from ghoshell_dsh.blueprint.anchor import DshSessionAnchor
from ghoshell_dsh.blueprint.models.llm import LlmConfigPatch
from ghoshell_dsh.blueprint.models.session_events import ContentBlock
from ghoshell_dsh.blueprint.models.session_state import SessionPolicy
from ghoshell_dsh.v0_2_0 import wire
from ghoshell_dsh.v0_2_0.client import DshClient
from ghoshell_dsh.v0_2_0.types import sessions
from ghoshell_dsh.v0_2_0.types.session_events import (
    AssistantMessageEvent,
    Message,
    SessionEvent,
    SessionEventModel,
    TokenUsage,
    TurnEnd,
    TurnStart,
)
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

__all__ = ["DshRunResult", "DshSession"]

# 消费 task 连续处理 _YIELD_EVERY 帧后主动 sleep(0.0) 让出 loop, 防长队饿死其它任务.
_YIELD_EVERY = 64

# plugin 观测面路由 (与 moss-dolores-ghost-plugin.ts 的 DOLORES_SESSION_* 常量对齐, 跨语言契约).
_DOLORES_SESSION_INSTRUCTION = "/moss-api/ghost/dolores/session/instruction"
_DOLORES_SESSION_SURFACE = "/moss-api/ghost/dolores/session/surface"

# 插件动词 (本包自己的): ``ghoshell/anchor`` 写下一个坐标 (纯读); ``ghoshell/chatOffRecord``
# 在这个会话的上下文上问一句, 什么也不写回 —— 两者都不在 dsh 里留下任何东西.
_GHOSHELL_ANCHOR = "ghoshell/anchor"
_GHOSHELL_CHAT_OFF_RECORD = "ghoshell/chatOffRecord"
_GHOSHELL_ARCHIVE_SESSION = "ghoshell/archiveSession"
_GHOSHELL_SESSION_STATE = "ghoshell/sessionState"
_GHOSHELL_WAIT_STATE = "ghoshell/waitState"
_GHOSHELL_INJECT = "ghoshell/inject"
_GHOSHELL_SESSION_POLICY = "ghoshell/sessionPolicy"
_GHOSHELL_SET_SESSION_POLICY = "ghoshell/setSessionPolicy"
_GHOSHELL_FORK_SESSION = "ghoshell/forkSession"
_GHOSHELL_ATTACH_WORKSPACE = "ghoshell/attachWorkspace"

# on_session_event 泛型参数: E 绑定具体模型类, 回调收该类强类型实例.
E = TypeVar("E", bound=SessionEventModel)

# session 关闭回调: owner 用它解绑喂帧入口 / 清理引用. 无参同步.
ExitCallback = Callable[[], None]

# 分派闭包: on_session_event* 注册时生成, 收原始信封 SessionEvent, 内部完成强类型重建或原样
# 透传, 放进按事件名分组的集合. 消费方收的类型由注册方法决定 (raw 信封 vs 强类型模型).
EventDispatcher = Callable[[SessionEvent], Awaitable[None]]

# 通配事件名: on_session_event(WILDCARD_EVENT, cb) 注册 catch-all — 每个 session/event 帧都派发,
# 不挑事件名 (全量观测面, 如 DoloresRun 的 _events 累积 + _last_seq 推进). 仅 raw 注册有意义;
# on_session_event_model 绑定具体 model_cls.event_type(), 与通配无关.
WILDCARD_EVENT = "*"


class DshRunResult(BaseModel):
    """一轮 run() 的结果 — 对齐官方 SDK 的 RunResult (单轮: prompt → turn 结束).

    字段镜像官方 dsh Python SDK 的 ``RunResult`` (见 dsh 源码 python/sdk/.../api.py), 去掉
    传输专属的 ``notifications`` / ``session_root``, 保留对 loop 有用的四元组。
    """

    model_config = ConfigDict(extra="allow")

    session_id: str = Field(default="")
    turn: int = Field(default=0, description="本轮 turn 号 — 由本轮第一个 turn/start 锚定; 0 = 未见 turn/start.")
    final_response: str = Field(default="", description="本轮最后一条 assistant/message 的 text 块拼接.")
    finish_reason: str = Field(default="", description="本轮 turn/end 的 data.reason.kind; 无 turn/end 时为空串.")
    events: list[SessionEvent] = Field(default_factory=list, description="本轮 turn 区间内收集的原始事件.")


def _normalize_content(content: list[sessions.PromptContentPart] | str) -> list[sessions.PromptContentPart]:
    """str → ``[{type:text, text}]``, 与官方 SDK 的 normalize_input 同形; list 原样透传."""
    if isinstance(content, str):
        return [sessions.PromptContentPart(type="text", text=content)]
    return list(content)


def _final_response(events: list[SessionEvent]) -> str:
    """取区间内最后一条 assistant/message 的 text 块拼接 (镜像官方 SDK final_response)."""
    for event in reversed(events):
        message = wire.model_from_event(AssistantMessageEvent, event)
        if message is None:
            continue
        return "".join(block.text or "" for block in message.message.content if block.type == "text")
    return ""


class DshSession:
    """会话级 facade: 绑定一个 sessionId, 屏蔽 rpc 入参对象, 封装驱动动词."""

    def __init__(
        self,
        *,
        session_id: str,
        client: DshClient,
        logger: logging.Logger | None = None,
    ) -> None:
        self._session_id = session_id
        self._client = client
        self._logger = logger or logging.getLogger(__name__)
        # dsh 运行态 (host/session-status{running} 由 session 自己消费、持有).
        self._dsh_running = False
        # 运行态镜像事件: running ⇄ idle 翻转时同步 set/clear, 对外经 when_running/when_idle 等待.
        # 初始假设新建 session 的 agent 处于 idle (host/session-status 首帧到来前不拉基线).
        self._running_event = asyncio.Event()
        self._idle_event = asyncio.Event()
        # 会话累计 token 用量 (assistant/message usage 累加, 纯记账 — 消费方经 on_session_event* 订阅).
        self._token_usage = TokenUsage()
        # 会话级事件治理: 事件名 → 分派闭包集合 (on_session_event* 注册时由 model_cls+callback 包成).
        self._event_handlers: dict[str, set[EventDispatcher]] = {}
        # 内部治理回调 — token 记账: 与外部消费同一机制 (dogfooding on_session_event_model).
        self.on_session_event_model(AssistantMessageEvent, self._on_assistant_message)
        # 观测状态镜像: model catalog 由 session/modelCatalog 拉取; cwd/agent_preset 是会话常量,
        # 由 follow 快照 header 或 host/session-added 帧拉取. instruction 走 plugin 路由 pull (见 instruction()).
        self._model_catalog: sessions.ModelCatalog | None = None
        self._cwd: str | None = None
        self._agent_preset: str | None = None
        # follow 快照 cursor (session/page 的 throughSeq 来源); 由 accept_follow_snapshot 喂入.
        self._cursor: int | None = None
        # 快照落地的信号: create_session() 只是接线, 快照是随后到的帧; 读会话常量前要等它.
        self._snapshot_event = asyncio.Event()
        # 线性消费: deque 存帧, Event 唤醒消费 task (空等待阻塞, 不忙旋).
        self._queue: deque = deque()
        self._wakeup = asyncio.Event()
        self._consume_task: asyncio.Task | None = None
        self._on_exit_callbacks: list[ExitCallback] = []
        self._started = False
        self._closed = False
        # 单轮驱动门控: 同一 session 同时只允许一个 run() 在飞 (对齐 ACP "one in-flight request per session").
        self._run_active = False

    # ---- 生命周期 ---- #

    async def __aenter__(self) -> Self:
        if self._started:
            return self
        self._started = True
        self._consume_task = asyncio.create_task(self._consume_loop())
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def close(self) -> None:
        """幂等提前关闭: 停消费 task → 清事件分派闭包 → fire on_exit 回调.

        清空 _event_handlers 释放回调闭包引用 (消费方 aexit 时主动 close 帮助内存回收).
        """
        if self._closed:
            return
        self._closed = True
        task = self._consume_task
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            self._consume_task = None
        self._event_handlers.clear()
        for callback in self._on_exit_callbacks:
            try:
                callback()
            except Exception:
                self._logger.exception("dsh session %s on_exit callback failed", self._session_id)

    def on_exit(self, callback: ExitCallback) -> None:
        """注册 session 关闭时的回调 (owner 用它解绑喂帧入口 / 清理引用)."""
        self._on_exit_callbacks.append(callback)

    def is_running(self) -> bool:
        """本对象生命周期激活态 (_started and not _closed), 消费门控, 非 dsh 运行态."""
        return self._started and not self._closed

    @property
    def session_id(self) -> str:
        """本 facade 绑定的 dsh session id."""
        return self._session_id

    # ---- 帧入口 (owner 喂帧, 反转依赖) ---- #

    def accept_host_event(self, event: str, args: list[Any]) -> None:
        """owner 单向喂 $events emit 入口: 没启动不监听, 按 sessionId 分流, 只入队.

        $events 是应用级转发事件流 (api-session/status·added·…), 载荷为位置参数 args。
        """
        if not self.is_running():
            return
        if event == "api-session/added":
            summary = args[0] if args else None
            if not isinstance(summary, dict) or summary.get("sessionId") != self._session_id:
                return
        elif not args or args[0] != self._session_id:
            return
        self._queue.append(("host", event, args))
        self._wakeup.set()

    def accept_session_event(self, event: SessionEvent) -> None:
        """owner 单向喂 session 事件入口 (session/follow 流): 没启动不监听, 只入队.

        session 事件流是 per-session 的 (session/follow), 无需按 sessionId 过滤。
        """
        if not self.is_running():
            return
        self._queue.append(("event", event))
        self._wakeup.set()

    def accept_follow_snapshot(self, header: dict | None, cursor: int) -> None:
        """owner 在 follow 快照到达时喂入: 记录 cursor + header 的会话常量 (cwd/agentPreset).

        cursor 是 session/page 的 throughSeq 来源; header.cwd/agentPreset 是这些会话常量的
        权威源 (session/list 的 SessionSummary 在 0.1.5 已不携带 agentPreset).
        """
        self._cursor = cursor
        self._snapshot_event.set()
        if header is None:
            return
        if header.get("cwd") is not None:
            self._cwd = header["cwd"]
        if header.get("agentPreset") is not None:
            self._agent_preset = header["agentPreset"]

    # ---- 驱动动词 (入参屏蔽, 返回值不屏蔽) ---- #

    async def prompt(
        self,
        *,
        content: list[sessions.PromptContentPart],
        mode: str | Literal["queue", "steer"] = "queue",
        client_timezone: str | None = None,
    ) -> sessions.SessionPromptValue:
        params = sessions.SessionPromptParams(
            sessionId=self._session_id,
            mode=mode,
            content=content,
            clientTimeZone=client_timezone,
        )
        return await self._client.call("session/prompt", params, sessions.SessionPromptValue)

    async def cancel(self) -> sessions.SessionCancelValue:
        """标准中断: 停一个活跃 turn, 保留队尾工作 (dsh session.cancel, keepInbox).

        使在跑的 :meth:`run` 以本轮 turn/end 结算 (reason 落到 interrupted/aborted)。
        与 run() 对称 — fire-and-return 的中断动词, 不等 turn 停下来。
        """
        params = sessions.SessionCancelParams(sessionId=self._session_id)
        return await self._client.call("session/cancel", params, sessions.SessionCancelValue)

    async def run(
        self,
        content: list[sessions.PromptContentPart] | str,
        *,
        mode: str | Literal["queue", "steer"] = "queue",
        client_timezone: str | None = None,
        timeout: float | None = None,
    ) -> DshRunResult:
        """单轮对话 (阻塞) — 对齐官方 dsh SDK 的 ``Session.run``, 传输改走 web profile。

        语义: 发 prompt → 等本轮 turn 结束 → 返回结果。这是 loop 一个 session 的基本原语:

            for message in messages:
                result = await session.run(message)

        与 :meth:`prompt` 的分工: prompt 是 fire-and-return 的原生动词 (返回 accepted);
        run 是组合出的阻塞单轮 (返回 final_response + finish_reason + events)。

        实现口径 (对齐 SDK 的可见契约, 两处适配 MOSS 传输):
        - 先挂 catch-all 收集器再发 prompt, 不丢本轮 ``turn/start``。
        - SDK 用 ``agent/inbox/spliced`` 回执门控起点; Remote ``session/prompt`` 不回
          messageId, 故改以**本轮第一个 turn/start** 为起点门控 (更强: 直接锚定 turn 号)。
        - SDK 停在 whole-agent idle; 这里停在**本轮 turn/end** — 才能保证"只跑一轮",
          不被队尾排队的工作拖住。
        - ``final_response`` = 区间内最后一条 assistant/message 的 text; ``finish_reason`` =
          该 turn/end 的 reason.kind。

        ``cancel()`` 对称: 中断在跑的 turn, run 随即以 turn/end 结算 (reason 反映中断)。

        :param content: prompt 内容 — str 自动包成单个 text 块, 或 ``PromptContentPart`` 列表。
        :param mode: dsh 的 queue (独占下一 turn) / steer (下个 step 边界)。
        :param timeout: 本轮等待上限 (秒); None = 一直等。超时抛 ``asyncio.TimeoutError``。
        :raises RuntimeError: 已有 run() 在飞 (每 session 只允许一个 in-flight)。
        """
        if self._run_active:
            raise RuntimeError(f"dsh session {self._session_id}: run() already in flight")
        self._run_active = True
        # 本轮状态: 起点 (turn 号) 由 turn/start 定; reason 由匹配 turn 的 turn/end 定。
        # done 置位后不再收帧 — 消费循环可能在本任务醒来解绑前抢跑到队尾下一个 turn。
        state: dict[str, Any] = {"turn": None, "reason": None, "events": [], "done": False}
        turn_started = asyncio.Event()
        turn_ended = asyncio.Event()

        async def _collect(event: SessionEvent) -> None:
            if state["done"]:
                return
            if state["turn"] is None:
                start = wire.model_from_event(TurnStart, event)
                if start is None:
                    return
                state["turn"] = start.turn
                turn_started.set()
            state["events"].append(event)
            end = wire.model_from_event(TurnEnd, event)
            if end is not None and end.turn == state["turn"]:
                state["reason"] = end.reason
                state["done"] = True
                turn_ended.set()

        remove = self.on_session_event(WILDCARD_EVENT, _collect)
        try:
            await self.prompt(content=_normalize_content(content), mode=mode, client_timezone=client_timezone)
            if timeout is None:
                await turn_started.wait()
                await turn_ended.wait()
            else:
                await asyncio.wait_for(turn_started.wait(), timeout)
                await asyncio.wait_for(turn_ended.wait(), timeout)
        finally:
            remove()
            self._run_active = False
        reason = state["reason"]
        return DshRunResult(
            session_id=self._session_id,
            turn=int(state["turn"] or 0),
            final_response=_final_response(state["events"]),
            finish_reason=reason.kind if reason is not None else "",
            events=state["events"],
        )

    async def update_queue(
        self,
        *,
        item_id: str,
        action: sessions.QueueAction,
    ) -> sessions.SessionUpdateQueueValue:
        params = sessions.SessionUpdateQueueParams(
            sessionId=self._session_id,
            itemId=item_id,
            action=action,
        )
        return await self._client.call("session/updateQueue", params, sessions.SessionUpdateQueueValue)

    async def select_model(
        self,
        *,
        provider: str,
        model: str,
        reasoning_effort: str | None = None,
    ) -> sessions.SessionSelectModelValue:
        params = sessions.SessionSelectModelParams(
            sessionId=self._session_id,
            provider=provider,
            model=model,
            reasoningEffort=reasoning_effort,
        )
        return await self._client.call("session/selectModel", params, sessions.SessionSelectModelValue)

    async def models(self) -> sessions.ModelCatalog:
        return await self._client.call("session/modelCatalog", None, sessions.ModelCatalog, args_key=None)

    async def history(
        self,
        *,
        before_seq: int | None = None,
        max_messages: int | None = None,
    ) -> list[SessionEvent]:
        """向后读一页 session 事件 (session/page), 返回按 seq 升序的 SessionEvent 列表.

        throughSeq 取 follow 快照 cursor (会话最后已提交 seq); 快照未到达时抛错 —
        先等 follow 流开流 (accept_follow_snapshot) 再读历史.
        """
        if self._cursor is None:
            raise RuntimeError(
                f"dsh session {self._session_id}: follow cursor not known yet (no snapshot)"
            )
        params = sessions.SessionPageParams(
            address=sessions.SessionAddress(sessionId=self._session_id),
            throughSeq=self._cursor,
            beforeSeq=before_seq,
            maxMessages=max_messages,
        )
        value = await self._client.call("session/page", params, sessions.SessionPageValue)
        return [wire.event_from_dict(record.event) for record in value.records]

    async def anchor(self, *, seq: int | None = None, note: str | None = None) -> DshSessionAnchor:
        """写下一个坐标: 这个会话此刻在哪 —— 或它曾经在哪.

        ``seq=None`` 是"此刻"; 给了 seq 就是那个位置, 越界由插件显式报错, 不悄悄夹取.
        ``note`` 是锚点自己的记忆: 这里定了什么、为什么记这一点 —— 不写, 锚点只定位、不表态.

        与 ``fork()`` 的分工: fork 问 dsh 要一个新会话 (有副作用), anchor 只是把已有的事实抄下来
        (纯读). 所以它能随手调, 也能离开进程活下来 (``DshSessionAnchor.dump``).
        """
        value = await self._client.remote(
            _GHOSHELL_ANCHOR,
            {"sessionId": self._session_id, "seq": seq, "note": note},
        )
        return DshSessionAnchor.model_validate(value)

    async def inject(
        self,
        message: str,
        *,
        wait: str = "claimed",
        timeout: float = 30.0,
    ) -> InjectResult:
        """把一条消息放进对话里, 但**不唤醒它** —— 官方 `agent.inject`.

        三条要记住的事实:

        - 它落在 inbox 的 next-step 格, 在**下一个 step 边界**被取走 (也就是下一次模型调用),
          永远不会立刻生效;
        - 它不唤醒 driver: 会话闲着的时候, 它会一直等, 直到别的东西开了一个 turn.
          `steer` 落同一格但会唤醒 —— 两个动词的差别就这一条;
        - 被取走时它会以 `user/message` 事件进日志, id 相同. ``wait="claimed"`` 等的就是这个;
          没进日志就离开了 inbox, 说明被取消了, 这里会报错, 不报成功.
        """
        value = await self._client.remote(
            _GHOSHELL_INJECT,
            {
                "sessionId": self._session_id,
                "text": message,
                "wait": wait,
                "timeoutMs": int(timeout * 1000),
            },
            timeout=timeout + 10.0,
        )
        return InjectResult.model_validate(value)

    async def attach_workspace(self, path: str | None = None) -> str:
        """把这个会话登记进它目录所属的 workspace (或指定 ``path``), 返回 workspace id.

        workspace 是按目录聚合 session 的登记表, 不是权限边界 —— 可写根是会话自己的 cwd.
        """
        payload: dict[str, Any] = {"sessionId": self._session_id}
        if path is not None:
            payload["path"] = path
        value = await self._client.remote(_GHOSHELL_ATTACH_WORKSPACE, payload, timeout=30.0)
        return str(value.get("workspaceId") or "")

    async def fork_into(
        self,
        cwd: str,
        *,
        at_seq: int | None = None,
        agent_preset: str | None = None,
        inherit_policy: bool = True,
    ) -> ForkResult:
        """把这个会话 fork 到**另一个工作目录**去 —— dsh 自己的 fork 不肯做的那一步.

        ``session/fork`` 把 seed 拼得好好的, 然后把子会话的 cwd 硬写成源的 cwd; 而 sandbox 的
        可写根**就是**会话 cwd. 所以这一个字段就是"副本能在哪动手"的全部答案. 这里用同一批公开
        零件, 只是这个字段是选的, 不是抄的.

        ``at_seq`` 指定切点; 不给就切在最后一个完整 turn (和 dsh 同一条规则).
        ``inherit_policy`` 把父会话的权限以 ``source: 'delegation'`` 种进子会话 —— 只复制 override,
        父会话没切过就没话说.
        """
        payload: dict[str, Any] = {"sessionId": self._session_id, "cwd": cwd}
        if at_seq is not None:
            payload["atSeq"] = at_seq
        if agent_preset is not None:
            payload["agentPreset"] = agent_preset
        payload["inheritPolicy"] = inherit_policy
        value = await self._client.remote(_GHOSHELL_FORK_SESSION, payload, timeout=60.0)
        return ForkResult.model_validate(value)

    async def chat_off_record(
        self,
        messages: str | Sequence[list[ContentBlock]],
        *,
        anchor: DshSessionAnchor | None = None,
        llm: LlmConfigPatch | None = None,
        tools: list[dict[str, Any]] | None = None,
        readonly: bool | None = None,
        max_tokens: int | None = None,
        timeout: float = 120.0,
    ) -> ChatReply:
        """站在这个会话的上下文上问一句, 不留痕迹.

        前缀是 ``deriveMessages()`` —— 主路每轮组装请求用的是同一段代码, 所以它继承的是这个会话
        真正看到的东西 (system prompt 是历史里的一条 ``system/message``, 也在里面). 因此**不传
        system**: 另传一份会被适配器拼在历史前面, 前缀缓存直接作废.

        与 ``run()`` 的分工: run 是"让它成为对话的一部分" (写进日志, 推进 seq); 这个是"它没发生过"
        (不 append、不建 session、不落盘). 代价照样发生 —— 所以 ``usage`` 原样交回给调用方,
        因为账本只有一个入口 (日志), 而这条调用不会出现在任何日志里.

        ``messages`` 按顺序接在会话历史后面, 每条消息是一组内容块; 单独一个 ``str`` 是一条
        纯文本消息的语法糖. 处境说明、问题、以及它们之间的先后, 都由调用方在 Python 侧组装好
        —— 这个 verb 不认识 "reminder" 这种概念, 只负责把消息按给定顺序说出去.

        ``anchor`` 用 ``seq`` 或 ``turn`` 定位, seq 精确、优先; 只有 turn 时按该 turn 的
        ``turn/end`` 切片. 插件按日志切片、用 fork seed 造一个**未发布**的 session, 所以历史位置
        能问; 会话不在活表里时同样按存储日志重放. 越界的位置显式报错, 不会静默从错的位置回答.
        """
        # ``max_tokens`` is the one-field shorthand; anything else about the model goes in the
        # patch, which merges over the session's own header instead of restating it.
        # A dict is accepted as well as the model: a patch is a small thing to type inline, and
        # making the caller import a class to say "less thinking, please" buys nothing.
        patch = LlmConfigPatch.model_validate(llm) if isinstance(llm, dict) else (
            llm.model_copy() if llm is not None else LlmConfigPatch()
        )
        if max_tokens is not None:
            patch.maxTokens = max_tokens
        bodies = (
            [messages]
            if isinstance(messages, str)
            else [[block.model_dump(exclude_none=True) for block in body] for body in messages]
        )
        payload: dict[str, Any] = {"sessionId": self._session_id, "messages": bodies}
        if anchor is not None:
            coordinate: dict[str, int] = {}
            if anchor.seq is not None:
                coordinate["seq"] = anchor.seq
            if anchor.turn is not None:
                coordinate["turn"] = anchor.turn
            payload["anchor"] = coordinate
        if patch.model_dump(exclude_none=True):
            payload["llm"] = patch.model_dump(exclude_none=True)
        if tools:
            payload["tools"] = tools
        if readonly is not None:
            payload["readonly"] = readonly
        # A model call is not an ordinary RPC: the client's default read timeout is ten seconds,
        # which a slow answer turns into a timeout with nothing to show for it.
        value = await self._client.remote(_GHOSHELL_CHAT_OFF_RECORD, payload, timeout=timeout)
        return ChatReply.model_validate(value)

    async def archive_session(self, *, stop: bool = False) -> None:
        """把这个会话从 workspace 的活动集合里收走; 日志保留, 按 id 仍可读.

        ``stop`` 让组合进来的 provider 停止仍在跑的东西 —— 归档先写, provider 失败不会撤销它.
        它是 case 结束时的回收动作: 不归档, workspace 的 sessionIds 只增不减.
        """
        await self._client.remote(
            _GHOSHELL_ARCHIVE_SESSION, {"sessionId": self._session_id, "stop": stop}
        )

    async def fork(self, *, at_seq: int | None = None) -> sessions.SessionForkValue:
        params = sessions.SessionForkParams(sessionId=self._session_id, atSeq=at_seq)
        return await self._client.call("session/fork", params, sessions.SessionForkValue)

    async def rename(self, *, title: str) -> sessions.SessionRenameValue:
        params = sessions.SessionRenameParams(sessionId=self._session_id, title=title)
        return await self._client.call("session/rename", params, sessions.SessionRenameValue)

    async def attachment(self, *, attachment_id: str) -> sessions.SessionAttachmentValue:
        params = sessions.SessionAttachmentParams(sessionId=self._session_id, attachmentId=attachment_id)
        return await self._client.call("session/attachment", params, sessions.SessionAttachmentValue)

    # ---- 消费 ---- #

    async def _consume_loop(self) -> None:
        """线性消费队列: 逐帧处理, 空则阻塞等 Event, 连续 _YIELD_EVERY 帧后 sleep(0.0) 让出."""
        n = 0
        while not self._closed:
            if not self._queue:
                self._wakeup.clear()
                if not self._queue:
                    await self._wakeup.wait()
                continue
            item = self._queue.popleft()
            try:
                if item[0] == "host":
                    await self._handle_host_event(item[1], item[2])
                else:  # "event"
                    await self._dispatch_session_event(item[1])
            except Exception:
                self._logger.exception("dsh session %s frame handling failed", self._session_id)
            n += 1
            if n % _YIELD_EVERY == 0:
                await asyncio.sleep(0.0)

    async def _handle_host_event(self, event: str, args: list[Any]) -> None:
        """按 $events emit 事件名分派 host 级运行态. session 事件 (session/follow) 属后续增量."""
        if event == "api-session/status":
            # args = [sessionId, running]
            if len(args) >= 2:
                self._set_running(bool(args[1]))
        elif event == "api-session/added":
            summary = args[0] if args else None
            if isinstance(summary, dict):
                if summary.get("cwd") is not None:
                    self._cwd = summary.get("cwd")
                if summary.get("agentPreset") is not None:
                    self._agent_preset = summary.get("agentPreset")

    async def _dispatch_session_event(self, event: SessionEvent) -> None:
        """按事件名分派到 on_session_event* 注册的分派闭包 (阻塞消费, 逐 handler await).

        闭包内部已捕获 model_cls + callback, 完成 from_session_event 判别或原样透传.
        handler 异常隔离记录, 不影响后续 handler 与消费循环.
        精确名 handler 先派发, 再派发 WILDCARD_EVENT ("*") 的 catch-all — 全量观测消费
        与定向消费并存, 互不干扰.
        """
        for name in (event.meta.type, WILDCARD_EVENT):
            handlers = self._event_handlers.get(name)
            if not handlers:
                continue
            for handler in list(handlers):
                try:
                    await handler(event)
                except Exception:
                    self._logger.exception(
                        "dsh session %s %s event handler failed", self._session_id, event.meta.type
                    )

    def _set_running(self, running: bool) -> None:
        """翻转运行态镜像事件: running ⇄ idle 互斥 set/clear."""
        self._dsh_running = running
        if running:
            self._running_event.set()
            self._idle_event.clear()
        else:
            self._idle_event.set()
            self._running_event.clear()

    async def _on_assistant_message(self, event: AssistantMessageEvent) -> None:
        """内部治理回调 (on_session_event_model 注册): assistant/message usage 累进累计量."""
        if event.usage is not None:
            await self._accumulate_usage(event.usage)

    async def _accumulate_usage(self, usage: TokenUsage) -> None:
        """把一步的 usage 累进会话累计量 (纯记账; 对外消费经 on_session_event* 订阅)."""
        total = self._token_usage
        total.inputTokens += usage.inputTokens or 0
        total.outputTokens += usage.outputTokens or 0
        if usage.cacheReadTokens is not None:
            total.cacheReadTokens = (total.cacheReadTokens or 0) + usage.cacheReadTokens
        if usage.cacheWriteTokens is not None:
            total.cacheWriteTokens = (total.cacheWriteTokens or 0) + usage.cacheWriteTokens
        if usage.reasoningTokens is not None:
            total.reasoningTokens = (total.reasoningTokens or 0) + usage.reasoningTokens

    # ---- 对外状态面 (ego 消费) ---- #

    @property
    def running(self) -> bool:
        """dsh agent 当前运行态 — host/session-status 推帧实时更新, 非本对象生命周期态."""
        return self._dsh_running

    @property
    def token_usage(self) -> TokenUsage:
        """会话累计 token 用量 — assistant/message usage 累加 (纯记账, 实时可读)."""
        return self._token_usage

    async def instruction(self) -> str | None:
        """当前全量 instruction — 从 plugin 路由现场组装 (与 request/header.system 同源).

        plugin 侧经 ctx.systemPrompt.assemble + renderPrompt 产出与模型实际看到的完全一致的
        system prompt. 真实读接口: 任意时刻 session 在即可读, 不依赖 mux 帧或 history 冷锚.
        """
        result = await self._client.plugin_call(
            _DOLORES_SESSION_INSTRUCTION, {"sessionId": self._session_id}
        )
        instruction = result.get("instruction")
        return instruction if isinstance(instruction, str) else None

    async def surface_messages(self) -> list[Message]:
        """全量 surface 消息列表 — 模型可见投影 (user/assistant/tool-result, 尊重 compact replace).

        与 history() 的 log 全量事件不同: surface 只投影三种 surface-eligible 事件, 按模型可见序,
        空 content 的 assistant/message 被剔除. 从 plugin 路由 (deriveMessages) 读.
        """
        result = await self._client.plugin_call(
            _DOLORES_SESSION_SURFACE, {"sessionId": self._session_id}
        )
        raw = result.get("messages") or []
        return [Message.model_validate(m) for m in raw]

    async def model_selection(self, *, force: bool = False) -> sessions.ModelSelection:
        """当前选中的模型 (provider/model/reasoningEffort) — session/modelCatalog.default."""
        catalog = await self._catalog(force=force)
        return catalog.default

    async def routable(self, *, force: bool = False) -> bool:
        """当前默认 provider 是否可路由 — catalog.default.provider ∈ catalog.routableProviders.

        旧 session.models 的 ``routable`` 布尔意为「当前路由可服务」; modelCatalog 只给
        provider id 列表, 故按默认 provider 是否在列还原该语义.
        """
        catalog = await self._catalog(force=force)
        return catalog.default.provider in catalog.routableProviders

    async def _catalog(self, *, force: bool = False) -> sessions.ModelCatalog:
        if not force and self._model_catalog is not None:
            return self._model_catalog
        self._model_catalog = await self.models()
        return self._model_catalog

    async def wait_follow_snapshot(self, timeout: float = 5.0) -> bool:
        """等 follow 快照落地 — 会话常量的另一半.

        ``create_session()`` 只是接线; cursor / cwd / agentPreset 是随后到的快照帧. 想读这些
        常量就得等它, 否则读到的要么是"还没有", 要么是一次多余的 ``session/list`` 往返.
        """
        if self._snapshot_event.is_set():
            return True
        try:
            await asyncio.wait_for(self._snapshot_event.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return True

    async def cwd(self, *, force: bool = False) -> str | None:
        """会话工作目录 — follow 快照 header.cwd 或 host/session-added (创建后不变)."""
        if not force and self._cwd is not None:
            return self._cwd
        await self._session_summary()
        return self._cwd

    async def agent_preset(self, *, force: bool = False) -> str | None:
        """会话的 agentPreset (运行模式) — follow 快照 header.agentPreset, 创建时定."""
        if not force and self._agent_preset is not None:
            return self._agent_preset
        await self._session_summary()
        return self._agent_preset

    async def _session_summary(self) -> None:
        """拉 session/list 找本会话, 填充 cwd (agentPreset 已不在 SessionSummary 顶层)."""
        value = await self._client.call(
            "session/list", sessions.SessionListParams(), sessions.SessionListValue,
            args_key="_request",
        )
        for item in value.items:
            if item.sessionId == self._session_id:
                self._cwd = item.cwd
                return

    async def policy(self) -> SessionPolicy:
        """读这个会话的权限: 能在哪动手 (sandbox), 要不要人点头 (approval).

        两个旋钮是 dsh 的原语, 存在会话日志里 (durable, 重启靠 replay 回放), 而且都**不是**
        表面事件 —— 所以切权限不进 transcript, 也不动模型前缀. 这一点和改 tools 正好相反.
        """
        value = await self._client.remote(_GHOSHELL_SESSION_POLICY, {"sessionId": self._session_id})
        return SessionPolicy.model_validate(value)

    async def set_policy(
        self,
        *,
        sandbox: str | None = None,
        approval: str | None = None,
    ) -> SessionPolicy:
        """切这个会话的权限 —— 只在 ghost 能自己切的范围之内.

        ``sandbox`` 只接受 ``read-only`` / ``workspace-write``. ``danger-full-access`` 会被拒绝,
        而且那是**边界不是缺陷**: 完全权限是人授予 ghost 的, 不是 ghost 授予自己、副本或它派生
        的 agent 的. 拒绝时会明说这一条, 好让下一个读这段代码的人也不用再猜.

        返回切换**之后**重新读到的状态 —— 和 ``waitState`` 一样, 回执就是证据.
        """
        payload: dict[str, Any] = {"sessionId": self._session_id}
        if sandbox is not None:
            payload["sandbox"] = sandbox
        if approval is not None:
            payload["approval"] = approval
        value = await self._client.remote(_GHOSHELL_SET_SESSION_POLICY, payload)
        return SessionPolicy.model_validate(value)

    async def session_state(self) -> sessions.SessionState:
        """读一次内核的权威状态: 在不在跑、队列里还有没有东西.

        与 ``running`` 属性的分工: 那个是事件流缓存下来的"最后一次听说", 可能从来没听说;
        这个每次问插件, 插件直接读 ``agent.status`` / ``agent.inbox.hasPending`` —— 同一台机器,
        同一个时钟, 没有传输, 所以它回答的是"现在", 不是"我上次收到的是什么".
        """
        value = await self._client.remote(
            _GHOSHELL_SESSION_STATE, {"sessionId": self._session_id}
        )
        state = sessions.SessionState.model_validate({**value, "sessionId": self._session_id})
        self._dsh_running = state.running
        return state

    async def when_running(self, *, timeout: float = 300.0) -> sessions.SessionState:
        """阻塞到 agent 真的开始跑 —— 判定在插件侧, 这里只是等它的答复."""
        return await self._wait_state("running", timeout)

    async def when_idle(self, *, timeout: float = 300.0) -> sessions.SessionState:
        """阻塞到 agent 停下 **且** 队列空.

        两个条件缺一不可: 只等"不在跑", 会在还有排队输入时就被叫醒 —— 那正是它要开始的时候.
        判据由插件在进程内轮询内核真值给出, 不依赖事件流送没送到 (事件会漏, 内存字段不会).
        """
        return await self._wait_state("idle", timeout)

    async def _wait_state(self, condition: str, timeout: float) -> sessions.SessionState:
        value = await self._client.remote(
            _GHOSHELL_WAIT_STATE,
            {"sessionId": self._session_id, "condition": condition, "timeoutMs": int(timeout * 1000)},
            timeout=timeout + 10.0,  # 插件等 timeout, 这里再宽裕一点: 先到点的应该是插件
        )
        state = sessions.SessionState.model_validate({**value, "sessionId": self._session_id})
        self._dsh_running = state.running
        return state

    def on_session_event(
        self,
        event_type: str,
        callback: Callable[[SessionEvent], Awaitable[None]],
    ) -> Callable[[], None]:
        """注册会话级 session 事件回调 (原始信封), 返回解绑函数.

        按事件名字符串分派, 回调收原始 ``SessionEvent`` 信封 (不重建模型) — 适合治理 /
        日志 / 全量观测面. 强类型消费用 :meth:`on_session_event_model`. 与
        TopicService.subscribe 同思路: 注册的都归一到分派闭包 (EventDispatcher).

        传 ``WILDCARD_EVENT`` ("*") 作 event_type 注册 catch-all — 每个 session/event 帧
        都派发, 不挑事件名 (全量观测面).
        """
        async def _dispatch(event: SessionEvent) -> None:
            await callback(event)

        return self._register_event_handler(event_type, _dispatch)

    def on_session_event_model(
        self,
        model_cls: type[E],
        callback: Callable[[E], Awaitable[None]],
    ) -> Callable[[], None]:
        """注册会话级 session 事件回调 (强类型模型), 返回解绑函数.

        按 ``model_cls.event_type()`` 事件名分派; 回调收 ``model_cls.from_session_event(event)``
        重建的强类型模型实例. 与 TopicService.subscribe_model 同思路.

        阻塞消费: dispatch 在消费 task 内逐 handler await, 不做并发; handler 异常隔离记录,
        不影响其它 handler 与消费循环. 与 launcher 的 on_remote_emit/on_remote_waterfall
        同一注册-解绑模式.
        """
        async def _dispatch(event: SessionEvent) -> None:
            model = wire.model_from_event(model_cls, event)
            if model is not None:
                await callback(model)

        return self._register_event_handler(model_cls.event_type(), _dispatch)

    def _register_event_handler(
        self,
        event_type: str,
        dispatcher: EventDispatcher,
    ) -> Callable[[], None]:
        """把分派闭包挂到事件名下, 返回解绑函数. 解绑后空 set 即摘掉键."""
        handlers = self._event_handlers.setdefault(event_type, set())
        handlers.add(dispatcher)

        def _remove() -> None:
            handlers.discard(dispatcher)
            if not handlers:
                self._event_handlers.pop(event_type, None)

        return _remove
