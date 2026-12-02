"""
dsh 连接的协议层与进程层, 分两个类:

DshConnection — 基类, 连接层. 持有 dsh web 表面的传输与协议原语:
WS 下行 (`/api/remote.mux` 重连循环 + `$events` 逻辑流分派) + HTTP 上行 (call /
协议 facade DshClient) + 帧处理器注册 (on_remote_emit / on_remote_waterfall) +
session 接线 (attach_session). 不携带进程生命周期 — 不 spawn, 不 kill.

DshLauncher(DshConnection) — 子类, 进程层. 在连接层之上增加 dsh web-profile
子进程的持有与治理 (经 MOSS Subprocesses 契约构造注入, 控制反转): spawn /
exit / stdout+stderr 消费 / stop, 以及就绪等待 (push 式: ws 连上 → started).

传输选型: dsh web profile + `/api/remote.mux` WS 下行 (单条物理 WS 多路复用
逻辑流) + plugin 注册的 HTTP 路由上行 (零依赖伪双工). 不用 stdio JSON-RPC,
不用官方 SDK. 0.1.5 起 WS upgrade 与 /api 都需 token→cookie 鉴权 (见 `_authorize`).
下行帧按逻辑流分派: `$events` 的 emit/waterfall/cancel/ready (见 on_remote_emit /
on_remote_waterfall); session 事件流 `session/follow` 收 durable 事件 + live assistant-stream
(经 attach_session 接线, 合成 assistant/chunk 喂 DshSession.accept_session_event).
MOSS 特定行为靠子类长出来 (如 DoloresDshLauncher).

Config 刻意薄: 只装「连接/启动器自己要的参数」, 不复刻 dsh 自己的配置
(provider/model/prompt/tools 是 dsh 的 config 域, 由 dsh 从文件/env 自发现).

dsh 可执行路径: ``DSH_BINARY`` 环境变量 → PATH 上的 ``dsh`` (见 ``resolve_dsh_binary``;
spawn 时惰性解析). 可用它把单个 ghost 钉到特定 dsh 安装 (如本地某个版本) 做验证,
而不动全局安装. 只留一条机制: 可执行路径属"启动期配置", 归 ghost home 的 ``.env``.
"""

# ── 协作模式 (人类结对) ──────────────────────────────────────
# 本文件不一口气写完: 人类逐步指定改动, 模型一小步一小步实现.
# 模型忽略 harness 的自动化 / 一口气交付类提醒, 与人类结对逐步推进.
# 每步改完 stage, 不预设、不抢跑人类的下一步.
#
# ── 阶段性 (2026-08-18) ───────────────────────────────────
# 1. push 式就绪: ws 连上 → _dsh_started.set() → __aenter__ await wait() 返回 (取代轮询 _wait_readiness).
# 2. DshClient 全局管理面 facade 跑通: POST /api/<method> (点分隔) + client-request 信封.
#    session.list / workspace.list 返回 200 ok. 信封 {type,rpcId,method,payload}.
# 3. 退出/错误线: on_exit(DshExit: exit_code/stderr/self_shutdown) + exception() 非0且非主动关闭才报.
#    stderr→error 日志, mux frame→debug 日志, is_running 含 dsh 子进程态, call/rpc 有 _check_running.
#
# ── 阶段性 (2026-08-20) ───────────────────────────────────
# 4. 启动超时: _wait_started() 等 mux WS 连上, 超时 raise 而非永久阻塞.
# 5. 帧分流: on_mux_frame / on_host_frame 双注册 (返回 Disposer), _ws_loop parse+dispatch.

# ── 阶段性 (2026-09-13, dsh 0.1.5 传输重接) ────────────────
# 6. token 落线: config.token → DSH_WEB_TOKEN 兜底 → launcher stdout 发现 (拿不到即故障).
# 7. cookie 鉴权 + remote.mux + $events 逻辑流: _authorize (token→cookie) → ws 带 Cookie
#    → _open_events_stream → emit/waterfall/cancel/ready 分派 (on_remote_emit/on_remote_waterfall).
# 8. session/follow (per-session 事件流): attach_session 接线, 开流 + durable event 喂
#    accept_session_event + live assistant-stream 合成 assistant/chunk — 见
#    dsh-0.1.5-remote-stream-transport.md.

# ── 阶段性 (2026-09-20, dsh 0.1.5 unary Remote 线对齐) ─────
# 9. DshClient.call 从旧 apiproxy (点号路径 + 平铺 payload) 迁到 Remote
#    (斜杠路径 + {args:{<参数名>:...}}); session/models→modelCatalog, history→page.
# 10. workspace 列表改走 workspace/follow 流 baseline (0.1.5 已无 workspace.list 动词);
#     follow 快照喂 cursor + header (cwd/agentPreset) 给 session (page 的 throughSeq 来源).

# ── 阶段性 (2026-09-30, dsh 可执行路径可指定) ───────────────
# 11. DSH_BINARY 环境变量 → PATH 上的 `dsh` (resolve_dsh_binary), spawn 时惰性解析 + info 日志.
#     用于把单个 ghost 钉到特定 dsh 安装 (如本地 0.2.0) 做版本验证, 不动全局安装
#     (0.2.0 会把 session 从 v3 迁到 v4, 上游不承诺可降级).
#     注: 曾有 config.dsh.binary 字段 + env 两条机制, 已砍掉配置字段 —— 路径只从 .env 来.

# ── 修复 (2026-10-15, mux 入站上限) ────────────────────────
# 12. mux 入站不限: 库默认 1 MiB 打不过长会话重连的整份下发物 (越线即 1009 断链).
#     宿主侧工具 (CTML) 只走这条 mux —— 链路静默死 = CTML 静默死, 而 bash 照常.

# ── 已知问题 (随改随记, 最后一起删) ─────────────────────────
# 1. `_owns_sp` 手动 __aexit__ 与 exit stack 重复回收 subprocess manager (第二次 no-op, 待合).
# 2. __aenter__ except 块的清理被注释, 中途失败会漏孤儿进程 (启动超时使该路径可达, 需补).

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import websockets
from ghoshell_dsh.blueprint.models.llm import LlmProvider
from ghoshell_processes import (
    ManagedProcess,
    ProcessMeta,
    Subprocesses,
    SubprocessesImpl,
)
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

from . import wire
from .client import DshClient
from .session import DshSession
from .types.nouns import WorkspaceView
from .types.session_events import SessionEvent, SessionEventMeta
from .types.sessions import SessionSummary

__all__ = [
    "DshConnection",
    "DshConnectionConfig",
    "DshExit",
    "DshLauncher",
    "DshLauncherConfig",
    "resolve_dsh_binary",
]

# dsh web 鉴权 token 的环境变量兜底来源: 让无子进程的 DshConnection 也能独立起
# (launcher 拥有进程时从 stdout 发现, 见 DshLauncher._maybe_capture_token).
DSH_WEB_TOKEN_ENV = "DSH_WEB_TOKEN"

# dsh web 是否自动打开浏览器 (真值 → --no-open). 由 ghost home 的 .env 决定, 默认开.
DSH_WEB_NO_OPEN_ENV = "DSH_WEB_NO_OPEN"

# dsh 可执行的环境变量来源: 未设置时落到 PATH 上的 `dsh` (见 resolve_dsh_binary).
# 可用它把单个 ghost 钉到特定 dsh 安装 (如本地 0.2.0), 而不动全局安装.
DSH_BINARY_ENV = "DSH_BINARY"

# $events 下行帧处理器: emit 单向通知 (event_name, args 位置参数).
RemoteEmitHandler = Callable[[str, list[Any]], Awaitable[None] | None]
# waterfall 处理器: 收 (event_name, request), 返回 outcome dict
#   {"kind":"next"} | {"kind":"result","value":...} | {"kind":"rejected","error":{...}};
#   返回 None 等价 {"kind":"next"}.
RemoteWaterfallHandler = Callable[
    [str, dict[str, Any]],
    Awaitable[dict[str, Any] | None] | dict[str, Any] | None,
]
# 解绑函数: on_remote_emit / on_remote_waterfall 返回, 调用即注销对应 handler.
Disposer = Callable[[], None]


async def _wait_event(event: asyncio.Event, timeout: float | None) -> None:
    """Wait for a readiness event; a non-positive or absent timeout means wait forever."""
    if timeout is None or timeout <= 0:
        await event.wait()
    else:
        await asyncio.wait_for(event.wait(), timeout)


def _env_flag(name: str) -> bool:
    """读取布尔型环境变量 (1/true/yes/on, 大小写不敏感), 未设置或空串为 False."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def resolve_dsh_binary() -> str:
    """把 dsh 可执行解析成绝对路径: ``DSH_BINARY`` 环境变量 → PATH 上的 ``dsh``.

    只有一条来源链 (没有 config 字段): 可执行路径属启动期配置, 归 ghost home 的 ``.env``.
    纯函数, 不 spawn — 找不到时抛错并指明请求值及其来源, 让拼写错误当场暴露, 而不是等到
    spawn 得到一句无上下文的 ``FileNotFoundError``.
    """
    requested = os.environ.get(DSH_BINARY_ENV, "").strip()
    source = f"{DSH_BINARY_ENV} env"
    if not requested:
        requested, source = "dsh", "PATH default"
    resolved = shutil.which(requested)
    if resolved is None:
        raise RuntimeError(
            f"dsh executable not found: {requested!r} (from {source}); "
            f"set {DSH_BINARY_ENV} to an absolute executable path"
        )
    return resolved


@dataclass(frozen=True, slots=True)
class DshExit:
    """dsh 子进程退出信息 (冻结, 便于按需扩展)."""

    exit_code: int | None
    stderr: str
    self_shutdown: bool = False


class DshConnectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(default='127.0.0.1')
    port: int = Field(default=3083, description="web 端口; base_url/mux_url 由此派生.")
    connect_timeout: float = Field(default=10.0, description="连 WS / 单个 HTTP 请求的超时 (秒).")
    token: str | None = Field(
        default=None,
        description="dsh web 鉴权 token; None → 从 DSH_WEB_TOKEN 环境变量读一次.",
    )

    @property
    def mux_url(self) -> str:
        return f"ws://{self.host}:{self.port}/api/remote.mux"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class DshLauncherConfig(DshConnectionConfig):
    """拉起 dsh web profile 的参数面.

    Deliberately thin: 只装这个启动器 spawn 进程、连上 web 表面需要的参数.
    dsh 自己的配置 (provider/model/prompt/tools) 在 dsh 的文件/env 里由 dsh
    自发现, 这里不复刻. 可扩展靠"嵌套子配置 + 子类化", forbid 让拼写错当场失败.
    """

    home: Path | None = Field(default=None, description="DSH_HOME; None → 在 cwd 启动, 让 dsh 自发现 profile/config.")
    profile: str = Field(default="web", description="进程层 profile 选择, 不是 dsh 配置.")
    args: list[str] = Field(default_factory=list, description="启动器 flag 之后的 verbatim 参数.")
    plugin_patch: Path | None = Field(
        default=None,
        description="本代际插件的 patch 文件; 由 install() 放到 dsh home 后传入, 启动时以 --patch 叠加.",
    )
    plugin_patches: list[Path] = Field(
        default_factory=list,
        description=(
            "额外的 --patch 层, 按顺序叠加. 与 ``plugin_patch`` 并存而不是取代它: "
            "老配置只写前者照常启动, 新配置把多个 bundle 都放进这里, 启动时合并去重."
        ),
    )
    readiness_timeout: float = Field(default=30.0, description="等待就绪的时限 (秒).")
    shutdown_timeout: float = Field(default=5.0, description="拆除进程的时限 (秒).")


class DshConnection:
    """连接层: 持 dsh web 表面的传输与协议原语, 不带进程生命周期.

    职责 (协议原语形状, 不背业务逻辑):
    - outbound call: `call()` POST JSON 到 `{base}{path}` (MOSS→dsh).
    - 鉴权: `_authorize()` token→cookie, 注入 http client 与 DshClient; WS upgrade 带 Cookie.
    - inbound notify: `on_remote_emit` / `on_remote_waterfall` 双注册 (返回 Disposer),
      `_ws_loop` 下行重连 + `_dispatch_raw_frame` 按 `$events` 帧 type 分派.
    - session 接线: `attach_session()` 把 DshSession 的 accept_host_event 挂到 emit 流
      (follow=True), 并在当前 mux 上开一条 `session/follow` 逻辑流; 退出时 on_exit 解绑.
      follow=False 只造一个一次性把手 (会话级 RPC 用), 不开流、不登记.
    - host 级 workspace: `workspaces()` / `workspace_for_path()` 走 workspace/follow 流 baseline
      (0.1.5 起 workspace.list 动词已移除).

    生命周期只覆盖连接自身 (WS 循环 + HTTP client); 子进程的 spawn/治理/拆除
    属 DshLauncher. 连接层的 `_wait_started` / `_on_start_failed` 是空实现,
    由子类覆盖 — 基类单独可用时不依赖子进程, 也就没有"就绪等待/失败清理"。
    """

    def __init__(
            self,
            config: DshConnectionConfig,
            logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._token: str | None = config.token or os.environ.get(DSH_WEB_TOKEN_ENV) or None
        # prepare http client
        self._http_client = httpx.AsyncClient(timeout=self.config.connect_timeout)
        self._emit_handlers: list[RemoteEmitHandler] = []
        self._waterfall_handlers: list[RemoteWaterfallHandler] = []
        self._workspaces: dict[str, WorkspaceView] = {}
        # Registry-global archive set, mirrored from the same follow stream. A caller reads it to
        # tell "the session is idle" from "the session can never come back": following or
        # prompting an archived session still loads it, but the pre-step gate then rejects every
        # turn. Guessing from absence would make the first failure arrive as a rejected turn.
        self._archived_sessions: set[str] = set()
        # $events 逻辑流状态: clientId (waterfall 回话凭据) + 鉴权 cookie.
        self._remote_client_id: str | None = None
        self._cookies: dict[str, str] = {}
        self._cookie_header: str | None = None
        self._events_stream_id = "moss-events"
        # workspace/follow 流: baseline 载 workspace 列表 (0.1.5 起无 workspace.list 动词).
        self._workspace_stream_id = "moss-workspaces"
        self._workspace_baseline_event = asyncio.Event()
        # 每次变更的 pending 等票: 变更的 HTTP 回执只说明"被接受", 状态是 follow 帧落地的.
        # 调用方若紧接着要用这份状态 (创建后立刻 open), 就必须等帧, 而不是睡一会儿再赌.
        self._workspace_waiters: list[tuple[Callable[[str], bool], asyncio.Future[None]]] = []
        # session/follow 流状态: 每个 session 一条逻辑流, 收 durable 事件 + live assistant-stream.
        self._ws: Any | None = None  # 当前 mux WS (重连循环持有); 新 session 直接在已连 WS 上开流.
        self._follow_sessions: dict[str, DshSession] = {}
        self._stream_to_session: dict[str, str] = {}  # streamId → sessionId (dispatch 用).
        self._follow_turn_step: dict[str, tuple[int, int]] = {}  # sessionId → (turn, step), 供 chunk 帧补帧.
        # 已经在**当前连接**上开过的流: streamId → 那条 ws. 换连接后老记录自然失效 (宿主随旧
        # socket 一起停掉了全部流), 所以按 ws 身份判定, 断开时整体清空.
        # 宿主对同一连接上重复的 streamId 不是拒绝这一帧, 而是关掉整条 mux (1008) ——
        # 「一个 streamId 只发一次 open」必须在这里保证, 不能指望调用方记得.
        self._open_streams: dict[str, Any] = {}
        # session 关了再开时换一个 streamId: 老 id 在宿主侧可能还没被回收, 复用就是又一次
        # duplicate open. 生成号只增不减, 单个 session 的重开次数是它的大小.
        self._follow_generation: dict[str, int] = {}
        # fire-and-forget 协程的引用集: 不持有的话任务可能在跑完前被 GC 掉.
        self._background_tasks: set[asyncio.Task] = set()
        self._logger: logging.Logger = logger or logging.getLogger(__name__)
        self.client = DshClient(self.config.base_url, self._logger, timeout=self.config.connect_timeout)
        self._aexit_stack = AsyncExitStack()
        self._dsh_started = asyncio.Event()
        self._connect_attempts = 0
        # 标记 dsh 是否已经运行.

        self._started = False
        self._stopped = False
        self._log_prefix: str = "[DSHConnection] "

    @property
    def config(self) -> DshConnectionConfig:
        return self._config

    def token(self) -> str | None:
        """当前 dsh web 鉴权 token (config → DSH_WEB_TOKEN 兜底).

        子类 (DshLauncher) 可覆盖为运行时从 dsh stdout 发现的值。
        """
        return self._token

    # ---- 运行状态 ---- #

    def is_running(self) -> bool:
        return self._started and not self._stopped

    def _check_running(self) -> None:
        if not self.is_running():
            # True for both layers: the launcher's process may be gone, or a bare connection's
            # mux may never have come up. Naming the launcher only would be a lie here.
            raise RuntimeError(f"dsh connection not running ({self.config.base_url})")

    # ---- 生命周期 ---- #

    @contextlib.asynccontextmanager
    async def _ws_loop_ctx(self):
        task = asyncio.create_task(self._ws_loop())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _ws_loop(self) -> None:
        """mux WS 下行重连循环: 连上后 parse+dispatch 帧, 断开则重连."""
        while self.is_running():
            try:
                await self._authorize()
                headers = {"Cookie": self._cookie_header} if self._cookie_header else None
                async with websockets.connect(
                        self.config.mux_url,
                        additional_headers=headers,
                        # 入站不限: 库默认 1 MiB 会被长会话的整份重下发打穿 (1009). 见 #11.
                        max_size=None,
                ) as ws:
                    self._ws = ws
                    self._connect_attempts = 0
                    self._dsh_started.set()
                    self._logger.info("%smux connected", self._log_prefix)
                    await self._open_events_stream(ws)
                    await self._open_workspace_stream(ws)
                    # 重连后重开所有 session/follow 逻辑流 (snapshot 会重新下发, live 事件续上).
                    for session_id in list(self._follow_sessions):
                        await self._open_follow_stream(ws, session_id)
                    try:
                        async for raw in ws:
                            await self._dispatch_raw_frame(raw)
                    finally:
                        self._ws = None
                        # 断开时宿主已停掉这条连接上的全部流; 新连接上每个 streamId 都要重开.
                        self._open_streams.clear()
            except asyncio.CancelledError:
                raise
            except ConnectionRefusedError as exc:
                self._log_connect_retry("mux TCP refused (dsh not up)", exc)
            except websockets.exceptions.InvalidHandshake as exc:
                self._log_connect_retry("mux handshake failed (mux not ready)", exc)
            except websockets.exceptions.ConnectionClosed as exc:
                self._logger.warning("mux connection closed: %s", exc)
            self._connect_attempts += 1
            await asyncio.sleep(1.0)

    def _log_connect_retry(self, what: str, detail: object) -> None:
        """Report a failed mux attempt at the level it deserves.

        Before the first successful connection, a refused socket is the ordinary startup
        race — the server has not bound yet, and the reconnect loop is the mechanism that
        handles it. Calling that WARNING reads as a fault and buries the real one. After a
        connection has worked, the same failure means the connection *broke*, which is news.
        """
        if self._dsh_started.is_set():
            self._logger.warning("%s: %s", what, detail)
        elif self._connect_attempts <= 1:
            self._logger.info("%s — retrying until dsh is up: %s", what, detail)
        else:
            self._logger.debug("%s — retrying: %s", what, detail)

    async def _authorize(self) -> None:
        """token → cookie 交换, 注入 http client 与 DshClient (后续 /api 调用需鉴权).

        幂等: 已持有 cookie 即返回. token 尚未就绪 (launcher 正在等 stdout) 时跳过,
        由 WS 重连循环下一轮重试。
        """
        if self._cookies:
            return
        token = self.token()
        if token is None:
            return
        try:
            resp = await self._http_client.get(
                f"{self.config.base_url}/?token={token}", follow_redirects=False,
            )
        except Exception as exc:
            self._log_connect_retry("web auth exchange failed", exc)
            return
        self._cookies = dict(self._http_client.cookies.items())
        if not self._cookies:
            self._log_connect_retry(
                "web auth exchange produced no cookie", f"status {resp.status_code} — wrong token?"
            )
            return
        self._cookie_header = "; ".join(f"{k}={v}" for k, v in self._cookies.items())
        self.client.set_cookies(self._cookies)
        self._logger.info("%sweb auth cookie acquired", self._log_prefix)

    async def _open_stream(self, ws: Any, stream_id: str, endpoint: str, args: dict[str, Any]) -> None:
        """在一条连接上开一条逻辑流 —— 同一连接上同一个 streamId 只发一次.

        去重不是优化而是正确性: 宿主的 ``openStream`` 见到重复 id 会抛错, 而那个错误是在
        整条 socket 的接收循环里抛的 —— 它关掉的是**整个 mux**, 不是这一条流. 于是一个局部
        功能的重复开流, 会把宿主的全局传输一起带走 (2026-11-12 的 1008).
        """
        if self._open_streams.get(stream_id) is ws:
            return
        self._open_streams[stream_id] = ws
        try:
            await ws.send(json.dumps({
                "type": "open",
                "streamId": stream_id,
                "endpoint": endpoint,
                "payload": {"args": args},
            }))
        except Exception:
            # 发送失败 = 这条连接已经不能用了; 清掉标记, 让重连后的新 ws 能重新开.
            self._open_streams.pop(stream_id, None)
            raise

    async def _cancel_stream(self, ws: Any, stream_id: str) -> None:
        """让宿主回收一条逻辑流 (宿主对未知 streamId 的帧静默丢弃, 所以可以放心发)."""
        try:
            await ws.send(json.dumps({"type": "cancel", "streamId": stream_id}))
        except Exception as exc:
            self._logger.debug("%scancel stream %s failed: %s", self._log_prefix, stream_id, exc)
        finally:
            if self._open_streams.get(stream_id) is ws:
                self._open_streams.pop(stream_id, None)

    async def _open_events_stream(self, ws: Any) -> None:
        """在已连上的 mux 上开 `$events` 逻辑流 (应用级转发事件)."""
        await self._open_stream(ws, self._events_stream_id, "$events", {})

    async def _open_workspace_stream(self, ws: Any) -> None:
        """在已连 mux 上开 `workspace/follow` 逻辑流 (baseline 载 workspace 列表)."""
        await self._open_stream(ws, self._workspace_stream_id, "workspace/follow", {})

    def _follow_stream_id(self, session_id: str) -> str:
        generation = self._follow_generation.get(session_id, 0)
        if generation == 0:
            return f"moss-follow-{session_id}"
        return f"moss-follow-{session_id}-{generation}"

    async def _open_follow_stream(self, ws: Any, session_id: str) -> None:
        """在已连 mux 上开 `session/follow` 逻辑流 (durable 事件 + live assistant-stream).

        0.1.5 follow 是 stream 型 Remote, 方法签名 ``follow(request, signal)`` — 命名 args 只有
        一个 ``request`` 字段 (整份 SessionFollowRequest), 而非把 address/assistantStream 摊平.
        assistantStream 必须为 true 才有逐 token 实时流.
        """
        stream_id = self._follow_stream_id(session_id)
        self._stream_to_session[stream_id] = session_id
        await self._open_stream(ws, stream_id, "session/follow", {
            "request": {"address": {"kind": "session", "sessionId": session_id}, "assistantStream": True},
        })

    async def _dispatch_raw_frame(self, raw: str) -> None:
        """解析 mux 下行帧 (`item`/`error`/`end`), 按 streamId 分派 `item.value`.

        `$events` 流 → `_dispatch_remote_event`; `session/follow` 流 → `_dispatch_follow_frame`.
        单帧解析失败只记日志、不断流 — 任何畸形帧都不该静默杀死整条 mux 链路。
        """
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return
        t = msg.get("type")
        if t == "item":
            stream_id = msg.get("streamId", "")
            value = msg.get("value")
            if stream_id == self._events_stream_id:
                await self._dispatch_remote_event(value)
            elif stream_id == self._workspace_stream_id:
                self._dispatch_workspace_frame(value)
            elif stream_id in self._stream_to_session:
                await self._dispatch_follow_frame(self._stream_to_session[stream_id], value)
            # 未知 streamId 静默忽略.
        elif t == "error":
            self._logger.warning("%smux stream error: %s", self._log_prefix, msg.get("error"))
        elif t == "end":
            self._logger.debug("%smux stream ended: %s", self._log_prefix, msg.get("streamId"))
        # 其余帧类型静默忽略.

    async def _dispatch_remote_event(self, value: Any) -> None:
        """按 $events 下行帧 type 分派: ready(存 clientId) / emit / waterfall(回话) / cancel."""
        if not isinstance(value, dict):
            return
        t = value.get("type")
        if t == "ready":
            self._remote_client_id = value.get("clientId")
            self._logger.info("%s$events ready (clientId bound)", self._log_prefix)
            return
        if t == "emit":
            event = value.get("event", "")
            args = list(value.get("args") or [])
            for handler in list(self._emit_handlers):
                try:
                    result = handler(event, args)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:
                    self._logger.exception("remote emit handler failed: %s", event)
            return
        if t == "waterfall":
            await self._dispatch_waterfall(value)
            return
        if t == "cancel":
            # 取消 pending waterfall — 当前不跟踪 pending 号, 仅日志.
            self._logger.debug("%s$events cancel: %s", self._log_prefix, value.get("eventId"))
            return

    async def _dispatch_waterfall(self, value: dict[str, Any]) -> None:
        """把一个 waterfall 交给注册 handler, 把 outcome 经 $events/result 回话."""
        event = value.get("event", "")
        event_id = value.get("eventId", "")
        request = dict(value.get("request") or {})
        outcome: dict[str, Any] = {"kind": "next"}
        for handler in list(self._waterfall_handlers):
            try:
                result = handler(event, request)
                if asyncio.iscoroutine(result):
                    result = await result
                if result is not None:
                    outcome = result
            except Exception:
                self._logger.exception("remote waterfall handler failed: %s", event)
        await self._send_event_result(event_id, outcome)

    async def _send_event_result(self, event_id: str, outcome: dict[str, Any]) -> None:
        """经 `$events/result` RPC 回一个 waterfall 结果 (client-request 信封)."""
        client_id = self._remote_client_id
        if client_id is None:
            self._logger.warning("%scannot answer waterfall %s: no clientId yet", self._log_prefix, event_id)
            return
        payload = {"args": {"clientId": client_id, "eventId": event_id, "outcome": outcome}}
        try:
            await self.client.rpc("$events/result", payload)
        except Exception:
            self._logger.exception("$events/result failed: %s", event_id)

    def _dispatch_workspace_frame(self, value: Any) -> None:
        """分派 `workspace/follow` 帧: baseline 重建镜像, upsert / remove / archived 增量维护.

        增量帧以前被丢掉, 于是这份镜像永远停在开机那一刻 —— 一次 `workspace/create` 之后,
        调用方看见的还是旧列表, 而且是静默的. 现在镜像跟着流走, 每个变更都唤醒等它的调用.

        archived 帧是同一份状态的另一半: 哪些 session 已经被人从活跃集合里收走. 它不是
        排序信息 —— 一个 case 判断"载体还能不能回来"要靠它, 所以必须真正持有.
        """
        if not isinstance(value, dict):
            return
        kind = value.get("type")
        if kind == "baseline":
            payload = value.get("value")
            items = (payload or {}).get("items") if isinstance(payload, dict) else None
            self._workspaces = {}
            for item in items or []:
                if isinstance(item, dict):
                    view = WorkspaceView.model_validate(item)
                    self._workspaces[view.workspaceId] = view
            self._archived_sessions = {
                str(item)
                for item in (payload or {}).get("archivedSessionIds") or []
                if isinstance(item, str)
            }
            self._workspace_baseline_event.set()
            self._resolve_workspace_waiters(None)
            return
        if kind == "upsert":
            item = value.get("workspace")
            if isinstance(item, dict):
                view = WorkspaceView.model_validate(item)
                self._workspaces[view.workspaceId] = view
                self._resolve_workspace_waiters(view.workspaceId)
            return
        if kind == "remove":
            workspace_id = str(value.get("workspaceId") or "")
            if workspace_id:
                self._workspaces.pop(workspace_id, None)
                self._resolve_workspace_waiters(workspace_id)
            return
        if kind == "archived":
            ids = value.get("archivedSessionIds")
            if isinstance(ids, list):
                self._archived_sessions = {str(item) for item in ids}
            return
        # `order` / `pinned` 是排序信息; 这份镜像目前不持有它们.

    def _resolve_workspace_waiters(self, workspace_id: str | None) -> None:
        """唤醒等这张等票的调用; ``None`` 表示整份镜像变了."""
        if not self._workspace_waiters:
            return
        remaining: list[tuple[Callable[[str], bool], asyncio.Future[None]]] = []
        for predicate, future in self._workspace_waiters:
            if future.done():
                continue
            if workspace_id is None or predicate(workspace_id):
                future.set_result(None)
            else:
                remaining.append((predicate, future))
        self._workspace_waiters = remaining

    async def _dispatch_follow_frame(self, session_id: str, value: Any) -> None:
        """分派 `session/follow` 下行帧: snapshot / event / assistant-stream."""
        session = self._follow_sessions.get(session_id)
        if session is None or not isinstance(value, dict):
            return
        t = value.get("type")
        if t == "snapshot":
            # snapshot 是历史 message-aligned 页 + header. 历史 records 不逐条喂 (live 流程只关心
            # cursor 之后的事件), 但 cursor (page 的 throughSeq) 与 header.cwd/agentPreset 是会话
            # 常量, 喂给 session 冷镜.
            session.accept_follow_snapshot(value.get("header"), int(value.get("cursor") or 0))
            return
        if t == "event":
            event = wire.event_from_dict(value.get("event") or {})
            session.accept_session_event(event)
            return
        if t == "assistant-stream":
            self._feed_assistant_stream(session_id, session, value.get("frame"))
            return

    def _feed_assistant_stream(self, session_id: str, session: DshSession, frame: Any) -> None:
        """把 live assistant-stream 帧合成 durable 形状的 assistant/chunk 事件喂给 session.

        start 帧记 turn/step; chunk 帧用 chunk 载荷 (raw StreamChunk, 如 {type:'text-delta',text})
        合成 assistant/chunk 事件 — Dolores 的 _get_text_chunk 读 assistant/chunk, 逐 token 实时流
        由此接上. end 是终止标记, 不喂.

        未实装 (调研结论 2026-09-19, 对齐 dsh 0.1.5-rc.2): live 帧带单调递增 `revision`,
        dsh 官方客户端以 snapshot 的 `assistantStream.revision` 为基线要求逐帧 +1, 跳号即判
        carrier 故障并重连。我们不校验 —— 丢帧时不会察觉, 只会少喂几个 token。
        """
        if not isinstance(frame, dict):
            return
        ft = frame.get("type")
        if ft == "start":
            self._follow_turn_step[session_id] = (int(frame.get("turn") or 0), int(frame.get("step") or 0))
            return
        if ft == "chunk":
            turn, step = self._follow_turn_step.get(session_id, (0, 0))
            event = SessionEvent(
                meta=SessionEventMeta(type="assistant/chunk", time=int(frame.get("time") or 0)),
                data={"turn": turn, "step": step, "chunk": frame.get("chunk")},
            )
            session.accept_session_event(event)
            return
        # "end" 终止标记: 无内容可喂.

    async def _enter_async_context(self, stack: AsyncExitStack) -> None:
        await stack.enter_async_context(self._ws_loop_ctx())

    async def _wait_started(self) -> None:
        """Wait until this connection is actually usable — mux up, auth cookie held.

        The base class owns a transport, not a process, so the clock is `connect_timeout`:
        the dsh is somebody else's, and either it is there or the token is wrong. Waiting
        here (rather than letting the first `/api` call discover it) is the difference
        between "attached" and "attached, and the cookie exchange has not happened yet" —
        the latter answers 401 on the very first verb.

        A subclass that spawns its own process (DshLauncher) overrides this with its own
        readiness clock; the condition being waited for is the same one.
        """
        try:
            await asyncio.wait_for(self._dsh_started.wait(), self.config.connect_timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"no mux connection to {self.config.base_url} within "
                f"{self.config.connect_timeout}s — is that dsh running, and is the token right?"
            ) from None

    async def _on_start_failed(self) -> None:
        """Unwind what the failed start had already opened — no half-alive connection left.

        Called from `__aenter__`'s except branch, so it must tolerate a stack that was only
        partly populated. Closing is idempotent, and `__aexit__` is a no-op once `_stopped`.
        """
        await self.__aexit__(None, None, None)

    @classmethod
    def install(
            cls,
            *,
            home: str | Path,
            profile: str = "web",
            binary: str | Path | None = None,
            init: bool = False,
    ) -> Path:
        """把本代际的插件装进某个 dsh home, 返回它的 patch 路径.

        `init=False`(默认) 只放插件, 不动这台 home 的其它东西; `init=True` 先让 dsh 把
        home 和 profile 建出来(`--dump-config` 即可, 不启动), 再放插件. `binary` 给了就顺带
        用 `--dump-config` 证明 dsh 认这条补丁层.
        """
        from .install import install_plugin

        return install_plugin(home=home, profile=profile, binary=binary, init=init)

    @classmethod
    def at(
            cls,
            home: str | Path,
            *,
            profile: str = "web",
            binary: str | Path | None = None,
            install: bool = True,
            **config_kwargs: Any,
    ) -> Self:
        """给一个目录, 交出配好的 launcher: home / profile / 插件 patch 一次定好.

        这是"从指定目录启动"的入口 —— 调用方只需要知道目录, 不需要知道插件放哪、patch 叫什么.
        `install=False` 时只认已有的安装.
        """
        from .install import installed_patch

        home_path = Path(home)
        patch = installed_patch(home_path)
        if install and not patch.is_file():
            patch = cls.install(home=home_path, profile=profile, binary=binary)
        return cls(
            DshLauncherConfig(
                home=home_path,
                profile=profile,
                plugin_patch=patch if patch.is_file() else None,
                **config_kwargs,
            )
        )

    async def __aenter__(self) -> Self:
        if self._started:
            return self
        try:
            self._started = True
            # 启动 aexit stack.
            await self._aexit_stack.__aenter__()
            await self._enter_async_context(self._aexit_stack)
            await self._wait_started()
            # 连接自己也得能独立用: 基类的 `_wait_started` 是空实现, 没人替它做鉴权,
            # 于是裸连接上的每个 /api 调用都会被拒. `_authorize` 自身幂等, 且 token 未就绪
            # (launcher 还在等 stdout) 时直接返回、由 WS 重连循环补 —— 所以在这里调用是安全的.
            await self._authorize()
        except BaseException:
            # 启动失败: 手动关掉已 spawn 的 subprocess (句柄在 _wait_started 之前已拿到),
            # 并把这个对象标记为已停止 —— 否则下一次 is_running() 会说它活着.
            await self._on_start_failed()
            self._stopped = True
            raise
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._stopped:
            return
        self._stopped = True
        # 退出所有的栈.
        await self._aexit_stack.__aexit__(exc_type, exc_val, exc_tb)

        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
        await self.client.close()

    # ---- 协议原语 ---- #

    async def call(
            self,
            path: str,
            payload: dict[str, Any] | None = None,
            *,
            timeout: float | None = None,
    ) -> dict[str, Any]:
        """outbound 请求 (MOSS→dsh): POST JSON 到 `{base}{path}`, 返回解析后的响应 dict."""
        self._check_running()
        if self._http_client is None:
            raise RuntimeError("DshLauncher not started")
        resp = await self._http_client.post(
            f"{self.config.base_url}{path}",
            json=payload or {},
            timeout=timeout if timeout is not None else self.config.connect_timeout,
        )
        if resp.is_error:
            try:
                detail = resp.json().get("error", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"dsh RPC {path} failed ({resp.status_code}): {detail}")
        return resp.json()

    def on_remote_emit(self, handler: RemoteEmitHandler) -> Disposer:
        """注册 $events emit 下行处理器 (单向应用事件), 返回解绑函数."""
        self._emit_handlers.append(handler)

        def _remove() -> None:
            self._emit_handlers.remove(handler)

        return _remove

    def on_remote_waterfall(self, handler: RemoteWaterfallHandler) -> Disposer:
        """注册 $events waterfall 下行处理器 (需回话事件), 返回解绑函数."""
        self._waterfall_handlers.append(handler)

        def _remove() -> None:
            self._waterfall_handlers.remove(handler)

        return _remove

    async def llm_providers(self) -> list[LlmProvider]:
        """模型资源面: 这个 dsh 现在到底能跟谁说话 (live) 以及知道谁存在 (declared)."""
        value = await self.client.remote("ghoshell/llmProviders", None)
        return [LlmProvider.model_validate(item) for item in value.get("providers") or []]

    async def workspaces(self) -> list[WorkspaceView]:
        """host 级 workspace 列表 — workspace/follow 流维护的实时镜像.

        baseline 随 WS 连接后下发; 首次调用若尚未到达则等待 (不主动重开流). 此后 upsert /
        remove 帧持续更新这份镜像, 所以它不会因为一次变更就停在开机时的样子.
        """
        if not self._workspace_baseline_event.is_set():
            await asyncio.wait_for(self._workspace_baseline_event.wait(), self.config.connect_timeout)
        return list(self._workspaces.values())

    async def archived_session_ids(self) -> set[str]:
        """registry 的归档集合 — 与 workspace 列表同一条流, 同一份等待语义.

        归档不是"日志没了": 日志仍在, ``chat_off_record`` 照样读得到. 它说的是"这个 session
        已经从活跃集合里被收走, 不能再跑 turn". 所以调用方要在**启动载体之前**读它, 不要等
        第一轮被 pre-step gate 拒绝.
        """
        if not self._workspace_baseline_event.is_set():
            await asyncio.wait_for(self._workspace_baseline_event.wait(), self.config.connect_timeout)
        return set(self._archived_sessions)

    async def session_archived(self, session_id: str) -> bool:
        """One session's archive bit — the question a carrier restart actually asks."""
        return session_id in await self.archived_session_ids()

    async def archive_session(self, session_id: str, *, stop: bool = True) -> None:
        """Archive one session by id — no handle, no follow stream: collection is not driving.

        A finished case may be idle when it is resolved; there is no carrier to retire, but the
        session its last step names still holds a seat in the workspace. This is the verb that
        gives the seat back without waking anything.

        The accepted receipt updates the mirror immediately: the follow frame is the confirmation,
        but a caller that resolves and then asks "is it archived?" must not read a stale "no".
        """
        await self.client.remote(
            "ghoshell/archiveSession", {"sessionId": session_id, "stop": stop}
        )
        self._archived_sessions.add(session_id)

    async def list_sessions(self) -> list[SessionSummary]:
        """Every session this dsh holds — id, title, activity time, running.

        ``session/list`` is a typert route: its request rides under ``_request``. The host
        returns the list ordered by ``updatedAt`` descending; re-sorting here would hide that
        contract, so the order is passed through untouched.

        A title is a projection value (``projections.values.title``), not a top-level field —
        a session that was never renamed simply has no title.
        """
        value = await self.client.typert("session/list", {})
        return [SessionSummary.model_validate(item) for item in value.get("items") or []]

    async def rename_session(self, session_id: str, title: str) -> None:
        """Set one session's title by id — no handle, no attach stream.

        Renaming is a pure roster edit: it loads the session's title projection, not the
        conversation. That is why closing old sessions can afford to rename a bounded K of
        them and archive the rest as-is (see the ghost's boot rule).
        """
        await self.client.typert(
            "session/rename", {"sessionId": session_id, "title": title}, args_key="request"
        )

    async def wait_workspace(
        self,
        workspace_id: str,
        *,
        timeout: float = 5.0,
        predicate: Callable[[WorkspaceView], bool] | None = None,
    ) -> WorkspaceView | None:
        """等 follow 流把这个 workspace 送到 — 变更的"另一半", per-call 的 pending 回调.

        一次变更的 HTTP 回执只说明**被接受**, 状态是 follow 帧落地的. 调用方若紧接着要用这份
        状态 (创建后立刻 open), 就必须等帧, 而不是睡一会儿再赌. 这里登记一张等票, 帧到了唤醒.

        超时返回 ``None`` —— 帧没来不等于变更失败, 由调用方决定用回执兜底还是报错.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            current = self._workspaces.get(workspace_id)
            if current is not None and (predicate is None or predicate(current)):
                return current
            remaining = deadline - loop.time()
            if remaining <= 0:
                return None
            future: asyncio.Future[None] = loop.create_future()
            entry = (lambda wid: wid == workspace_id, future)
            self._workspace_waiters.append(entry)
            try:
                await asyncio.wait_for(future, remaining)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                return None
            finally:
                if entry in self._workspace_waiters:
                    self._workspace_waiters.remove(entry)

    async def create_workspace(
        self, path: str, *, wait: float = 5.0
    ) -> tuple[WorkspaceView, bool]:
        """注册一个 workspace 目录; 回 (视图, 是否新建).

        回执带着完整的 ``WorkspaceView`` —— 它是"建了什么"的权威答案, 不需要回头查一次可能
        还没更新的列表. 之后仍等一帧让镜像对齐; 帧没来就用回执兜底, 因为事实已经成立.
        """
        value = await self.client.remote("workspace/create", {"path": path})
        payload = value if isinstance(value, dict) else {}
        view = _workspace_from(payload.get("workspace"))
        created = bool(payload.get("created"))
        if await self.wait_workspace(view.workspaceId, timeout=wait) is None:
            self._workspaces[view.workspaceId] = view
        return view, created

    async def rename_workspace(
        self, workspace_id: str, title: str, *, wait: float = 5.0
    ) -> WorkspaceView:
        """给 workspace 换标题; 回新的视图 (同样以流为准, 回执兜底)."""
        value = await self.client.remote(
            "workspace/rename", {"workspaceId": workspace_id, "title": title}
        )
        payload = value if isinstance(value, dict) else {}
        view = _workspace_from(payload.get("workspace"))
        landed = await self.wait_workspace(
            view.workspaceId, timeout=wait, predicate=lambda item: item.title == title
        )
        if landed is None:
            self._workspaces[view.workspaceId] = view
        return view

    async def page_exec(self, code: str, *, timeout: float = 5.0) -> Any:
        """Run one piece of code in the dsh page's own client context and return its JSON answer.

        This is *not* a screenshot and not a DOM scrape: the page is a cordis context, so
        ``ctx.get('layout')`` is the live service and the call drives dsh's own layout / focus API.
        ``code`` is the body of one async function receiving ``ctx``; it must return something JSON
        can carry, because that is the only thing that comes back.

        The bridge is a transport, so this method adds no policy: whoever exposes it decides who may
        send code. A page that is not attached fails the call rather than queueing into a void.
        """
        try:
            outcome = await self.client.post(
                "/ghoshell/bridge/exec",
                {"code": code, "timeoutMs": int(timeout * 1000)},
                timeout=timeout + 10.0,
            )
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"dsh page bridge refused the call: {exc.response.text[:300]}") from None
        if not isinstance(outcome, dict) or not outcome.get("ok"):
            error = outcome.get("error") if isinstance(outcome, dict) else None
            raise RuntimeError(f"dsh page could not run the code: {error or outcome!r}")
        return outcome.get("value")

    async def page_attached(self, *, timeout: float = 5.0) -> bool:
        """Whether a page is polling right now — the bridge has no other liveness signal."""
        outcome = await self.client.post("/ghoshell/bridge/status", {}, timeout=timeout)
        return bool(isinstance(outcome, dict) and outcome.get("attached"))

    async def workspace_for_path(self, path: str) -> WorkspaceView | None:
        """按 canonical path 解析 workspace (与 session.cwd 匹配)."""
        for workspace in await self.workspaces():
            if workspace.path == path:
                return workspace
        return None

    def attach_session(
            self,
            session_id: str,
            logger: logging.Logger | None = None,
            *,
            follow: bool = True,
    ) -> DshSession:
        """创建并接线一个 session facade.

        ``follow=True`` (默认) 是**长期持有**的会话: 挂 $events (host 运行态), 并在当前 mux 上开
        `session/follow` 流 (durable session 事件 + live assistant-stream), 关掉时解绑断链;
        重连时由 `_ws_loop` 重开. 一个 session 同时只允许一个 follow owner —— 第二条 follow
        会重复同一个 streamId, 宿主判违规并关掉整条 mux (1008), 所以这里直接报错, 不做第二次接线.

        ``follow=False`` 是**一次性把手**: 不订阅 $events、不开流、不在连接上登记任何东西.
        它只提供 session 级 RPC (``chat_off_record`` / ``read`` / ``anchor`` …). 旁路 note 与
        memento chat 就是这种用法 —— 它们借的是会话的上下文, 不是会话的运行态.
        """
        session = DshSession(session_id=session_id, client=self.client, logger=logger)
        if not follow:
            return session
        if session_id in self._follow_sessions:
            raise RuntimeError(
                f"session {session_id} is already followed on this connection; a second "
                f"session/follow stream would reuse streamId {self._follow_stream_id(session_id)!r} "
                f"and the host closes the whole mux on a duplicate (1008). Use follow=False for "
                f"one-shot calls, or close the existing session first."
            )
        session.on_exit(self.on_remote_emit(session.accept_host_event))
        stream_id = self._follow_stream_id(session_id)
        self._follow_sessions[session_id] = session
        self._stream_to_session[stream_id] = session_id
        # 已连 WS 就直接在当前连接开流 (捕获连接竞态, 断链由 _ws_loop 重连补开).
        ws = self._ws

        def _cleanup() -> None:
            # 身份判定: 只有当前 owner 才拆得动这组登记 —— 关一个已经被替换掉的旧 facade,
            # 不该把新 owner 的流与补帧状态一起剪掉.
            if self._follow_sessions.get(session_id) is session:
                self._follow_sessions.pop(session_id, None)
                self._follow_turn_step.pop(session_id, None)
                # 下次 follow 换一个 streamId: 老 id 在宿主侧可能还没回收, 复用就是 duplicate.
                self._follow_generation[session_id] = self._follow_generation.get(session_id, 0) + 1
            if self._stream_to_session.get(stream_id) == session_id:
                self._stream_to_session.pop(stream_id, None)
            if ws is not None:
                # 让宿主把这条流收回去 (不然 streamId 一直占着); 发不出去也只是留着, 不用救.
                try:
                    self._spawn(self._cancel_stream(ws, stream_id))
                except RuntimeError:
                    pass

        session.on_exit(_cleanup)
        if ws is not None:

            async def _open_now() -> None:
                try:
                    await self._open_follow_stream(ws, session_id)
                except Exception:
                    self._logger.exception(
                        "%sopen session/follow stream failed for %s", self._log_prefix, session_id
                    )

            self._spawn(_open_now())
        return session

    def _spawn(self, coro: Any) -> None:
        """跑一个 fire-and-forget 协程, 并在它结束前持有引用 (不持有会被 GC 掉)."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)


def _workspace_from(item: Any) -> WorkspaceView:
    """引擎的 workspace 行 → 模型; 形状不对就大声失败, 不合成一个看起来像成功的对象."""
    if not isinstance(item, dict):
        raise ValueError(f"workspace verb returned no workspace row: {item!r}")
    return WorkspaceView.model_validate(item)


class DshLauncher(DshConnection):
    """进程层: 在连接层之上持有并治理一段 dsh web-profile 子进程.

    回答一个问题: "怎么把 dsh 进程拉起来, 并连上它的 web 表面".
    连接层没有的子进程生命周期都在此: spawn / exit / stdout+stderr 消费 /
    stop, 以及 push 式就绪等待 (ws 连上 → _dsh_started → __aenter__ 返回).

    subprocesses 走构造注入 (控制反转). 传入 ghost/owner 的 Subprocesses,
    dsh 骑 owner 的治理链; 不传则自建一个 SubprocessesImpl, 自包含可用.

    生命周期串接: 本类压栈子进程层 (subprocess_manager → dsh_process →
    consume), 再 `super()` 压入连接层的 WS 循环 — 退出时 LIFO 先拆 WS,
    再拆 consume, 再停子进程。
    """

    def __init__(
            self,
            config: DshLauncherConfig,
            subprocesses: Subprocesses | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(config=config, logger=logger)
        self._external_sp = subprocesses is not None
        self._subprocess_manager: Subprocesses = subprocesses or SubprocessesImpl()
        self._owns_sp = not self._external_sp
        self._dsh_process: ManagedProcess | None = None
        # 标记 dsh 子进程运行态: spawn 后 True, on_exit 回调翻 False.
        self._dsh_subprocess_is_running = False
        self._consume_dsh_process_out_task: asyncio.Task | None = None
        self._consume_dsh_process_err_task: asyncio.Task | None = None
        self._on_exit_callbacks: list[Callable[[DshExit], None]] = []
        self._exit: DshExit | None = None
        self._self_shutdown = False
        self._stderr_lines: list[str] = []
        self._discovered_token: str | None = None
        self._web_url: str | None = None
        self._token_ready = asyncio.Event()
        self._log_prefix: str = "[DSHLauncher] "
        # dsh 可执行的解析结果 — 惰性 (spawn 时才解), 构造不该依赖 PATH 上有 dsh.
        self._resolved_binary: str | None = None

    @property
    def config(self) -> DshLauncherConfig:
        return self._config

    def token(self) -> str | None:
        """运行时从 dsh stdout 发现的 token 优先, 否则回落到 config/env 兜底."""
        return self._discovered_token or super().token()

    def web_url(self) -> str | None:
        """从 dsh stdout 捕获的完整 web URL (含 token); 未发现时为 None."""
        return self._web_url

    def is_running(self) -> bool:
        return super().is_running() and self._dsh_subprocess_is_running

    def _stderr_tail(self, limit: int = 8) -> str:
        """The last lines dsh said — the difference between a timeout and a diagnosis."""
        return "\n".join(self._stderr_lines[-limit:]).strip()

    async def _wait_started(self) -> None:
        """等待 dsh web token + mux WS 连上 (push 式就绪), 超时则失败而非永久阻塞."""
        await self._wait_token()
        try:
            await _wait_event(self._dsh_started, self.config.readiness_timeout)
        except asyncio.TimeoutError:
            tail = self._stderr_tail()
            detail = f"\n--- dsh stderr tail ---\n{tail}" if tail else ""
            raise TimeoutError(
                f"dsh 未在 {self.config.readiness_timeout}s 内就绪 "
                f"(mux WS 未连接 @ {self.config.base_url}){detail}"
            ) from None

    async def _wait_token(self) -> None:
        """launcher 拥有进程, 鉴权 token 必须可得 — 拿不到即故障.

        若 config.token 或 DSH_WEB_TOKEN 已提供则立即返回, 不依赖 stdout 发现。
        """
        if self.token() is not None:
            return
        try:
            await _wait_event(self._token_ready, self.config.readiness_timeout)
        except asyncio.TimeoutError:
            tail = self._stderr_tail()
            detail = f"\n--- dsh stderr tail ---\n{tail}" if tail else ""
            raise TimeoutError(
                f"dsh 未在 {self.config.readiness_timeout}s 内输出 web token (无法鉴权){detail}"
            ) from None

    async def _on_start_failed(self) -> None:
        # Transport first (the ws loop belongs to the base), then the process it was talking to.
        await super()._on_start_failed()
        await self._stop_proc()

    async def _enter_async_context(self, stack: AsyncExitStack) -> None:
        if not self._subprocess_manager.is_running():
            await stack.enter_async_context(self._subprocess_manager)
        # spawn dsh
        await self._aexit_stack.enter_async_context(self._dsh_process_ctx())
        # 压栈子进程 rpc 协议消费逻辑.
        await self._aexit_stack.enter_async_context(self._consume_dsh_process_ctx())
        # 压栈 mux WS 下行重连循环 — 由基类负责, 在子进程层之后压入, 退出时先于进程拆除.
        await super()._enter_async_context(stack)

    @contextlib.asynccontextmanager
    async def _consume_dsh_process_ctx(self):
        try:
            # 创建子任务, 消费 dsh 的 stdout (json rpc 协议) + stderr (错误日志).
            self._consume_dsh_process_out_task = asyncio.create_task(self._consume_dsh_process_stdout())
            self._consume_dsh_process_err_task = asyncio.create_task(self._consume_dsh_process_stderr())
            yield
        finally:
            # 关闭消费循环.
            self._consume_dsh_process_out_task.cancel()
            self._consume_dsh_process_err_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._consume_dsh_process_out_task
                await self._consume_dsh_process_err_task
            await self._stop_proc()

    @contextlib.asynccontextmanager
    async def _dsh_process_ctx(self):
        self._dsh_process = await self._spawn_dsh()
        try:
            yield
        finally:
            await self._stop_proc()

    def on_exit(self, callback: Callable[[DshExit], None]) -> None:
        """注册子进程退出回调, 退出时按注册顺序层层调用."""
        self._on_exit_callbacks.append(callback)

    def exception(self) -> Exception | None:
        """子进程非 0 退出后返回结合 stderr 的异常; 运行中 / 正常退出 / 主动关闭返回 None."""
        if self._dsh_subprocess_is_running:
            return None
        exit_info = self._exit
        if exit_info is None or exit_info.self_shutdown or exit_info.exit_code in (0, None):
            return None
        return RuntimeError(f"dsh exited with code {exit_info.exit_code}: {exit_info.stderr}")

    # ---- 内部 ---- #

    def _resolve_binary(self) -> str:
        """惰性解析并缓存 dsh 可执行路径 — 不在 ``__init__`` 解析, 让不 spawn 的构造 (如测试) 不依赖 PATH."""
        if self._resolved_binary is None:
            self._resolved_binary = resolve_dsh_binary()
            self._logger.info("%sdsh binary: %s", self._log_prefix, self._resolved_binary)
        return self._resolved_binary

    def _patch_layers(self) -> list[Path]:
        """Which `--patch` layers this launcher hands dsh, in order.

        The legacy single ``plugin_patch`` comes first, then ``plugin_patches`` as given. A path
        that appears twice is passed once: the same layer applied twice composes its entries
        twice, and the failure that produces (a duplicate plugin instance) looks nothing like
        its cause.
        """
        layers: list[Path] = []
        seen: set[Path] = set()
        candidates = list(self.config.plugin_patches)
        if self.config.plugin_patch is not None:
            candidates.insert(0, self.config.plugin_patch)
        for patch in candidates:
            key = patch.expanduser().resolve()
            if key in seen:
                continue
            seen.add(key)
            layers.append(patch)
        return layers

    async def _spawn_dsh(self) -> ManagedProcess:
        """spawn dsh subprocess"""
        args = [
            self._resolve_binary(),
            "--profile", self.config.profile,
        ]
        # `--patch` 是 launcher 级 flag: 必须在 profile 之后、任何 app 参数(`--port` / `--no-open`)之前.
        # 单数 ``plugin_patch`` 是旧字段, 复数 ``plugin_patches`` 是新增的; 两者合并, 重复路径只叠一次
        # (同一个 patch 叠两遍会让同一组 entry 被组合两次).
        for patch in self._patch_layers():
            args.extend(["--patch", str(patch)])
        args.extend(["--port", str(self.config.port)])
        # 是否自动开浏览器由 ghost home 的 .env 决定 (DSH_WEB_NO_OPEN 真值 → --no-open), 默认开.
        # 带 token 的 URL 由 dsh 自己拼, 这里只决定要不要加 flag.
        if _env_flag(DSH_WEB_NO_OPEN_ENV):
            args.append("--no-open")
        args.extend(self.config.args)
        extra_env: dict[str, str] = {}
        if self.config.home is not None:
            extra_env["DSH_HOME"] = str(self.config.home)
        managed_process = await self._subprocess_manager.execute(
            *args,
            name="dsh",
            description=f"dsh {self.config.profile} profile on :{self.config.port}",
            cwd=self.config.home,
            extra_env=extra_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            on_exit=self._on_dsh_exit,
        )
        self._dsh_subprocess_is_running = True
        return managed_process

    def _on_dsh_exit(self, meta: ProcessMeta) -> None:
        self._dsh_subprocess_is_running = False
        exit_info = DshExit(
            exit_code=meta.exit_code,
            stderr="\n".join(self._stderr_lines[-20:]),
            self_shutdown=self._self_shutdown,
        )
        self._exit = exit_info
        for callback in self._on_exit_callbacks:
            callback(exit_info)

    async def _consume_dsh_process_stdout(self) -> None:
        proc = self._dsh_process
        if proc is None or proc.process.stdout is None:
            return
        stream = proc.process.stdout
        try:
            while self._dsh_subprocess_is_running:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode(errors="replace").rstrip()
                self._maybe_capture_token(text)
                self._logger.debug("%sstdout: %s", self._log_prefix, self._redact_token(text))
        finally:
            self._logger.debug("%sstdout consume closed", self._log_prefix)

    # dsh web 打印的 token 形如 `dsh web: http://…/?token=<base64url>`.
    _TOKEN_RE = re.compile(r"token=([A-Za-z0-9_-]+)")
    # 同一行 stdout 里的完整 web URL (含 token), 供观测面直接贴.
    _WEB_URL_RE = re.compile(r"https?://\S+")

    def _maybe_capture_token(self, text: str) -> None:
        """Learn where dsh actually listens from its own readiness line.

        The URL dsh prints is the transport's statement of its origin, so host, port and
        token are parsed from it rather than assumed from the config: with `--port 0` the
        configured port is 0 and the real one exists only here.
        """
        if self._discovered_token is not None and self._web_url is not None:
            return
        m_url = self._WEB_URL_RE.search(text)
        if m_url is not None and self._adopt_web_url(m_url.group(0)):
            return
        if self._discovered_token is not None:
            return
        m = self._TOKEN_RE.search(text)
        if m is None:
            return
        self._discovered_token = m.group(1)
        self._token_ready.set()
        self._logger.info("%sdsh web token discovered (value not logged)", self._log_prefix)

    def _adopt_web_url(self, url: str) -> bool:
        """Parse the printed URL into host/port/token and write the local origin back.

        Only a local origin is adopted. A configured `publicUrl` makes dsh print an
        advertised address rather than the bind address; rebasing the mux to it would
        point this process at a proxy it cannot assume reachable. The advertised URL is
        still kept for `web_url()` — that is what a window should show.
        """
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or parsed.hostname is None:
            return False
        token = (parse_qs(parsed.query).get("token") or [""])[0]
        if token == "":
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        local = parsed.hostname in ("127.0.0.1", "localhost", "::1") or parsed.hostname == self.config.host
        if local:
            if parsed.hostname != self.config.host or port != self.config.port:
                self._logger.info(
                    "%sweb origin adopted from dsh: %s:%s", self._log_prefix, parsed.hostname, port
                )
            self._config.host = parsed.hostname
            self._config.port = port
            self.client.rebase(f"{parsed.scheme}://{parsed.netloc}")
        self._discovered_token = token
        self._web_url = url
        self._token_ready.set()
        self._logger.info("%sdsh web token discovered (value not logged)", self._log_prefix)
        return True

    def _redact_token(self, text: str) -> str:
        return self._TOKEN_RE.sub("token=***", text)

    async def _consume_dsh_process_stderr(self) -> None:
        proc = self._dsh_process
        if proc is None or proc.process.stderr is None:
            return
        stream = proc.process.stderr
        while self._dsh_subprocess_is_running:
            line = await stream.readline()
            if not line:
                break
            text = line.decode(errors="replace").rstrip()
            self._stderr_lines.append(text)
            if len(self._stderr_lines) > 400:
                del self._stderr_lines[:200]
            self._logger.error("%sstderr: %s", self._log_prefix, text)

    async def _stop_proc(self) -> None:
        proc = self._dsh_process
        if proc is None:
            return
        self._self_shutdown = True
        await proc.stop(timeout=self.config.shutdown_timeout)
        self._dsh_process = None

    def _dump_stderr(self) -> None:
        """启动失败时, 把 dsh 的 stderr tail 打出来帮助诊断."""
        proc = self._dsh_process
        if proc is None or proc.output is None:
            return
        try:
            tail = proc.output.stderr()
        except Exception:
            return
        if tail:
            self._logger.error("--- dsh stderr tail ---\n%s", tail[-2000:])
