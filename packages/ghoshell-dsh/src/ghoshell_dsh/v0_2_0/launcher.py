"""
The protocol layer and the process layer of a dsh connection, in two classes:

DshConnection — the base class, the connection layer. It holds the transport and protocol
primitives of the dsh web surface: the WS downstream (a `/api/remote.mux` reconnect loop plus
`$events` logical-stream dispatch) + the HTTP upstream (call / the protocol facade DshClient) +
handler registration (on_remote_emit / on_remote_waterfall) + session wiring (attach_session).
It carries no process lifecycle — it does not spawn and does not kill.

DshLauncher(DshConnection) — the subclass, the process layer. On top of the connection it adds
ownership and governance of the dsh web-profile subprocess (constructed by injecting the MOSS
Subprocesses contract, so control stays inverted): spawn / exit / consuming stdout+stderr /
stop, and the readiness wait (push-style: the ws connects → started).

Transport choice: the dsh web profile + `/api/remote.mux` WS downstream (one physical WS
multiplexing several logical streams) + HTTP routes registered by plugins upstream (a
dependency-free pseudo-duplex). No stdio JSON-RPC, no official SDK. From 0.1.5 on, both the WS
upgrade and /api require token→cookie auth (see `_authorize`).
Inbound frames are dispatched per logical stream: `$events` emit/waterfall/cancel/ready (see
on_remote_emit / on_remote_waterfall); the `session/follow` event stream takes durable events
plus the live assistant-stream (wired by attach_session, synthesising assistant/chunk and
feeding DshSession.accept_session_event).
MOSS-specific behaviour is grown by subclasses (e.g. DoloresDshLauncher).

Config is deliberately thin: it holds only "the parameters the connection/launcher itself
needs", never a copy of dsh's own configuration (provider/model/prompt/tools are dsh's config
domain, which dsh discovers from files and the environment).

The dsh executable: the ``DSH_BINARY`` environment variable → ``dsh`` on PATH (see
``resolve_dsh_binary``; resolved lazily at spawn time). It pins one ghost to a specific dsh
installation (a particular local version, say) for verification without touching the global
install. One mechanism only: the executable path is start-up configuration, and it belongs in
the ghost home's ``.env``.
"""

# ── Collaboration mode (pairing with a human) ─────────────────────────────
# This file is not written in one go: the human names the changes step by step, and the model
# implements them one small step at a time. The model ignores the harness's automation /
# "deliver it all at once" reminders and advances in pair with the human.
# Each step stages when done — do not presume the human's next step, do not run ahead of it.
#
# ── Phases (2026-08-18) ──────────────────────────────────────────────────
# 1. Push-style readiness: the ws connects → _dsh_started.set() → __aenter__ awaits wait() and
#    returns (replacing the polling _wait_readiness).
# 2. The DshClient global management facade works: POST /api/<method> (dot-separated) +
#    client-request envelope. session.list / workspace.list answer 200 ok.
#    Envelope {type,rpcId,method,payload}.
# 3. Exit/error line: on_exit(DshExit: exit_code/stderr/self_shutdown) + exception() reports
#    only a non-zero code that was not a deliberate shutdown.
#    stderr→error log, mux frame→debug log, is_running covers the dsh subprocess state, and
#    call/rpc check _check_running.
#
# ── Phases (2026-08-20) ──────────────────────────────────────────────────
# 4. Startup timeout: _wait_started() waits for the mux WS, and raises on timeout instead of
#    blocking forever.
# 5. Frame split: on_mux_frame / on_host_frame dual registration (returning a Disposer), and
#    _ws_loop parses + dispatches.

# ── Phases (2026-09-13, dsh 0.1.5 transport re-wire) ────────────────────
# 6. Token on the line: config.token → DSH_WEB_TOKEN as fallback → discovered from the
#    launcher's stdout (failing to get one is a fault).
# 7. Cookie auth + remote.mux + the $events logical stream: _authorize (token→cookie) → the ws
#    carries the Cookie → _open_events_stream → emit/waterfall/cancel/ready dispatch
#    (on_remote_emit / on_remote_waterfall).
# 8. session/follow (a per-session event stream): attach_session wires it, opening the stream +
#    feeding durable events to accept_session_event + synthesising the live assistant-stream as
#    assistant/chunk — see dsh-0.1.5-remote-stream-transport.md.

# ── Phases (2026-09-20, dsh 0.1.5 unary Remote wire alignment) ──────────
# 9. DshClient.call moved from the old apiproxy (dotted paths + flat payload) to Remote
#    (slash paths + {args:{<parameter name>:...}}); session/models→modelCatalog,
#    history→page.
# 10. The workspace list moved to the workspace/follow stream baseline (0.1.5 no longer has a
#     workspace.list verb); the follow snapshot feeds cursor + header (cwd/agentPreset) to the
#     session (the source of page's throughSeq).

# ── Phases (2026-09-30, the dsh executable can be specified) ─────────────
# 11. DSH_BINARY environment variable → `dsh` on PATH (resolve_dsh_binary), resolved lazily at
#     spawn time + an info log.
#     It pins one ghost to a specific dsh installation (local 0.2.0, say) for version
#     verification without touching the global install (0.2.0 migrates sessions from v3 to v4,
#     and upstream promises no downgrade).
#     Note: there used to be both a config.dsh.binary field and the env variable; the config
#     field was cut — the path comes from .env alone.

# ── Fix (2026-10-15, the mux inbound limit) ──────────────────────────────
# 12. No mux inbound limit: the library's default 1 MiB cannot carry the whole downstream dump
#     of a long session's reconnect (crossing it is a 1009 link drop).
#     Host-side tools (CTML) travel only on this mux — a silent link death is a silent CTML
#     death, while bash carries on.

# ── Known issues (recorded as we go; delete them together at the end) ────
# 1. `_owns_sp`'s manual __aexit__ and the exit stack both reclaim the subprocess manager (the
#    second is a no-op; to be merged).
# 2. The cleanup in __aenter__'s except block is commented out, so a mid-way failure leaks an
#    orphan process (the startup timeout makes that path reachable; to be filled in).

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

# The environment variable that backs the dsh web auth token, so a DshConnection with no
# subprocess can still come up on its own (a launcher that owns the process discovers it from
# stdout — see DshLauncher._maybe_capture_token).
DSH_WEB_TOKEN_ENV = "DSH_WEB_TOKEN"

# Whether dsh web opens a browser by itself (true → no --no-open). Off by default:
# the screen shows the dsh surface, so a browser tab on every boot is noise. Decided
# by the ghost home's .env.
DSH_WEB_OPEN_ENV = "DSH_WEB_OPEN"

# The environment variable that names the dsh executable: unset means `dsh` on PATH (see
# resolve_dsh_binary). It pins one ghost to a specific dsh installation (local 0.2.0, say)
# without touching the global install.
DSH_BINARY_ENV = "DSH_BINARY"

# Downstream `$events` frame handler: a one-way emit notification (event_name, positional args).
RemoteEmitHandler = Callable[[str, list[Any]], Awaitable[None] | None]
# Waterfall handler: receives (event_name, request) and returns an outcome dict
#   {"kind":"next"} | {"kind":"result","value":...} | {"kind":"rejected","error":{...}};
#   returning None is equivalent to {"kind":"next"}.
RemoteWaterfallHandler = Callable[
    [str, dict[str, Any]],
    Awaitable[dict[str, Any] | None] | dict[str, Any] | None,
]
# Disposer: returned by on_remote_emit / on_remote_waterfall; calling it unregisters the handler.
Disposer = Callable[[], None]


async def _wait_event(event: asyncio.Event, timeout: float | None) -> None:
    """Wait for a readiness event; a non-positive or absent timeout means wait forever."""
    if timeout is None or timeout <= 0:
        await event.wait()
    else:
        await asyncio.wait_for(event.wait(), timeout)


def _env_flag(name: str) -> bool:
    """Read a boolean environment variable (1/true/yes/on, case-insensitive); unset or empty is False."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _kernel_runtime_binary() -> str | None:
    """Return the bundled executable of an installed ``ghoshell_dolores_kernel``, if usable.

    The import is deliberately defensive: the kernel package is optional, and an absent or
    broken installation must leave the existing dsh launch path untouched.
    """
    try:
        from ghoshell_dolores_kernel import runtime as kernel_runtime
        binary = kernel_runtime.bundled_runtime_path()
    except Exception:
        return None
    if binary is None:
        return None
    path = Path(binary)
    if not path.is_file():
        return None
    return str(path)


def resolve_dsh_binary() -> str:
    """Resolve the dsh executable to an absolute path.

    Precedence: ``DSH_BINARY`` env → bundled ``ghoshell_dolores_kernel`` runtime → ``dsh`` on
    PATH. One source chain, no config field: the executable path is start-up configuration and
    belongs in the ghost home's ``.env``. A pure function — it does not spawn. When nothing
    is found it raises, naming both the requested value and its source, so a typo surfaces on
    the spot instead of as a context-free ``FileNotFoundError`` at spawn time.
    """
    requested = os.environ.get(DSH_BINARY_ENV, "").strip()
    if requested:
        resolved = shutil.which(requested)
        if resolved is None:
            raise RuntimeError(
                f"dsh executable not found: {requested!r} (from {DSH_BINARY_ENV} env); "
                f"set {DSH_BINARY_ENV} to an absolute executable path"
            )
        return resolved

    bundled = _kernel_runtime_binary()
    if bundled is not None:
        return bundled

    resolved = shutil.which("dsh")
    if resolved is None:
        raise RuntimeError(
            "dsh executable not found: 'dsh' (from PATH default; "
            "ghoshell_dolores_kernel runtime unavailable); "
            f"set {DSH_BINARY_ENV} to an absolute executable path"
        )
    return resolved


@dataclass(frozen=True, slots=True)
class DshExit:
    """How the dsh subprocess ended (frozen, so it can grow additively)."""

    exit_code: int | None
    stderr: str
    self_shutdown: bool = False


class DshConnectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(default='127.0.0.1')
    port: int = Field(default=3083, description="the web port; base_url/mux_url are derived from it.")
    connect_timeout: float = Field(
        default=10.0, description="timeout for opening the WS / for one HTTP request (seconds)."
    )
    token: str | None = Field(
        default=None,
        description="the dsh web auth token; None → read once from the DSH_WEB_TOKEN env var.",
    )

    @property
    def mux_url(self) -> str:
        return f"ws://{self.host}:{self.port}/api/remote.mux"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class DshLauncherConfig(DshConnectionConfig):
    """The parameter surface for bringing a dsh web profile up.

    Deliberately thin: it holds only what this launcher needs to spawn the process and connect
    to the web surface. dsh's own configuration (provider/model/prompt/tools) lives in dsh's
    files and env, discovered by dsh itself, and is not copied here. It grows by "nested
    sub-config + subclassing", and `forbid` makes a typo fail on the spot.
    """

    home: Path | None = Field(
        default=None,
        description="DSH_HOME; None → start in the cwd and let dsh discover its profile/config.",
    )
    profile: str = Field(default="web", description="the process-layer profile choice, not a dsh config.")
    args: list[str] = Field(
        default_factory=list, description="verbatim arguments placed after the launcher's own flags."
    )
    plugin_patch: Path | None = Field(
        default=None,
        description=(
            "this generation's plugin patch file; install() puts it in the dsh home and it is "
            "passed here, applied at startup as --patch."
        ),
    )
    plugin_patches: list[Path] = Field(
        default_factory=list,
        description=(
            "extra --patch layers, applied in order. They sit beside ``plugin_patch`` instead of "
            "replacing it: an old config that writes only the former still starts, and a new one "
            "puts several bundles here, merged and de-duplicated at startup."
        ),
    )
    readiness_timeout: float = Field(default=30.0, description="how long to wait for readiness (seconds).")
    shutdown_timeout: float = Field(default=5.0, description="how long to tear the process down (seconds).")


class DshConnection:
    """The connection layer: it holds the transport and protocol primitives of the dsh web
    surface and carries no process lifecycle.

    Duties (the shape of protocol primitives, no business logic):
    - outbound call: `call()` POSTs JSON to `{base}{path}` (MOSS→dsh).
    - auth: `_authorize()` exchanges token→cookie and injects it into the http client and
      DshClient; the WS upgrade carries the Cookie.
    - inbound notify: `on_remote_emit` / `on_remote_waterfall` register handlers (returning a
      Disposer), while `_ws_loop` reconnects downstream and `_dispatch_raw_frame` dispatches by
      `$events` frame type.
    - session wiring: `attach_session()` hangs DshSession's accept_host_event on the emit stream
      (follow=True) and opens a `session/follow` logical stream on the current mux; on_exit
      unbinds it. follow=False builds only a one-shot handle (for session-level RPC) that opens
      no stream and registers nothing.
    - host-level workspaces: `workspaces()` / `workspace_for_path()` read the workspace/follow
      stream baseline (since 0.1.5 the workspace.list verb is gone).

    The lifecycle covers only the connection itself (the WS loop + the HTTP client); spawning,
    governing and tearing down the subprocess belong to DshLauncher. The connection layer's
    `_wait_started` / `_on_start_failed` are empty implementations for a subclass to override —
    a base-class connection stands alone without a subprocess, so it has no "readiness wait" and
    no "failure cleanup".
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
        # $events logical-stream state: the clientId (the credential a waterfall answer carries)
        # plus the auth cookie.
        self._remote_client_id: str | None = None
        self._cookies: dict[str, str] = {}
        self._cookie_header: str | None = None
        self._events_stream_id = "moss-events"
        # The workspace/follow stream: its baseline carries the workspace list (since 0.1.5
        # there is no workspace.list verb).
        self._workspace_stream_id = "moss-workspaces"
        self._workspace_baseline_event = asyncio.Event()
        # Pending tickets for each change: an HTTP receipt only says "accepted" — the state is
        # whatever the follow frames land. A caller that needs that state right away (create,
        # then open immediately) must wait for the frame instead of sleeping and hoping.
        self._workspace_waiters: list[tuple[Callable[[str], bool], asyncio.Future[None]]] = []
        # session/follow stream state: one logical stream per session, carrying durable events
        # plus the live assistant-stream.
        self._ws: Any | None = None  # the current mux WS (held by the reconnect loop); a new
        # session opens its stream straight on the connected WS.
        self._follow_sessions: dict[str, DshSession] = {}
        self._stream_to_session: dict[str, str] = {}  # streamId → sessionId (for dispatch).
        self._follow_turn_step: dict[str, tuple[int, int]] = {}  # sessionId → (turn, step), so a
        # chunk frame can be completed.
        # Streams already opened on **this connection**: streamId → that ws. Records go stale by
        # themselves after a reconnect (the host stopped every stream along with the old socket),
        # so the ws identity is what decides, and a disconnect clears the lot.
        # For a duplicate streamId on one connection the host does not reject the frame — it
        # closes the whole mux (1008). "Open a streamId exactly once" must therefore be
        # guaranteed here; the caller cannot be trusted to remember.
        self._open_streams: dict[str, Any] = {}
        # Closing and reopening a session takes a new streamId: the host may not have reclaimed
        # the old one yet, and reusing it is another duplicate open. The generation only grows,
        # and a single session's reopen count is its size.
        self._follow_generation: dict[str, int] = {}
        # References to fire-and-forget coroutines: without holding them a task may be garbage
        # collected before it finishes.
        self._background_tasks: set[asyncio.Task] = set()
        self._logger: logging.Logger = logger or logging.getLogger(__name__)
        self.client = DshClient(self.config.base_url, self._logger, timeout=self.config.connect_timeout)
        self._aexit_stack = AsyncExitStack()
        self._dsh_started = asyncio.Event()
        self._connect_attempts = 0
        # Whether dsh is up and running.

        self._started = False
        self._stopped = False
        self._log_prefix: str = "[DSHConnection] "

    @property
    def config(self) -> DshConnectionConfig:
        return self._config

    def token(self) -> str | None:
        """The current dsh web auth token (config → DSH_WEB_TOKEN as fallback).

        A subclass (DshLauncher) may override it with a value discovered from dsh's stdout at
        runtime.
        """
        return self._token

    # ---- running state ---- #

    def is_running(self) -> bool:
        return self._started and not self._stopped

    def _check_running(self) -> None:
        if not self.is_running():
            # True for both layers: the launcher's process may be gone, or a bare connection's
            # mux may never have come up. Naming the launcher only would be a lie here.
            raise RuntimeError(f"dsh connection not running ({self.config.base_url})")

    # ---- lifecycle ---- #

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
        """The mux WS downstream reconnect loop: on connect, parse+dispatch frames; on disconnect,
        reconnect."""
        while self.is_running():
            try:
                await self._authorize()
                headers = {"Cookie": self._cookie_header} if self._cookie_header else None
                async with websockets.connect(
                        self.config.mux_url,
                        additional_headers=headers,
                        # No inbound limit: the library's 1 MiB default is broken by a long
                        # session's whole re-send (1009). See #11.
                        max_size=None,
                ) as ws:
                    self._ws = ws
                    self._connect_attempts = 0
                    self._dsh_started.set()
                    self._logger.info("%smux connected", self._log_prefix)
                    await self._open_events_stream(ws)
                    await self._open_workspace_stream(ws)
                    # After a reconnect, reopen every session/follow logical stream (the
                    # snapshot is re-sent and live events resume).
                    for session_id in list(self._follow_sessions):
                        await self._open_follow_stream(ws, session_id)
                    try:
                        async for raw in ws:
                            await self._dispatch_raw_frame(raw)
                    finally:
                        self._ws = None
                        # On disconnect the host has stopped every stream on this connection;
                        # each streamId must be reopened on the new one.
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
        """Exchange token → cookie and inject it into the http client and DshClient (later /api
        calls need auth).

        Idempotent: holding a cookie already means return. When the token is not ready yet (the
        launcher is still waiting on stdout) it skips, and the next round of the WS reconnect
        loop retries.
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
        """Open one logical stream on a connection — a streamId is sent at most once per connection.

        The de-duplication is correctness, not an optimisation: the host's ``openStream`` throws
        on a duplicate id, and that throw happens inside the whole socket's receive loop — what
        it closes is **the entire mux**, not the one stream. So a locally duplicated open would
        take the host's global transport down with it (the 1008 of 2026-11-12).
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
            # A failed send means this connection is unusable; clear the mark so the new ws
            # after a reconnect can open it again.
            self._open_streams.pop(stream_id, None)
            raise

    async def _cancel_stream(self, ws: Any, stream_id: str) -> None:
        """Ask the host to reclaim a logical stream (it silently drops frames for an unknown
        streamId, so sending is safe)."""
        try:
            await ws.send(json.dumps({"type": "cancel", "streamId": stream_id}))
        except Exception as exc:
            self._logger.debug("%scancel stream %s failed: %s", self._log_prefix, stream_id, exc)
        finally:
            if self._open_streams.get(stream_id) is ws:
                self._open_streams.pop(stream_id, None)

    async def _open_events_stream(self, ws: Any) -> None:
        """Open the `$events` logical stream on the connected mux (application-level forwarded
        events)."""
        await self._open_stream(ws, self._events_stream_id, "$events", {})

    async def _open_workspace_stream(self, ws: Any) -> None:
        """Open the `workspace/follow` logical stream on the connected mux (its baseline carries
        the workspace list)."""
        await self._open_stream(ws, self._workspace_stream_id, "workspace/follow", {})

    def _follow_stream_id(self, session_id: str) -> str:
        generation = self._follow_generation.get(session_id, 0)
        if generation == 0:
            return f"moss-follow-{session_id}"
        return f"moss-follow-{session_id}-{generation}"

    async def _open_follow_stream(self, ws: Any, session_id: str) -> None:
        """Open the `session/follow` logical stream on the connected mux (durable events plus the
        live assistant-stream).

        In 0.1.5 follow is a stream-shaped Remote with the signature ``follow(request, signal)``
        — the named args hold a single ``request`` field (the whole SessionFollowRequest) rather
        than flattening address/assistantStream. assistantStream must be true for a per-token
        live stream.
        """
        stream_id = self._follow_stream_id(session_id)
        self._stream_to_session[stream_id] = session_id
        await self._open_stream(ws, stream_id, "session/follow", {
            "request": {"address": {"kind": "session", "sessionId": session_id}, "assistantStream": True},
        })

    async def _dispatch_raw_frame(self, raw: str) -> None:
        """Parse a mux downstream frame (`item`/`error`/`end`) and dispatch `item.value` by
        streamId.

        The `$events` stream → `_dispatch_remote_event`; the `session/follow` stream →
        `_dispatch_follow_frame`. A single unparsable frame is logged and does not end the
        stream — no malformed frame should silently kill the whole mux link.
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
            # An unknown streamId is ignored silently.
        elif t == "error":
            self._logger.warning("%smux stream error: %s", self._log_prefix, msg.get("error"))
        elif t == "end":
            self._logger.debug("%smux stream ended: %s", self._log_prefix, msg.get("streamId"))
        # Every other frame type is ignored silently.

    async def _dispatch_remote_event(self, value: Any) -> None:
        """Dispatch by the `$events` frame's type: ready (stores clientId) / emit / waterfall
        (answers) / cancel."""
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
            # A cancelled pending waterfall — pending numbers are not tracked yet, so it is only
            # logged.
            self._logger.debug("%s$events cancel: %s", self._log_prefix, value.get("eventId"))
            return

    async def _dispatch_waterfall(self, value: dict[str, Any]) -> None:
        """Hand one waterfall to the registered handlers and answer the outcome through
        $events/result."""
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
        """Return one waterfall result through the `$events/result` RPC (a client-request
        envelope)."""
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
        """Dispatch a `workspace/follow` frame: the baseline rebuilds the mirror, and
        upsert / remove / archived maintain it incrementally.

        The incremental frames used to be dropped, so the mirror froze at the moment the process
        started — after a `workspace/create` a caller still saw the old list, silently. The
        mirror now follows the stream, and every change wakes the callers waiting on it.

        The archived frame is the other half of the same state: which sessions somebody has
        taken out of the active set. It is not ordering information — a case needs it to tell
        whether "the carrier can come back", so it has to be held for real.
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
        # `order` / `pinned` are ordering information; this mirror does not hold them yet.

    def _resolve_workspace_waiters(self, workspace_id: str | None) -> None:
        """Wake the callers waiting on this ticket; ``None`` means the whole mirror changed."""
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
        """Dispatch a `session/follow` downstream frame: snapshot / event / assistant-stream."""
        session = self._follow_sessions.get(session_id)
        if session is None or not isinstance(value, dict):
            return
        t = value.get("type")
        if t == "snapshot":
            # A snapshot is a message-aligned page of history plus a header. Its historical
            # records are not fed one by one (the live flow only cares about events after the
            # cursor), but the cursor (page's throughSeq) and header.cwd/agentPreset are session
            # constants, and they feed the session's cold mirror.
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
        """Synthesise a durable-shaped assistant/chunk event from a live assistant-stream frame
        and feed it to the session.

        A start frame records turn/step; a chunk frame's payload (a raw StreamChunk such as
        {type:'text-delta',text}) becomes an assistant/chunk event — Dolores's _get_text_chunk
        reads assistant/chunk, and that is where the per-token live stream connects. An end
        frame is a terminator and is not fed.

        Not implemented (research conclusion 2026-09-19, aligned to dsh 0.1.5-rc.2): live frames
        carry a monotonically increasing `revision`, and dsh's own client takes the snapshot's
        `assistantStream.revision` as a baseline and demands +1 per frame, treating a gap as a
        carrier fault and reconnecting. We do not check it — a dropped frame goes unnoticed, and
        only a few tokens go missing.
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
        # "end" is the terminator: nothing to feed.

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
        """Install this generation's plugin into a dsh home and return its patch path.

        `init=False` (the default) only places the plugin and touches nothing else in that home;
        `init=True` first has dsh create the home and profile (`--dump-config` is enough and
        starts nothing), then places the plugin. If `binary` is given it also uses
        `--dump-config` to prove dsh accepts this patch layer.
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
        """Give it a directory, get a configured launcher: home / profile / plugin patch settled
        in one go.

        This is the "start from a named directory" entry point — the caller needs to know the
        directory, not where the plugin lives or what the patch is called. With
        `install=False` only an existing install is accepted.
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
            # Open the aexit stack.
            await self._aexit_stack.__aenter__()
            await self._enter_async_context(self._aexit_stack)
            await self._wait_started()
            # A connection must also work on its own: the base class's `_wait_started` does no
            # auth, so every /api call on a bare connection would be rejected. `_authorize` is
            # idempotent and returns straight away when the token is not ready (the launcher is
            # still waiting on stdout), leaving it to the WS reconnect loop — so calling it here
            # is safe.
            await self._authorize()
        except BaseException:
            # Startup failed: stop the subprocess that was already spawned (the handle was
            # taken before _wait_started) and mark this object stopped — otherwise the next
            # is_running() would report it alive.
            await self._on_start_failed()
            self._stopped = True
            raise
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._stopped:
            return
        self._stopped = True
        # Exit every stack.
        await self._aexit_stack.__aexit__(exc_type, exc_val, exc_tb)

        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
        await self.client.close()

    # ---- protocol primitives ---- #

    async def call(
            self,
            path: str,
            payload: dict[str, Any] | None = None,
            *,
            timeout: float | None = None,
    ) -> dict[str, Any]:
        """An outbound request (MOSS→dsh): POST JSON to `{base}{path}` and return the parsed
        response dict."""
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
        """Register an `$events` emit downstream handler (one-way application events); returns
        the disposer."""
        self._emit_handlers.append(handler)

        def _remove() -> None:
            self._emit_handlers.remove(handler)

        return _remove

    def on_remote_waterfall(self, handler: RemoteWaterfallHandler) -> Disposer:
        """Register an `$events` waterfall downstream handler (events that need an answer);
        returns the disposer."""
        self._waterfall_handlers.append(handler)

        def _remove() -> None:
            self._waterfall_handlers.remove(handler)

        return _remove

    async def llm_providers(self) -> list[LlmProvider]:
        """The model resource face: whom this dsh can actually talk to now (live) and whom it
        knows exists (declared)."""
        value = await self.client.remote("ghoshell/llmProviders", None)
        return [LlmProvider.model_validate(item) for item in value.get("providers") or []]

    async def workspaces(self) -> list[WorkspaceView]:
        """The host-level workspace list — a live mirror maintained by the workspace/follow stream.

        The baseline arrives after the WS connects; a first call that finds it missing waits
        (it does not reopen the stream). From then on upsert / remove frames keep updating the
        mirror, so one change does not freeze it at the moment the process started.
        """
        if not self._workspace_baseline_event.is_set():
            await asyncio.wait_for(self._workspace_baseline_event.wait(), self.config.connect_timeout)
        return list(self._workspaces.values())

    async def archived_session_ids(self) -> set[str]:
        """The registry's archive set — the same stream as the workspace list, waited on the same
        way.

        Archive does not mean "the log is gone": the log stays, and ``chat_off_record`` still
        reads it. It means "this session has been taken out of the active set and can no longer
        run a turn". So a caller reads it **before starting a carrier** rather than waiting for
        the first turn to be rejected by the pre-step gate.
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
        """Wait for the follow stream to deliver this workspace — the "other half" of a change, a
        per-call pending callback.

        A change's HTTP receipt only says **accepted**; the state is whatever the follow frames
        land. A caller that needs that state right away (create, then open immediately) must
        wait for the frame instead of sleeping and hoping. This registers a ticket, and the
        frame wakes it.

        A timeout returns ``None`` — no frame does not mean the change failed; the caller decides
        whether to fall back to the receipt or raise.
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
        """Register a workspace directory; returns (the view, whether it was created).

        The receipt carries a complete ``WorkspaceView`` — the authoritative answer to "what was
        created", so there is no need to look back at a list that may not have caught up. It
        still waits one frame to let the mirror line up; if none comes the receipt stands in,
        because the fact already holds.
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
        """Retitle a workspace and return the new view (the stream decides; the receipt stands in)."""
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
        """Resolve a workspace by its canonical path (the same string session.cwd reports)."""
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
        """Create and wire one session facade.

        ``follow=True`` (the default) is a **long-held** session: it subscribes to $events (the
        host's running state) and opens a `session/follow` stream on the current mux (durable
        session events plus the live assistant-stream); closing it unbinds and drops the stream,
        and `_ws_loop` reopens it after a reconnect. A session allows exactly one follow owner —
        a second follow would reuse the same streamId, which the host treats as a violation and
        answers by closing the whole mux (1008), so this raises instead of wiring twice.

        ``follow=False`` is a **one-shot handle**: it subscribes to nothing, opens no stream and
        registers nothing on the connection. It offers only session-level RPC
        (``chat_off_record`` / ``read`` / ``anchor`` …). The bypass note and memento chat work
        that way — they borrow the session's context, not its running state.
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
        # With a connected WS, open the stream on the current connection right away (catching the
        # connection race; after a drop, _ws_loop reopens it on reconnect).
        ws = self._ws

        def _cleanup() -> None:
            # Identity is the test: only the current owner may dismantle this registration —
            # closing a facade that has already been replaced must not clip the new owner's
            # stream and turn/step state along with it.
            if self._follow_sessions.get(session_id) is session:
                self._follow_sessions.pop(session_id, None)
                self._follow_turn_step.pop(session_id, None)
                # The next follow takes a new streamId: the host may not have reclaimed the old
                # one, and reusing it is a duplicate.
                self._follow_generation[session_id] = self._follow_generation.get(session_id, 0) + 1
            if self._stream_to_session.get(stream_id) == session_id:
                self._stream_to_session.pop(stream_id, None)
            if ws is not None:
                # Ask the host to reclaim the stream (otherwise the streamId stays held); failing
                # to send only leaves it there, and there is nothing to rescue.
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
        """Run a fire-and-forget coroutine and hold a reference until it ends (otherwise the task
        is garbage collected)."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)


def _workspace_from(item: Any) -> WorkspaceView:
    """The engine's workspace row → the model; a wrong shape fails loudly rather than
    synthesising an object that looks like a success."""
    if not isinstance(item, dict):
        raise ValueError(f"workspace verb returned no workspace row: {item!r}")
    return WorkspaceView.model_validate(item)


class DshLauncher(DshConnection):
    """The process layer: it owns and governs one dsh web-profile subprocess on top of the
    connection layer.

    It answers one question: "how do I bring a dsh process up and connect to its web surface?"
    Everything the connection layer lacks about a subprocess's lifecycle is here: spawn / exit /
    consuming stdout+stderr / stop, plus the push-style readiness wait (the ws connects →
    _dsh_started → __aenter__ returns).

    subprocesses comes in by construction (inversion of control). Hand it the ghost's or an
    owner's Subprocesses and dsh rides that owner's governance chain; pass nothing and it builds
    its own SubprocessesImpl and is self-contained.

    Lifecycle nesting: this class pushes the process layer (subprocess_manager → dsh_process →
    consume) and then `super()` pushes the connection layer's WS loop — so on exit the LIFO
    order takes the WS down first, then consume, then stops the subprocess.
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
        # The dsh subprocess's running state: true after spawn, flipped false by the on_exit
        # callback.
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
        # The resolved dsh executable — lazy (resolved at spawn), because building an object must
        # not depend on dsh being on PATH.
        self._resolved_binary: str | None = None

    @property
    def config(self) -> DshLauncherConfig:
        return self._config

    def token(self) -> str | None:
        """The token discovered from dsh's stdout at runtime wins; otherwise fall back to
        config/env."""
        return self._discovered_token or super().token()

    def web_url(self) -> str | None:
        """The full web URL captured from dsh's stdout (token included); None until discovered."""
        return self._web_url

    def is_running(self) -> bool:
        return super().is_running() and self._dsh_subprocess_is_running

    def _stderr_tail(self, limit: int = 8) -> str:
        """The last lines dsh said — the difference between a timeout and a diagnosis."""
        return "\n".join(self._stderr_lines[-limit:]).strip()

    async def _wait_started(self) -> None:
        """Wait for the dsh web token and the mux WS (push-style readiness); on timeout, fail
        instead of blocking forever."""
        await self._wait_token()
        try:
            await _wait_event(self._dsh_started, self.config.readiness_timeout)
        except asyncio.TimeoutError:
            tail = self._stderr_tail()
            detail = f"\n--- dsh stderr tail ---\n{tail}" if tail else ""
            raise TimeoutError(
                f"dsh was not ready within {self.config.readiness_timeout}s "
                f"(mux WS not connected @ {self.config.base_url}){detail}"
            ) from None

    async def _wait_token(self) -> None:
        """The launcher owns the process, so the auth token must be obtainable — not getting one
        is a fault.

        If config.token or DSH_WEB_TOKEN is already supplied it returns at once, without relying
        on stdout discovery.
        """
        if self.token() is not None:
            return
        try:
            await _wait_event(self._token_ready, self.config.readiness_timeout)
        except asyncio.TimeoutError:
            tail = self._stderr_tail()
            detail = f"\n--- dsh stderr tail ---\n{tail}" if tail else ""
            raise TimeoutError(
                f"dsh did not print a web token within {self.config.readiness_timeout}s "
                f"(cannot authenticate){detail}"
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
        # Push the subprocess's stdout/stderr consumption.
        await self._aexit_stack.enter_async_context(self._consume_dsh_process_ctx())
        # Push the mux WS downstream reconnect loop — the base class owns it, and it is pushed
        # after the process layer so that on exit it is torn down before the process.
        await super()._enter_async_context(stack)

    @contextlib.asynccontextmanager
    async def _consume_dsh_process_ctx(self):
        try:
            # Create the subtasks that consume dsh's stdout (the json rpc protocol) and stderr
            # (the error log).
            self._consume_dsh_process_out_task = asyncio.create_task(self._consume_dsh_process_stdout())
            self._consume_dsh_process_err_task = asyncio.create_task(self._consume_dsh_process_stderr())
            yield
        finally:
            # Close the consumption loops.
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
        """Register a subprocess exit callback; on exit they are called in registration order."""
        self._on_exit_callbacks.append(callback)

    def exception(self) -> Exception | None:
        """After a non-zero exit, return an exception carrying stderr; while running, after a
        clean exit, or after a deliberate shutdown, return None."""
        if self._dsh_subprocess_is_running:
            return None
        exit_info = self._exit
        if exit_info is None or exit_info.self_shutdown or exit_info.exit_code in (0, None):
            return None
        return RuntimeError(f"dsh exited with code {exit_info.exit_code}: {exit_info.stderr}")

    # ---- internals ---- #

    def _resolve_binary(self) -> str:
        """Resolve and cache the dsh executable lazily — not in ``__init__``, so that building an
        object that never spawns (a test, say) does not depend on PATH."""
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
        # `--patch` is a launcher-level flag: it must come after the profile and before any app
        # argument (`--port` / `--no-open`).
        # The singular ``plugin_patch`` is the old field, the plural ``plugin_patches`` the new
        # one; they are merged, and a repeated path is applied once (the same patch twice would
        # compose the same entries twice).
        for patch in self._patch_layers():
            args.extend(["--patch", str(patch)])
        args.extend(["--port", str(self.config.port)])
        # Whether a browser opens by itself is decided by the ghost home's .env: a
        # truthy DSH_WEB_OPEN drops the --no-open flag. Off by default — the screen
        # shows the dsh surface, so booting a browser tab would be noise. dsh builds
        # the tokenised URL itself; the only choice here is whether to add the flag.
        if not _env_flag(DSH_WEB_OPEN_ENV):
            args.append("--no-open")
        args.extend(self.config.args)
        extra_env: dict[str, str] = {}
        if self.config.home is not None:
            extra_env["DSH_HOME"] = str(self.config.home)
            # The single-file (pkg) dsh runtime unpacks native addons — sharp/libvips on the
            # image path — under $PKG_NATIVE_CACHE_PATH (default ~/.cache/pkg). Keep that cache
            # inside the home: it is under the host's write boundary, while ~/.cache may not be.
            native_cache = Path(self.config.home) / "cache" / "pkg-native"
            native_cache.mkdir(parents=True, exist_ok=True)
            extra_env.setdefault("PKG_NATIVE_CACHE_PATH", str(native_cache))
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

    # The token dsh web prints looks like `dsh web: http://…/?token=<base64url>`.
    _TOKEN_RE = re.compile(r"token=([A-Za-z0-9_-]+)")
    # The full web URL (token included) on the same stdout line, so an observation surface can
    # hand it over as-is.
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
        """On a failed start, dump dsh's stderr tail to help diagnose it."""
        proc = self._dsh_process
        if proc is None or proc.output is None:
            return
        try:
            tail = proc.output.stderr()
        except Exception:
            return
        if tail:
            self._logger.error("--- dsh stderr tail ---\n%s", tail[-2000:])
