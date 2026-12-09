"""The Dolores-owned dsh runtime: one environment, one connection, one session opener.

Both agent protocols sit on this module — the AgentClass driver and the natural-language
``DoloresAgent``. It owns the connection it opens; the caller owns every session it creates.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import weakref
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ghoshell_dsh.v0_2_0 import DSH_VERSION
from ghoshell_dsh.v0_2_0.types.sessions import SessionCreateParams

from ghoshell_moss.agents.blueprint.agent import AgentPreset
from ghoshell_moss.agents.blueprint.agentic_class import (
    AgentMethodUnavailableError,
    AgentSessionConflictError,
)
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    DshConnection,
    DshConnectionConfig,
    DshSession,
)
from ghoshell_moss.deepseek_harness.v0_2_0.agent import DshAgentSession

__all__ = ["AgentEnvironment", "AgentRuntime", "close_carrier", "resolve_workspace"]

logger = logging.getLogger(__name__)

ENV_RELATIVE = Path("runtime/cache/agentic_class/dolores.json")
_CACHE_RELATIVE = Path("runtime/cache/agentic_class")


_ATTACHED: dict[str, weakref.ref[Any]] = {}


def _claim_attached(session_id: str, owner: object) -> None:
    """One live owner per borrowed session id, across protocols and event loops."""
    holder = _ATTACHED.get(session_id)
    live = holder() if holder is not None else None
    if live is not None and live is not owner:
        raise AgentSessionConflictError(
            f"agent session: session id {session_id!r} is already attached"
        )
    _ATTACHED[session_id] = weakref.ref(owner)


def _release_attached(session_id: str, owner: object) -> None:
    holder = _ATTACHED.get(session_id)
    if holder is not None and holder() is owner:
        del _ATTACHED[session_id]


async def close_carrier(carrier: DshAgentSession, *, archive: bool) -> None:
    """Archive (when owned) and close one session carrier; failures are contained."""
    if archive:
        with contextlib.suppress(Exception):
            await carrier.engine_session.archive_session(stop=True)
    with contextlib.suppress(Exception):
        await carrier.close()


@dataclass(frozen=True)
class AgentEnvironment:
    """Dolores' own runtime declaration, published at boot for the session opener."""

    dsh_url: str
    workspace_path: Path
    project_path: Path
    ghost_home: Path | None
    default_workspace: Path
    pid: int | None


def resolve_workspace(project_home: object, value: str | Path | None) -> Path:
    """Resolve an entry directory and refuse one outside the project home."""
    home = Path(project_home).resolve()
    path = Path(value).expanduser() if value else Path.cwd()
    if not path.is_absolute():
        path = home / path
    path = path.resolve()
    if not path.is_relative_to(home):
        raise AgentMethodUnavailableError(
            f"agent session: workspace {path} is outside the project home {home}"
        )
    return path


class AgentRuntime:
    """One dsh connection, fed by Dolores' published environment declaration."""

    def __init__(self) -> None:
        self._connection: DshConnection | None = None
        self._lock = asyncio.Lock()
        self._closed = False
        self._environment: AgentEnvironment | None = None
        self._attached: set[str] = set()

    @property
    def config(self) -> DshConnectionConfig | None:
        """The connection config once connected; None before that."""
        return self._connection.config if self._connection is not None else None

    def environment(self) -> AgentEnvironment:
        if self._environment is not None:
            return self._environment
        env = Environment.discover(bootstrap=True)
        path = env.workspace_path / ENV_RELATIVE
        if not path.is_file():
            raise AgentMethodUnavailableError(
                f"agent session: no environment declaration at {path}; start Dolores first"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        pid = payload.get("pid")
        if pid is not None:
            try:
                os.kill(int(pid), 0)
            except (OSError, ValueError) as exc:
                raise AgentMethodUnavailableError(
                    f"agent session: dsh pid {pid} is not alive"
                ) from exc
        self._environment = AgentEnvironment(
            dsh_url=payload["dsh_url"],
            workspace_path=Path(payload.get("workspace_path", env.workspace_path)),
            project_path=Path(payload.get("project_path", env.project_path)),
            ghost_home=Path(payload["ghost_home"]) if payload.get("ghost_home") else None,
            default_workspace=Path(payload.get("default_workspace", env.project_path)),
            pid=pid,
        )
        return self._environment

    async def connection(self) -> DshConnection:
        if self._closed:
            raise AgentMethodUnavailableError("agent session: runtime is closed")
        current = self._connection
        if current is not None and current.is_running():
            return current
        async with self._lock:
            current = self._connection
            if current is not None and current.is_running():
                return current
            env = self.environment()
            config = _dsh_config(env.dsh_url)
            connection = DshConnection(config)
            try:
                await connection.__aenter__()
            except BaseException as exc:
                with contextlib.suppress(Exception):
                    await connection.__aexit__(type(exc), exc, exc.__traceback__)
                raise AgentMethodUnavailableError(
                    f"agent session: cannot connect to dsh at {config.base_url}: {exc}"
                ) from exc
            self._connection = connection
            logger.info("agent session: connected to dsh %s", config.base_url)
            return connection

    async def open_session(
        self,
        *,
        workspace: str | Path | None,
        preset: str = "",
        readonly: bool = True,
        title: str = "",
        name: str = "",
        model: str = "",
        effort: str = "",
        session_id: str = "",
    ) -> DshAgentSession:
        """Create or attach one session and return its carrier.

        ``session_id`` attaches an existing session (borrowed); otherwise a new one is made.
        A failure archives the half-built session before raising.
        """
        connection = await self.connection()
        env = self.environment()
        cwd = str(resolve_workspace(env.project_path, workspace))
        raw: DshSession | None = None
        claimed = False
        try:
            if session_id:
                _claim_attached(session_id, self)
                claimed = True
            if session_id:
                raw = connection.attach_session(session_id, follow=True)
                await raw.__aenter__()
            else:
                value = await connection.client.session_create(
                    SessionCreateParams(cwd=cwd, agentPreset=preset or None)
                )
                raw = connection.attach_session(str(value.sessionId), follow=True)
                await raw.__aenter__()
            await raw.wait_follow_snapshot(timeout=10.0)
            # A policy that fails to apply is not a preference. A read-only session that
            # quietly came up writable is the worst thing this layer can produce.
            want = "read-only" if readonly else "workspace-write"
            try:
                policy = await raw.set_policy(sandbox=want, approval="never")
            except Exception:
                logger.exception(
                    "agent session: could not apply policy %s to session %s",
                    want,
                    raw.session_id,
                )
                if readonly:
                    raise
            else:
                actual = getattr(policy, "sandbox", None)
                if actual is not None and actual != want:
                    raise AgentMethodUnavailableError(
                        f"agent session: session {raw.session_id} reports sandbox {actual!r}, "
                        f"asked for {want!r}"
                    )
            with contextlib.suppress(Exception):
                await raw.rename(title=title)
            carrier = DshAgentSession(
                raw,
                hive="dolores",
                engine=f"dsh@{DSH_VERSION}",
                name=name,
                preset=AgentPreset(id=preset),
                title=title,
                cwd=cwd,
            )
            carrier.prime(title=title, preset=preset, cwd=cwd)
            if model or effort:
                await _apply_selection(carrier, model=model, effort=effort)
            if claimed:
                self._attached.add(session_id)
            logger.info(
                "agent session: opened %s (%s) workspace=%s",
                raw.session_id,
                title,
                cwd,
            )
            return carrier
        except asyncio.CancelledError:
            if claimed:
                _release_attached(session_id, self)
            if raw is not None:
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(raw.archive_session(stop=True))
            raise
        except Exception as exc:
            if claimed:
                _release_attached(session_id, self)
            if raw is not None:
                with contextlib.suppress(Exception):
                    await raw.archive_session(stop=True)
            raise AgentMethodUnavailableError(
                f"agent session: cannot open session for {title or name}: {exc}"
            ) from exc

    async def debug_artifact(self, session_id: str, turn: int, text: str) -> Path:
        path = (
            self.environment().workspace_path
            / _CACHE_RELATIVE
            / session_id
            / f"debug-{turn}.txt"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        for session_id in list(self._attached):
            _release_attached(session_id, self)
        self._attached.clear()
        connection = self._connection
        self._connection = None
        if connection is not None:
            with contextlib.suppress(Exception):
                await connection.__aexit__(None, None, None)


async def _apply_selection(session: DshAgentSession, *, model: str, effort: str) -> None:
    """Apply the declared model/effort to a fresh session; untouched when neither is set."""
    current = await session.engine_session.model_selection()
    provider, _, model_id = model.partition("/")
    if not model_id:
        provider, model_id = current.provider, provider or current.model
    patch: dict[str, str] = {
        "provider": provider or current.provider,
        "model": model_id or current.model,
    }
    if effort:
        patch["reasoningEffort"] = effort
    await session.configure({"llm": patch})


def _dsh_config(url: str) -> DshConnectionConfig:
    parsed = urlparse(url)
    if not parsed.hostname:
        raise AgentMethodUnavailableError(f"agent session: invalid dsh url {url!r}")
    token = parse_qs(parsed.query).get("token", [None])[0]
    return DshConnectionConfig(host=parsed.hostname, port=parsed.port or 3083, token=token)
