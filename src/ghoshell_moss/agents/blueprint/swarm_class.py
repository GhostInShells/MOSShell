"""SwarmAgentClass — an agentic class whose carrier is a remote swarm agent.

Same class-level op surface as ``DoloresAgentClass`` (``agent_*`` methods are ops, the
module docstring is the agent's prompt), backed by a different driver:

- ``DoloresAgentClassDriver`` opens an in-process dsh session and drives it directly.
- ``SwarmAgentClassDriver`` opens an agent in a remote hive through the gateway's
  ``agent_swarm/<hive>`` service, and drives it with the same agentic-class protocol
  (:mod:`ghoshell_moss.agents.blueprint.agentic_class_protocol`).

The class declares which hive to talk to:

    class Planner(SwarmAgentClass):
        hive = "dsh_0_2_0_rc_2"
        workspace = "my-ws"          # a workspace name on that hive
        preset = "default"           # optional
        # gateway = "http://127.0.0.1:8790"   # optional; default = discover

        async def agent_plan(self, goal: str) -> str: ...
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import threading
import uuid
import weakref
from pathlib import Path
from types import ModuleType
from typing import Any

from typing_extensions import Self

from ghoshell_moss.agents.blueprint import agentic_class_protocol as protocol
from ghoshell_moss.agents.blueprint.agentic_class import (
    AgentClassDriver,
    AgentConfig,
    AgentCtx,
    AgentMethod,
    AgentMethodError,
    AgentMethodProtocolError,
    AgentMethodReentryError,
    AgentMethodTimeoutError,
    AgentMethodUnavailableError,
    AgentRecursionError,
    CallRecord,
    agent_execution,
    agent_method,
    in_agent_execution,
)
from ghoshell_moss.agents.blueprint.swarm import SwarmAgent
from ghoshell_moss.code_as_prompt import CAP

__all__ = [
    "SwarmAgentClass",
    "SwarmAgentClassDriver",
    "close_swarm_agent_class_runtime",
]

logger = logging.getLogger(__name__)

_LOOPS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, "SwarmAgentClassDriver"] = (
    weakref.WeakKeyDictionary()
)
_LOOPS_LOCK = threading.Lock()

_OP_PREFIX = "agent_"


class SwarmAgentClassDriver(AgentClassDriver[SwarmAgent]):
    """The gateway-path driver: a remote hive agent is the carrier of one class instance.

    One driver per event loop (``for_loop()``), like the dsh driver: ``prepare`` opens the
    session via the hive's ``agent_swarm`` RPC; ``call`` injects the protocol once, then
    sends one ``<call>`` turn per method call; ``close`` retires the sessions it opened.
    """

    def __init__(self) -> None:
        self._prepare_lock = asyncio.Lock()
        self._agents: dict[str, SwarmAgent] = {}
        self._closed = False

    @classmethod
    def for_loop(cls) -> Self:
        loop = asyncio.get_running_loop()
        with _LOOPS_LOCK:
            driver = _LOOPS.get(loop)
            if driver is None or driver._closed:
                driver = cls()
                _LOOPS[loop] = driver
            return driver

    # -- prepare ---------------------------------------------------------

    async def prepare(
        self, ctx: AgentCtx[SwarmAgent], target: object, method: AgentMethod
    ) -> None:
        if ctx.active:
            raise AgentMethodReentryError(
                f"agentic class: {type(target).__name__}.{method.__name__} re-entered"
            )
        async with self._prepare_lock:
            if ctx.session is None:
                protocol.sync_instance_config(ctx, target)
            protocol.prepare_sandbox(ctx, target)
            await self._ensure_session(ctx, target)

    async def _ensure_session(self, ctx: AgentCtx[SwarmAgent], target: object) -> None:
        if ctx.session is not None:
            return
        config = ctx.config
        meta = config.metadata or {}
        hive = str(meta.get("hive", "") or "")
        if not hive:
            raise AgentMethodUnavailableError(
                "SwarmAgentClass: `hive` is required — set it on the class "
                "(the hive's name in agent_swarm/<hive>)"
            )
        name = config.session_id or f"{ctx.modulename}.{ctx.class_name}#{ctx.instance_id}"
        agent = SwarmAgent(
            hive=hive,
            gateway=meta.get("gateway"),
            name=name,
            workspace=str(config.workspace or ""),
            preset=config.preset,
            readonly=config.readonly,
            timeout=config.timeout,
        )
        await agent.__aenter__()
        ctx.session = agent
        self._agents[name] = agent
        logger.info(
            "swarm agentic class: opened agent %s on hive %s (%s)",
            name, hive, ctx.title,
        )

    # -- one call --------------------------------------------------------

    async def call(
        self,
        ctx: AgentCtx[SwarmAgent],
        target: object,
        method: AgentMethod,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if ctx.active:
            raise AgentMethodReentryError(
                f"agentic class: {type(target).__name__}.{method.__name__} re-entered"
            )
        if ctx.session is None:
            await self.prepare(ctx, target, method)
        agent = ctx.session
        if agent is None:
            raise AgentMethodUnavailableError("agentic class: session was not created")
        module = protocol.module_for(ctx, target)
        if not getattr(ctx, "_primed", False):
            await self._seed(ctx, target, module, agent)
            ctx._primed = True  # type: ignore[attr-defined]
        call_id = uuid.uuid4().hex[:8]
        message = await protocol.call_message(ctx, target, method, args, kwargs, call_id)
        record = CallRecord(method=method.__name__, args=list(args), kwargs=dict(kwargs))
        try:
            answer = await agent.steer(message, timeout=ctx.config.timeout)
            record.session_id = agent.id
            result = await self._protocol_loop(ctx, target, method, agent, answer, args, kwargs)
            record.returned = result
            ctx.calls.append(record)
            logger.info(
                "swarm agentic class: %s.%s -> ok (agent %s)",
                type(target).__name__, method.__name__, agent.name,
            )
            return result
        except asyncio.TimeoutError as exc:
            with contextlib.suppress(Exception):
                await agent.cancel("agentic class: timeout")
            record.error = "timeout"
            record.session_id = agent.id
            ctx.calls.append(record)
            raise AgentMethodTimeoutError(
                f"agentic class: {method.__name__} timed out after {ctx.config.timeout}s"
            ) from exc
        except asyncio.CancelledError:
            record.error = "cancelled"
            record.session_id = agent.id
            ctx.calls.append(record)
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await asyncio.shield(agent.cancel(protocol.DEFAULT_CANCEL_REASON))
            raise
        except BaseException as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            record.session_id = agent.id
            ctx.calls.append(record)
            raise

    async def _seed(
        self, ctx: AgentCtx[SwarmAgent], target: object, module: ModuleType, agent: SwarmAgent
    ) -> None:
        """Lay down the session-start layers: intro, protocol source, static context."""
        messages = [protocol.PROTOCOL_INTRO, protocol.source_message(ctx, module)]
        context = await protocol.context_message(ctx, target)
        if context:
            messages.append(context)
        for message in messages:
            await agent.inject(message)
        logger.info(
            "swarm agentic class: primed agent %s for %s (%d layers)",
            agent.name, ctx.modulename, len(messages),
        )

    async def debug_prompt(
        self,
        ctx: AgentCtx[SwarmAgent],
        target: object,
        method: AgentMethod,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> str:
        module = protocol.module_for(ctx, target)
        parts = [protocol.PROTOCOL_INTRO, protocol.source_message(ctx, module)]
        context = await protocol.context_message(ctx, target)
        if context:
            parts.append(context)
        parts.append(await protocol.call_message(ctx, target, method, args, kwargs, "debug"))
        return "\n\n---\n\n".join(parts)

    async def _protocol_loop(
        self,
        ctx: AgentCtx[SwarmAgent],
        target: object,
        method: AgentMethod,
        agent: SwarmAgent,
        answer: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        attempt = 0
        debug_rounds = 0
        while True:
            token = uuid.uuid4().hex[:8]
            parsed = protocol.parse_answer(answer)
            if parsed.error is not None:
                attempt += 1
                if attempt >= ctx.config.max_attempts:
                    raise AgentMethodProtocolError(f"agentic class: {parsed.error}")
                answer = await self._run(
                    agent, protocol.protocol_retry(parsed.error, answer, token), ctx.config.timeout,
                )
                continue
            if parsed.raw is not None:
                if protocol.returns_text(method):
                    return parsed.raw
                attempt += 1
                if attempt >= ctx.config.max_attempts:
                    raise AgentMethodProtocolError(
                        f"agentic class: <raw> answers a str-returning method only; "
                        f"{method.__name__} returns "
                        f"{inspect.signature(method).return_annotation!r}"
                    )
                answer = await self._run(
                    agent,
                    protocol.protocol_retry(
                        "<raw> is only valid for a method annotated `-> str`", answer, token
                    ),
                    ctx.config.timeout,
                )
                continue
            if parsed.run is not None:
                try:
                    implementation = protocol.compile_answer(
                        ctx, parsed.run, "__run__", inspect.signature(method)
                    )
                except AgentMethodProtocolError as exc:
                    attempt += 1
                    if attempt >= ctx.config.max_attempts:
                        raise
                    answer = await self._run(
                        agent, protocol.protocol_retry(exc, answer, token), ctx.config.timeout,
                    )
                    continue
                ctx.active = True
                try:
                    with agent_execution():
                        return await implementation(target, *args, **kwargs)
                except asyncio.CancelledError:
                    current = ctx.session
                    if current is not None:
                        with contextlib.suppress(Exception, asyncio.CancelledError):
                            await asyncio.shield(current.cancel(protocol.DEFAULT_CANCEL_REASON))
                    raise
                except Exception as exc:
                    if not isinstance(exc, protocol.GENERATION_ERRORS):
                        raise
                    attempt += 1
                    if attempt >= ctx.config.max_attempts:
                        raise
                    answer = await self._run(
                        agent, protocol.execution_retry(exc, token), ctx.config.timeout,
                    )
                    continue
                finally:
                    ctx.active = False
            if parsed.debug is not None:
                if debug_rounds >= ctx.config.max_debug_rounds:
                    attempt += 1
                    if attempt >= ctx.config.max_attempts:
                        raise AgentMethodProtocolError(
                            f"agentic class: debug rounds are exhausted for "
                            f"{method.__name__}; answer with <run>"
                        )
                    answer = await self._run(
                        agent,
                        protocol.protocol_retry(
                            "debug rounds are exhausted; answer with <run>", answer, token
                        ),
                        ctx.config.timeout,
                    )
                    continue
                debug_rounds += 1
                try:
                    debug = protocol.compile_answer(ctx, parsed.debug, "debug")
                except AgentMethodProtocolError as exc:
                    attempt += 1
                    if attempt >= ctx.config.max_attempts:
                        raise
                    answer = await self._run(
                        agent, protocol.protocol_retry(exc, answer, token), ctx.config.timeout,
                    )
                    continue
                ctx.active = True
                try:
                    with agent_execution():
                        value = await debug(target, *args, **kwargs)
                except Exception as exc:
                    value = f"debug raised {type(exc).__name__}: {exc}"
                finally:
                    ctx.active = False
                text = value if isinstance(value, str) else repr(value)
                text = self._debug_result(ctx, text)
                answer = await self._run(
                    agent,
                    f'<debug-result id="{token}">\n{text}\n</debug-result>',
                    ctx.config.timeout,
                )
                continue
            attempt += 1
            if attempt >= ctx.config.max_attempts:
                raise AgentMethodProtocolError(
                    f"agentic class: {method.__name__} produced no answer block; "
                    f"last answer: {answer[:800]!r}"
                )
            answer = await self._run(
                agent,
                protocol.protocol_retry("no <run>, <debug> or <raw> block found", answer, token),
                ctx.config.timeout,
            )

    async def _run(self, agent: SwarmAgent, message: str, timeout: float) -> str:
        return await agent.steer(message, timeout=timeout)

    @staticmethod
    def _debug_result(ctx: AgentCtx[SwarmAgent], text: str) -> str:
        cap = ctx.config.debug_result_cap
        if len(text) <= cap:
            return text
        return (
            f"{text[: cap // 2]}\n... ({len(text)} chars) ...\n{text[-(cap // 2):]}\n"
            "(truncated to the configured debug_result_cap)"
        )

    # -- cancel / close --------------------------------------------------

    async def cancel(self, ctx: AgentCtx[SwarmAgent], reason: str = "") -> None:
        agent = ctx.session
        if agent is None:
            return
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await asyncio.shield(agent.cancel(reason or protocol.DEFAULT_CANCEL_REASON))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for name, agent in list(self._agents.items()):
            with contextlib.suppress(Exception):
                await agent.__aexit__(None, None, None)
            logger.info("swarm agentic class: retired agent %s", name)
        self._agents.clear()


async def close_swarm_agent_class_runtime() -> None:
    """Close the current loop's swarm driver; called by the loop owner, never by AgentCtx."""
    loop = asyncio.get_running_loop()
    with _LOOPS_LOCK:
        driver = _LOOPS.pop(loop, None)
    if driver is not None:
        await driver.close()


# --------------------------------------------------------------------------- #
# The class-level base
# --------------------------------------------------------------------------- #


def _config_of(cls: type) -> AgentConfig:
    workspace = getattr(cls, "workspace", None)
    return AgentConfig(
        effort=str(getattr(cls, "effort", "low") or "low"),
        workspace=str(workspace) if workspace is not None else None,
        readonly=bool(getattr(cls, "readonly", True)),
        preset=str(getattr(cls, "preset", "") or ""),
        model=str(getattr(cls, "model", "") or ""),
        session_id=str(getattr(cls, "session_id", "") or ""),
        timeout=float(getattr(cls, "timeout", 600.0)),
        max_attempts=int(getattr(cls, "max_attempts", 10)),
        max_debug_rounds=int(getattr(cls, "max_debug_rounds", 10)),
        debug_result_cap=int(getattr(cls, "debug_result_cap", 2000)),
        archive_after_close=bool(getattr(cls, "archive_after_close", True)),
        metadata={
            "hive": str(getattr(cls, "hive", "") or ""),
            "gateway": getattr(cls, "gateway", None),
        },
    )


def _wrap_ops(cls: type) -> None:
    for name, value in list(vars(cls).items()):
        if not name.startswith(_OP_PREFIX):
            continue
        if not inspect.isfunction(value) or not inspect.iscoroutinefunction(value):
            raise TypeError(
                f"{cls.__name__}.{name}: an agent op must be a plain `async def` "
                f"named `{_OP_PREFIX}*`"
            )
        setattr(cls, name, agent_method(value))


class SwarmAgentClass(CAP):
    """Define one agent as a class, carried by an agent in a remote hive.

    Subclass contract (the same op surface as ``DoloresAgentClass``):

    - ``async def agent_<name>(...)`` is an op; every other method is ordinary Python.
    - The defining module's docstring is the agent's prompt; class and method docstrings
      are the caller's API.
    - ``__context__()`` / ``__notice__()`` supply static and per-call context.
    - Declare the hive: ``hive`` (the hive's name in ``agent_swarm/<hive>``), ``workspace``
      (a workspace name on that hive), optionally ``preset``, ``gateway`` (base URL,
      GatewayClient, or empty = discover), ``readonly``, ``timeout``, ``max_attempts``.
    - An instance cannot be constructed inside an agent call; build agents outside and
      hold them.
    - Do not override ``__new__``: it binds the runtime to the instance.
    """

    hive: str = ""
    gateway: Any = None
    workspace: str | Path | None = None
    readonly: bool = True
    preset: str = ""
    model: str = ""
    effort: str = "low"
    session_id: str = ""
    timeout: float = 600.0
    max_attempts: int = 10
    max_debug_rounds: int = 10
    debug_result_cap: int = 2000
    archive_after_close: bool = True
    reflect_source: list[Any] = []
    reflect_interface: list[Any] = []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _wrap_ops(cls)

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if in_agent_execution():
            raise AgentRecursionError(
                f"{cls.__name__} cannot be constructed inside an agent call: "
                "build agents outside __run__/debug, or hold an instance"
            )
        instance = object.__new__(cls)
        ctx: AgentCtx = AgentCtx(_config_of(cls), driver_type=SwarmAgentClassDriver)
        ctx.modulename = cls.__module__
        ctx.class_name = cls.__name__
        ctx.class_doc = inspect.getdoc(cls) or ""
        ctx.file = inspect.getsourcefile(cls)
        ctx.reflect_source = list(getattr(cls, "reflect_source", []) or [])
        ctx.reflect_interface = list(getattr(cls, "reflect_interface", []) or [])
        ctx.bind(instance)
        return instance
