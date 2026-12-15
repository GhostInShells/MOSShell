"""DoloresAgent — a dsh AgentPreset declared in code, run as one live session.

The class is the declaration (its ``preset`` and docstring); an instance is one session.
``steer`` drives one natural-language turn and returns that turn's answer; ``cancel``
interrupts the turn in flight and injects the reason. Reads (state, events, history) are
pulled from ``session`` — the CAP mirrors only the driving verbs.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path

from typing_extensions import Self

from ghoshell_moss.agents.blueprint.agentic_class import (
    AgentMethodUnavailableError,
    AgentRecursionError,
    in_agent_execution,
)
from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection
from ghoshell_moss.deepseek_harness.v0_2_0.agent import DshAgentSession, message_text
from ghoshell_moss.ghosts.dolores.agent.runtime import AgentRuntime, close_carrier
from ghoshell_moss.message import Message

__all__ = ["DoloresAgent"]

logger = logging.getLogger(__name__)

_DEFAULT_CANCEL_REASON = "the caller cancelled this turn"
_UNSET: object = object()


class DoloresAgent(CAP):
    """One dsh AgentPreset, declared in code; an instance is one session.

    Subclass and declare the preset id (``preset``); the class docstring is the preset's
    description. The other fields are instantiation defaults — override them per instance.
    ``title`` names the session on the dsh side; empty falls back to ``module.Class``.

    Driving is ``steer``, ``inject`` and ``cancel``:

    - ``steer(message)`` sends one turn and returns its final answer. ``str`` and
      ``list[Message]`` are accepted; the turn is strictly one.
    - ``inject(message)`` puts context into the session **without running a turn**; the next
      ``steer`` claims it first. Use it to lay down a role or a public log, then ask once.
    - ``cancel(reason)`` interrupts the turn in flight and injects the reason, so the model
      knows why it was cut off. Cancelling the calling task does the same.

    Compose agents with ordinary Python — loops, conditions, data flow — instead of harness
    team/workflow components::

        async with StandardAgent() as planner, MinimalAgent() as worker:
            plan = await planner.steer("split this into steps")
            for step in plan.splitlines():
                answer = await worker.steer(step)

    ``session`` is the read handle (state, events, history); ``connection`` is the dsh
    connection behind it, for plugin methods that need one. ``close`` (or ``async with``)
    archives and destroys the session; a borrowed ``session_id`` is only detached.
    """

    preset: str = ""
    workspace: str | Path | None = None
    readonly: bool = True
    model: str = ""
    effort: str = ""
    timeout: float | None = 600.0
    archive: bool = True
    session_id: str = ""
    title: str = ""

    def __init__(
        self,
        *,
        workspace: str | Path | None = None,
        readonly: bool | None = None,
        model: str | None = None,
        effort: str | None = None,
        timeout: float | None | object = _UNSET,
        archive: bool | None = None,
        session_id: str = "",
        title: str | None = None,
    ) -> None:
        if in_agent_execution():
            raise AgentRecursionError(
                f"{type(self).__name__} cannot be constructed inside an agent call: "
                "build agents outside __run__/debug, or hold an instance"
            )
        if workspace is not None:
            self.workspace = workspace
        if readonly is not None:
            self.readonly = readonly
        if model is not None:
            self.model = model
        if effort is not None:
            self.effort = effort
        if timeout is not _UNSET:
            self.timeout = timeout  # type: ignore[assignment]
        if archive is not None:
            self.archive = archive
        if session_id:
            self.session_id = session_id
        if title is not None:
            self.title = title
        self._runtime: AgentRuntime | None = None
        self._session: DshAgentSession | None = None
        self._open_lock = asyncio.Lock()
        self._closed = False

    # -- lifecycle ------------------------------------------------------- #

    async def __aenter__(self) -> Self:
        await self._ensure_session()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Archive and destroy the session; idempotent. A borrowed session is only detached."""
        if self._closed:
            return
        self._closed = True
        carrier, runtime = self._session, self._runtime
        self._session = None
        self._runtime = None
        if carrier is not None:
            await close_carrier(carrier, archive=self.archive and not self.session_id)
        if runtime is not None:
            with contextlib.suppress(Exception):
                await runtime.aclose()

    # -- reads ----------------------------------------------------------- #

    @property
    def session(self) -> DshAgentSession:
        """The read handle — state and event hooks. History lives on ``engine_session``."""
        if self._session is None:
            raise RuntimeError("DoloresAgent: no live session yet — steer() or `async with` first")
        return self._session

    async def connection(self) -> DshConnection:
        """The dsh connection behind this agent — the door for plugin method calls."""
        return await self._ensure_runtime().connection()

    # -- driving --------------------------------------------------------- #

    async def steer(
        self,
        message: str | list[Message],
        *,
        timeout: float | None | object = _UNSET,
    ) -> str:
        """Send one natural-language turn and return its final answer.

        A stale turn is cancelled first: this steer is the only current turn. Cancelling
        the caller interrupts the session and injects the reason.
        """
        carrier = await self._ensure_session()
        text = _text_of(message)
        limit = self.timeout if timeout is _UNSET else timeout
        await carrier.engine_session.cancel()
        try:
            result = await carrier.engine_session.run(
                text, mode="steer", timeout=limit  # type: ignore[arg-type]
            )
        except asyncio.CancelledError as exc:
            reason = str(exc) or f"{type(self).__name__}.steer was cancelled by the caller"
            with contextlib.suppress(Exception):
                await asyncio.shield(self.cancel(reason))
            raise
        except asyncio.TimeoutError:
            with contextlib.suppress(Exception):
                await asyncio.shield(self.cancel("the turn timed out"))
            raise
        if not _turn_opened_by(result.events, text):
            raise AgentMethodUnavailableError(
                "DoloresAgent: the turn was not opened by this message — "
                "another writer spoke into the session"
            )
        return result.final_response or ""

    async def inject(self, message: str | list[Message]) -> None:
        """Put a message into the session log without waking the model.

        dsh claims it at the next step boundary, in arrival order and before the steer
        message that opens the turn — so context can be laid down (a role, a public log)
        and then one ``steer`` runs the turn with all of it already in view. Inject while
        the session is idle; a running turn would claim it into its own next step.
        """
        carrier = await self._ensure_session()
        await carrier.engine_session.inject(_text_of(message), wait="accepted")

    async def cancel(self, reason: str = "") -> None:
        """Interrupt the turn in flight and inject the reason into the session."""
        carrier = self._session
        if carrier is None:
            return
        await carrier.cancel(reason or _DEFAULT_CANCEL_REASON)

    # -- internals ------------------------------------------------------- #

    def _ensure_runtime(self) -> AgentRuntime:
        if self._closed:
            raise RuntimeError("DoloresAgent: this agent is closed")
        if self._runtime is None:
            self._runtime = AgentRuntime()
        return self._runtime

    async def _ensure_session(self) -> DshAgentSession:
        if self._session is not None:
            return self._session
        async with self._open_lock:
            if self._session is not None:
                return self._session
            runtime = self._ensure_runtime()
            carrier = await runtime.open_session(
                workspace=self.workspace,
                preset=self.preset,
                readonly=self.readonly,
                title=self.title or f"{type(self).__module__}.{type(self).__name__}",
                name=type(self).__name__,
                model=self.model,
                effort=self.effort,
                session_id=self.session_id,
            )
            self._session = carrier
            return carrier


def _turn_opened_by(events: list[object], text: str) -> bool:
    """Whether this turn's own input carries the message — the only ownership proof the wire
    offers today (session/prompt returns no message id)."""
    needle = " ".join(text.split())[:80]
    if not needle:
        return True
    for event in events:
        try:
            if getattr(getattr(event, "meta", None), "type", "") != "user/message":
                continue
            blocks = (getattr(event, "data", None) or {}).get("content") or []
            content = " ".join(
                str(block.get("text") or "") for block in blocks if isinstance(block, dict)
            )
        except Exception:  # an unreadable event is simply not our proof
            continue
        if needle in " ".join(content.split()):
            return True
    return False


def _text_of(message: str | list[Message]) -> str:
    if isinstance(message, str):
        text = message
    else:
        text = "\n".join(part for part in (message_text(item) for item in message) if part)
    if not text.strip():
        raise ValueError("DoloresAgent.steer: the message carries no text")
    return text
