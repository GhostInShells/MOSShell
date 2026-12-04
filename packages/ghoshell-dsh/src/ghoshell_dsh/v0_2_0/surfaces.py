"""Driving surfaces for dsh — two narrow projections injected into a sandbox.

Approach two (code reflection): methods return codified pydantic value models, never
dict-ified. These BaseModels are reflected into the prompt as an ``<attr>`` block, together
with this module, by the Reflector / ``moss codex get-interface`` — so a model reads the
field structure without importing anything. That is the point of codifying the protocol:
the schema comes from reflection instead of a hand-built dict protocol (approach one).

The narrow projection's boundary is *which methods are exposed*, not the shape of what they
return: raw client / http / token / config plumbing stays hidden. Each surface binds one
live object:
- ``DshConnectionSurface`` → injected into ``async def run(connection)`` (the management face)
- ``DshSessionSurface``    → injected into ``async def run(session)``    (the driving face)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ghoshell_dsh.v0_2_0.session import DshRunResult
from ghoshell_dsh.v0_2_0.types.nouns import WorkspaceView
from ghoshell_dsh.v0_2_0.types.presets import (
    AgentPresetDocument,
    AgentPresetRoster,
)
from ghoshell_dsh.v0_2_0.types.session_events import (
    Message,
    SessionEvent,
    TokenUsage,
)
from ghoshell_dsh.v0_2_0.types.sessions import (
    ModelCatalog,
    ModelSelection,
    PromptContentPart,
    SessionCancelValue,
    SessionCreateParams,
    SessionCreateValue,
    SessionForkValue,
    SessionListParams,
    SessionListValue,
    SessionPromptValue,
    SessionRenameValue,
    SessionSelectModelValue,
    SessionSummary,
)

if TYPE_CHECKING:
    from ghoshell_dsh.v0_2_0.launcher import DshConnection
    from ghoshell_dsh.v0_2_0.session import DshSession

__all__ = ["DshConnectionSurface", "DshSessionSurface"]


def _content(content: str | list[PromptContentPart]) -> list[PromptContentPart]:
    """str → ``[{type:text, text}]``; a list passes through (mirrors DshSession._normalize_content)."""
    if isinstance(content, str):
        return [PromptContentPart(type="text", text=content)]
    return list(content)


class DshConnectionSurface:
    """The connection-level management face — list workspaces/sessions, create a session, read
    the model catalog and the preset declarations.

    Only management verbs are exposed; raw client / http / token / config is never passed through.
    """

    def __init__(self, connection: DshConnection) -> None:
        self._connection = connection

    async def workspaces(self) -> list[WorkspaceView]:
        """List workspaces known to this dsh connection."""
        return await self._connection.workspaces()

    async def sessions(self) -> list[SessionSummary]:
        """List sessions (session/list)."""
        value = await self._connection.client.call(
            "session/list",
            SessionListParams(),
            SessionListValue,
            args_key="_request",
        )
        return value.items

    async def create_session(
        self,
        *,
        cwd: str | None = None,
        agent_preset: str | None = None,
    ) -> SessionCreateValue:
        """Create a new session; returns SessionCreateValue(sessionId, agentPreset)."""
        return await self._connection.client.session_create(
            SessionCreateParams(cwd=cwd, agentPreset=agent_preset)
        )

    async def model_catalog(self) -> ModelCatalog:
        """Session model catalog: default + routableProviders + groups + failures."""
        return await self._connection.client.call(
            "session/modelCatalog", None, ModelCatalog, args_key=None
        )

    async def presets(self) -> AgentPresetRoster:
        """The agent presets this deployment supplies (agentPresets/list)."""
        return await self._connection.client.agent_presets()

    async def preset(self, agent_preset: str) -> AgentPresetDocument:
        """One preset's composition, rendered for reading (agentPresets/read)."""
        return await self._connection.client.agent_preset(agent_preset)


class DshSessionSurface:
    """The session-level driving face — one turn's run/cancel, history, fork/rename/select-model.

    Bound to a single session; methods take plain arguments (the facade fills sessionId
    underneath) and return codified value models. run() is the basic primitive for looping
    over a session.
    """

    def __init__(self, session: DshSession) -> None:
        self._session = session

    @property
    def session_id(self) -> str:
        """The dsh session id this surface is bound to."""
        return self._session.session_id

    async def run(
        self,
        content: str | list[PromptContentPart],
        *,
        mode: str = "queue",
        timeout: float | None = None,
    ) -> DshRunResult:
        """Single-turn loop primitive: prompt, then wait for the turn to end.

        Returns DshRunResult(session_id, final_response, finish_reason, events).
        ``cancel()`` interrupts an in-flight run. :param timeout: seconds; None = wait forever.
        """
        return await self._session.run(content, mode=mode, timeout=timeout)

    async def prompt(
        self,
        content: str | list[PromptContentPart],
        *,
        mode: str = "queue",
        client_timezone: str | None = None,
    ) -> SessionPromptValue:
        """Fire-and-return prompt (does not wait for the turn to end); returns accepted."""
        return await self._session.prompt(
            content=_content(content), mode=mode, client_timezone=client_timezone
        )

    async def cancel(self) -> SessionCancelValue:
        """Interrupt an in-flight turn, keeping queued work; makes a pending run() settle."""
        return await self._session.cancel()

    async def history(
        self,
        *,
        before_seq: int | None = None,
        max_messages: int | None = None,
    ) -> list[SessionEvent]:
        """Read one page of session events backwards from the follow cursor (session/page)."""
        return await self._session.history(before_seq=before_seq, max_messages=max_messages)

    async def surface_messages(self) -> list[Message]:
        """Model-visible surface projection (user/assistant/tool-result, compact replace applied)."""
        return await self._session.surface_messages()

    async def instruction(self) -> str | None:
        """Current assembled system prompt / instruction."""
        return await self._session.instruction()

    async def fork(self, *, at_seq: int | None = None) -> SessionForkValue:
        """Fork this session at a seq; returns the new sessionId."""
        return await self._session.fork(at_seq=at_seq)

    async def rename(self, *, title: str) -> SessionRenameValue:
        """Rename this session."""
        return await self._session.rename(title=title)

    async def select_model(
        self,
        *,
        provider: str,
        model: str,
        reasoning_effort: str | None = None,
    ) -> SessionSelectModelValue:
        """Select provider/model (and optional reasoning effort) for this session."""
        return await self._session.select_model(
            provider=provider, model=model, reasoning_effort=reasoning_effort
        )

    async def model_selection(self, *, force: bool = False) -> ModelSelection:
        """Current selected model (provider/model/reasoningEffort)."""
        return await self._session.model_selection(force=force)

    async def cwd(self, *, force: bool = False) -> str | None:
        """Session working directory (constant once created)."""
        return await self._session.cwd(force=force)

    async def agent_preset(self, *, force: bool = False) -> str | None:
        """Session agentPreset (running mode, set at creation)."""
        return await self._session.agent_preset(force=force)

    @property
    def running(self) -> bool:
        """Whether the dsh agent is currently running a turn (live status mirror)."""
        return self._session.running

    @property
    def token_usage(self) -> TokenUsage:
        """Cumulative token usage for this session."""
        return self._session.token_usage

    async def when_idle(self) -> None:
        """Wait until the agent is idle (already idle returns immediately)."""
        await self._session.when_idle()

    async def when_running(self) -> None:
        """Wait until the agent is running (already running returns immediately)."""
        await self._session.when_running()
