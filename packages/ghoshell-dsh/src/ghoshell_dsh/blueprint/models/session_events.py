"""
dsh session events — the envelope container and the strongly typed wrappers for DeepSeek
Harness session events.

Two layers, mirroring Topic / TopicMeta / TopicModel in `core/concepts/topic.py`:

- `SessionEvent` (Topic): the envelope container, `meta` plus `data` (a bare dict), which does
  not blow up on an unknown event.
- `SessionEventMeta` (TopicMeta): metadata reusable across envelopes, not copied per event.
- `SessionEventModel` (TopicModel): the strongly typed base class for a concrete event. A
  subclass declares its discriminator through `event_type()`; `from_session_event(event)`
  checks the event name first and returns None without touching data when it does not match,
  validating `data` into typed fields only when it does.

Every merge-extensible discriminator (type/kind/role/status) is `str | Literal` so plugins can
extend it: an unknown variant produces no ValidationError and is left to the consumer to handle
as it sees fit.

The events come from dsh `packages/core/session/src/types.ts`'s `SessionEventMap` (thirteen
kinds), and the payload types from `packages/llm/llm/src/message.ts` and `types.ts`.

The maintenance conclusion against dsh `0.1.5-rc.2` (2026-09-19): both sides have thirteen,
and the difference is two out, two in —

- This model has an extra `assistant/chunk`: dsh 0.1.5 renamed it to `assistant/attempt`
  (`{turn, step, stream: AssistantStreamRecord[]}`, one durable record per attempt). The
  per-token live stream is not in the session log at all — it is the process-local
  `assistant-stream` frame, which the launcher synthesises into `assistant/chunk` and feeds in.
  This is a synthesised artifact, not a stale name one version behind.
- This model has an extra `todo/write`: dsh 0.1.5 moved it out of the core and no longer emits
  it (old logs may still carry it).
- This model lacks `assistant/attempt` and `system/message` (surface node events added in
  0.1.5): the ghost consumes neither, so they will be modelled when something needs them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "AgentCancelCause",
    "AssistantChunk",
    "AssistantMessageEvent",
    "ContentBlock",
    "ContextSnapshotSection",
    "EpochHeader",
    "FinishReason",
    "LlmCallConfig",
    "LlmCallConfigAdapterDefaults",
    "LlmFailure",
    "Message",
    "MessageSource",
    "RequestContext",
    "RequestContextEvent",
    "RequestHeader",
    "SessionEndSeed",
    "SessionEvent",
    "SessionEventMeta",
    "SessionEventModel",
    "StepEnd",
    "StepStart",
    "StreamChunk",
    "SurfaceOp",
    # discriminated unions and supporting types
    "SurfaceReplace",
    "TodoItem",
    "TodoWrite",
    "TokenUsage",
    "ToolCallEvent",
    "ToolResultError",
    "ToolResultEvent",
    "ToolSchema",
    "TurnEnd",
    "TurnEndReason",
    # the thirteen concrete events
    "TurnStart",
    "UserMessageEvent",
]


class SurfaceReplace(BaseModel):
    """The replace form of surfaceOp: this node replaces the surface nodes in the [start, end] range."""

    model_config = ConfigDict(extra="allow")

    op: Literal["replace"] = Field(default="replace")
    start: int = Field(default=0)
    end: int = Field(default=0)


# A plain 'append', or the replace structure; unknown strings are tolerated for forward compatibility.
SurfaceOp = Union[str, SurfaceReplace]


class SessionEventMeta(BaseModel):
    """Metadata reusable across envelopes (TopicMeta). A concrete event holds a reference to it
    rather than copying it per event."""

    model_config = ConfigDict(extra="allow")

    type: str = Field(default="", description="the event type, that is, the discriminator.")
    seq: int = Field(default=0, description="a monotonically increasing number within the session.")
    time: int = Field(default=0, description="Unix epoch, milliseconds.")
    ignorable: bool | None = Field(
        default=None,
        description="when true, a reader meeting an unknown type may safely skip this event.",
    )
    surfaceOp: SurfaceOp | None = Field(
        default=None,
        description="carried only by surface events (user/message, assistant/message, tool/result).",
    )
    sourceEventSeqs: list[int] | None = Field(
        default=None,
        description="the seqs of the source events a surface event refers to.",
    )


class SessionEvent(BaseModel):
    """The envelope container (Topic). It carries the whole event and keeps `data` as a bare
    dict, unparsed."""

    model_config = ConfigDict(extra="allow")

    meta: SessionEventMeta = Field(default_factory=SessionEventMeta)
    data: dict = Field(
        default_factory=dict, description="the typed payload, kept as-is: the blueprint does not interpret it."
    )


class SessionEventModel(BaseModel, ABC):
    """The strongly typed base class for a concrete event (TopicModel). A subclass declares its
    discriminator through `event_type()`."""

    model_config = ConfigDict(extra="allow")

    meta: SessionEventMeta = Field(default_factory=SessionEventMeta)

    @classmethod
    @abstractmethod
    def event_type(cls) -> str:
        """Define the event's discriminator."""
        pass


# ---- discriminated unions and supporting types ---- #


class ContentBlock(BaseModel):
    """A merge-extensible content block. `type` is `str | Literal` so plugins can extend it."""

    model_config = ConfigDict(extra="allow")

    type: str | Literal["text", "reasoning", "image", "tool-call", "tool-result"] = Field(
        default="text",
        description="the content block type, that is, the discriminator.",
    )
    text: str | None = None
    # image
    attachment: dict[str, Any] | None = None
    # tool-call
    id: str | None = None
    name: str | None = None
    arguments: str | None = None
    # tool-result
    toolCallId: str | None = None
    content: list[ContentBlock] | None = None
    isError: bool | None = None


class ContextSnapshotSection(BaseModel):
    """One named section inside a snapshot-form context."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(default="")
    text: str = Field(default="")


class TokenUsage(BaseModel):
    """The token accounting of one model call. The counts are disjoint: input means uncached input."""

    model_config = ConfigDict(extra="allow")

    inputTokens: int = 0
    outputTokens: int = 0
    cacheReadTokens: int | None = None
    cacheWriteTokens: int | None = None
    reasoningTokens: int | None = None


class LlmFailure(BaseModel):
    """A serialisable fact about a provider or transport failure."""

    model_config = ConfigDict(extra="allow")

    message: str = Field(default="")
    code: str = Field(default="")
    status: int | None = None
    providerRetryAfterMs: int | None = None
    requestId: str | None = None


class FinishReason(BaseModel):
    """Why the model response stopped. Merge-extensible."""

    model_config = ConfigDict(extra="allow")

    kind: str | Literal["stop", "tool-calls", "max-tokens", "aborted", "error"] = Field(
        default="stop",
    )
    failure: LlmFailure | None = None


class MessageSource(BaseModel):
    """Where a message (or injected content) came from. Merge-extensible kind."""

    model_config = ConfigDict(extra="allow")

    kind: str | Literal["user", "plugin", "model", "tool"] = Field(default="user")
    # plugin kind + ContextFormed
    plugin: str | None = None
    form: str | None = None
    sections: list[ContextSnapshotSection] | None = None
    summary: str | None = None
    # model kind
    provider: str | None = None
    model: str | None = None
    replayState: Any | None = None
    # tool kind
    callId: str | None = None


class StreamChunk(BaseModel):
    """A raw stream chunk as the adapter emits it. Merge-extensible type."""

    model_config = ConfigDict(extra="allow")

    type: str | Literal[
        "block-start",
        "text-delta",
        "reasoning-delta",
        "tool-call-delta",
        "block-end",
        "usage",
        "finish",
    ] = Field(default="text-delta")
    index: int | None = None
    blockType: str | None = None
    text: str | None = None
    id: str | None = None
    name: str | None = None
    argumentsDelta: str | None = None
    block: ContentBlock | None = None
    usage: TokenUsage | None = None
    reason: FinishReason | None = None
    replayState: Any | None = None


class Message(BaseModel):
    """The unified message representation, used for all three payloads: user/assistant/tool-result."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(default="")
    role: str | Literal["system", "user", "assistant"] = Field(default="user")
    content: list[ContentBlock] = Field(default_factory=list)
    source: MessageSource = Field(default_factory=MessageSource)


class TodoItem(BaseModel):
    """One item of the agent todo list; the whole list is last-write-wins."""

    model_config = ConfigDict(extra="allow")

    content: str = Field(default="")
    status: str | Literal["pending", "in_progress", "completed"] = Field(default="pending")


class AgentCancelCause(BaseModel):
    """Why an active agent driver was cancelled."""

    model_config = ConfigDict(extra="allow")

    kind: str | Literal["user", "parent", "hook", "disposed", "legacy"] = Field(default="user")
    reason: str | None = None


class TurnEndReason(BaseModel):
    """Why a turn ended. Merge-extensible kind."""

    model_config = ConfigDict(extra="allow")

    kind: str | Literal["completed", "aborted", "blocked", "error", "max-tokens", "interrupted"] = Field(
        default="completed",
    )
    reason: AgentCancelCause | None = None
    error: LlmFailure | None = None


class LlmCallConfig(BaseModel):
    """The call configuration of one request."""

    model_config = ConfigDict(extra="allow")

    provider: str = Field(default="")
    model: str = Field(default="")
    reasoningEffort: str | None = None
    temperature: float | None = None
    maxTokens: int | None = None
    stop: list[str] | None = None


class LlmCallConfigAdapterDefaults(BaseModel):
    """The effective configuration fields an exact-model adapter resolves and supplies."""

    model_config = ConfigDict(extra="allow")

    reasoningEffort: bool | None = None
    maxTokens: bool | None = None


class ToolSchema(BaseModel):
    """A tool JSON-schema description sent to the model."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(default="")
    description: str = Field(default="")
    parameters: dict[str, Any] = Field(default_factory=dict)


class EpochHeader(BaseModel):
    """A snapshot of request/header: the call configuration, the system prompt, the tools."""

    model_config = ConfigDict(extra="allow")

    config: LlmCallConfig = Field(default_factory=LlmCallConfig)
    adapterDefaults: LlmCallConfigAdapterDefaults | None = None
    system: str | None = None
    tools: list[ToolSchema] | None = None


class RequestContext(BaseModel):
    """The registration binding metadata of one resolved model route."""

    model_config = ConfigDict(extra="allow")

    provider: str = Field(default="")
    model: str = Field(default="")
    contextWindow: int | None = None


class ToolResultError(BaseModel):
    """An optional internal failure marker inside a tool/result payload."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(default="")
    code: str = Field(default="")


# ---- the thirteen concrete events ---- #


class TurnStart(SessionEventModel):
    turn: int = Field(default=0)

    @classmethod
    def event_type(cls) -> str:
        return "turn/start"


class TurnEnd(SessionEventModel):
    turn: int = Field(default=0)
    reason: TurnEndReason = Field(default_factory=TurnEndReason)

    @classmethod
    def event_type(cls) -> str:
        return "turn/end"


class StepStart(SessionEventModel):
    turn: int = Field(default=0)
    step: int = Field(default=0)

    @classmethod
    def event_type(cls) -> str:
        return "step/start"


class StepEnd(SessionEventModel):
    turn: int = Field(default=0)
    step: int = Field(default=0)

    @classmethod
    def event_type(cls) -> str:
        return "step/end"


class UserMessageEvent(SessionEventModel):
    """user/message — its data is a UserMessage."""

    id: str = Field(default="")
    role: str | Literal["user"] = Field(default="user")
    content: list[ContentBlock] = Field(default_factory=list)
    source: MessageSource = Field(default_factory=MessageSource)

    @classmethod
    def event_type(cls) -> str:
        return "user/message"


class AssistantChunk(SessionEventModel):
    """assistant/chunk — a raw stream chunk."""

    turn: int = Field(default=0)
    step: int = Field(default=0)
    chunk: StreamChunk = Field(default_factory=StreamChunk)

    @classmethod
    def event_type(cls) -> str:
        return "assistant/chunk"


class AssistantMessageEvent(SessionEventModel):
    """assistant/message — the assembled assistant message, plus optional usage."""

    turn: int = Field(default=0)
    step: int = Field(default=0)
    message: Message = Field(default_factory=Message)
    usage: TokenUsage | None = None

    @classmethod
    def event_type(cls) -> str:
        return "assistant/message"


class ToolCallEvent(SessionEventModel):
    """tool/call — the model requests one tool call."""

    turn: int = Field(default=0)
    step: int = Field(default=0)
    callId: str = Field(default="")
    name: str = Field(default="")
    arguments: str = Field(default="")

    @classmethod
    def event_type(cls) -> str:
        return "tool/call"


class ToolResultEvent(SessionEventModel):
    """tool/result — the completion of one tool call.

    The dsh payload's `data.meta` (the tool's private presentation payload) shares its name with
    the envelope's `meta`, so it is renamed `tool_meta` and carried over by an override here,
    leaving the base class's envelope meta clean.
    """

    turn: int = Field(default=0)
    step: int = Field(default=0)
    message: Message = Field(default_factory=Message)
    error: ToolResultError | None = None
    tool_meta: Any | None = Field(
        default=None,
        description="the tool's private presentation payload (data.meta), opaque to the core.",
    )

    @classmethod
    def event_type(cls) -> str:
        return "tool/result"


class TodoWrite(SessionEventModel):
    """todo/write — a whole-list snapshot, log-only."""

    todos: list[TodoItem] = Field(default_factory=list)

    @classmethod
    def event_type(cls) -> str:
        return "todo/write"


class RequestHeader(SessionEventModel):
    """request/header — the complete header of the next request, log-only."""

    header: EpochHeader = Field(default_factory=EpochHeader)
    reason: str | Literal["initial", "resume", "change"] = Field(default="initial")

    @classmethod
    def event_type(cls) -> str:
        return "request/header"


class RequestContextEvent(SessionEventModel):
    """request/context — routing metadata, recorded when the route or the capacity changes, log-only."""

    provider: str = Field(default="")
    model: str = Field(default="")
    contextWindow: int | None = None

    @classmethod
    def event_type(cls) -> str:
        return "request/context"


class SessionEndSeed(SessionEventModel):
    """session/end-seed — marks the end of the constructor seed; the payload is empty."""

    @classmethod
    def event_type(cls) -> str:
        return "session/end-seed"
