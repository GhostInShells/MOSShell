"""
The dsh 0.1.5 remote stream frame face: `/api/remote.mux` transport frames plus
`$events` logical-stream downlink frames.

Mirrors dsh-api-gateway's stream-protocol.ts. One physical WS (`/api/remote.mux`) multiplexes
logical streams: the client opens one with `{type:'open', streamId, endpoint, payload}` and the
server answers `{type:'item', streamId, value}` / `{type:'error', ...}` / `{type:'end', ...}`.

`$events` is the application-level forwarding stream (endpoint `$events`, payload `{args:{}}`),
and its `item.value` is one of four downlink frames: `ready` (binds clientId) / `emit` (one-way,
positional args) / `waterfall` (needs an answer) / `cancel` (cancels a pending waterfall). The
session event stream (`session/follow`) arrives separately, as an increment of its own.

Frames are modelled as a discriminator `type` plus permissive fields (the same trick
session_events uses for StreamChunk): a consumer dispatches on `.type`, and an unknown variant
does not blow up.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .rpc import RpcError
from .session_events import Message

__all__ = [
    "ApprovalOutcome",
    "ApprovalRequestId",
    "AskUserQuestionAnswer",
    "AskUserQuestionAnswerItem",
    "AskUserQuestionIntent",
    "AskUserQuestionItem",
    "AskUserQuestionOption",
    "QueuedInboxItem",
    "RemoteEventCancel",
    "RemoteEventDownlink",
    "RemoteEventEmit",
    "RemoteEventReady",
    "RemoteEventWaterfall",
    "RemoteStreamEnd",
    "RemoteStreamError",
    "RemoteStreamItem",
    "SubagentStopReason",
    "ToolEventView",
]

ApprovalRequestId = str
ApprovalOutcome = Literal["allowed-once", "rejected", "cancelled", "unavailable"]
SubagentStopReason = Literal["completed", "aborted", "error", "max-tokens", "refusal"]


class AskUserQuestionOption(BaseModel):
    model_config = ConfigDict(extra="allow")

    label: str = Field(default="")
    description: str | None = Field(default=None)


class AskUserQuestionIntent(BaseModel):
    """The presentation intent the caller declares: it changes the rendering, never the protocol."""

    model_config = ConfigDict(extra="allow")

    kind: str | Literal["plan-review"] = Field(default="plan-review")
    approve: str = Field(default="")


class AskUserQuestionItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default="")
    question: str = Field(default="")
    detail: str | None = Field(default=None)
    header: str | None = Field(default=None)
    options: list[AskUserQuestionOption] | None = Field(default=None)
    multiSelect: bool | None = Field(default=None)
    intent: AskUserQuestionIntent | None = Field(default=None)


class AskUserQuestionAnswerItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default="")
    selected: list[str] = Field(default_factory=list)
    custom: str | None = Field(default=None)


class AskUserQuestionAnswer(BaseModel):
    model_config = ConfigDict(extra="allow")

    answers: list[AskUserQuestionAnswerItem] = Field(default_factory=list)


class ToolEventView(BaseModel):
    """The render intent the host computes at emit time; never persisted. `view` is an opaque
    presentation payload."""

    model_config = ConfigDict(extra="allow")

    for_: str | Literal["call", "result"] = Field(default="call", alias="for")
    view: dict[str, Any] | None = Field(default=None)


class QueuedInboxItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default="")
    placement: str | Literal["queued", "steering", "context"] = Field(default="queued")
    message: Message = Field(default_factory=Message)


class RemoteEventReady(BaseModel):
    """The `$events` logical stream's first frame: it binds the clientId (the credential later
    `$events/result` answers carry) plus host facts."""

    model_config = ConfigDict(extra="allow")

    type: Literal["ready"] = "ready"
    clientId: str = Field(default="")
    host: dict[str, Any] = Field(default_factory=dict, description="host facts, e.g. {home: str}")


class RemoteEventEmit(BaseModel):
    """A one-way `$events` notification frame: an application-level cordis event whose args are
    positional."""

    model_config = ConfigDict(extra="allow")

    type: Literal["emit"] = "emit"
    event: str = Field(default="")
    args: list[Any] = Field(default_factory=list)


class RemoteEventWaterfall(BaseModel):
    """A `$events` frame that needs an answer: eventId ties it to `$events/result`, and request
    is a JSON-safe payload."""

    model_config = ConfigDict(extra="allow")

    type: Literal["waterfall"] = "waterfall"
    event: str = Field(default="")
    eventId: str = Field(default="")
    agentId: str = Field(default="")
    request: dict[str, Any] = Field(default_factory=dict)


class RemoteEventCancel(BaseModel):
    """Cancels a pending waterfall (the same eventId)."""

    model_config = ConfigDict(extra="allow")

    type: Literal["cancel"] = "cancel"
    eventId: str = Field(default="")


# The discriminated union of a `$events` logical stream's item.value.
RemoteEventDownlink = RemoteEventReady | RemoteEventEmit | RemoteEventWaterfall | RemoteEventCancel


class RemoteStreamItem(BaseModel):
    """A mux downlink `item` frame: one value of one logical stream."""

    model_config = ConfigDict(extra="allow")

    type: Literal["item"] = "item"
    streamId: str = Field(default="")
    value: Any = Field(
        default=None, description="the $events downlink frame (or a session/follow frame, later)."
    )


class RemoteStreamError(BaseModel):
    """A mux downlink `error` frame: the logical stream failed."""

    model_config = ConfigDict(extra="allow")

    type: Literal["error"] = "error"
    streamId: str = Field(default="")
    error: RpcError | None = Field(default=None)


class RemoteStreamEnd(BaseModel):
    """A mux downlink `end` frame: the logical stream ended normally."""

    model_config = ConfigDict(extra="allow")

    type: Literal["end"] = "end"
    streamId: str = Field(default="")
