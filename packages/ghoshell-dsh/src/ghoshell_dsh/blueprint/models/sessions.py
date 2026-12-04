"""
The session domain: the request/response value types of dsh 0.1.5 Remote's session.* verbs,
plus the session nouns.

Mirrors sessions.ts. Every verb gets one model for its params (the request payload) and one for
its value (the response, the success branch); when the value is a bare noun, the noun is used
directly. Branded types are str.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .ids import new_request_id
from .session_events import ContentBlock

__all__ = [
    "ModelCatalog",
    "ModelCatalogFailure",
    "ModelCatalogModel",
    "ModelProviderGroup",
    "ModelReasoning",
    "ModelReasoningEffort",
    "ModelSelection",
    "PromptContentPart",
    "QueueAction",
    "SessionAddress",
    "SessionAttachmentParams",
    "SessionAttachmentValue",
    "SessionCancelParams",
    "SessionCancelValue",
    "SessionCreateParams",
    "SessionCreateValue",
    "SessionForkParams",
    "SessionForkValue",
    "SessionListMetadata",
    # session verb params/value
    "SessionListParams",
    "SessionListValue",
    "SessionPageParams",
    "SessionPageRecord",
    "SessionPageValue",
    "SessionProjectionsBlock",
    "SessionPromptParams",
    "SessionPromptValue",
    "SessionRenameParams",
    "SessionRenameValue",
    "SessionSelectModelParams",
    "SessionPolicy",
    "SessionSelectModelValue",
    "SessionState",
    "SessionSummary",
    "SessionUpdateQueueParams",
    "SessionUpdateQueueValue",
]


class SessionListMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    blank: bool = Field(default=False)
    lastPromptAt: int | None = Field(default=None)


class SessionPolicy(BaseModel):
    """What one session may do, and where.

    Two knobs, because one bit cannot say the useful thing. dsh keeps both as log events on the
    session — durable, replayed on restart, and deliberately **not** surface events, so switching
    permission never enters the transcript and never disturbs the model prefix.

    `sandbox` is where tools may act: `read-only` or `workspace-write`. `danger-full-access` is
    absent by design — full access is the human's to grant, never a ghost's to take, and the
    absence here is the boundary rather than a missing capability.

    `sandboxRoot` is the session's cwd, and that is the whole story of "where": the writable
    boundary is not a workspace property but a session property, fixed when the session was made.
    """

    model_config = ConfigDict(extra="allow")

    sandbox: str | None = Field(default=None, description="`read-only` or `workspace-write`.")
    sandboxRoot: str | None = Field(default=None, description="the directory `workspace-write` may write under.")
    sandboxOverride: str | None = Field(default=None, description="the mode this session itself switched to.")
    approval: str | None = Field(default=None, description="`ask` or `never`.")


class SessionState(BaseModel):
    """A session's state inside the kernel right now — read in-process by the plugin, not a
    mirror pushed along the event stream.

    This is the type an authoritative verdict uses: `running` / `hasPending` come from
    `agent.status` and `agent.inbox.hasPending` on the same machine, on the same clock, with no
    transport in between — so it answers "what is true now", not "what the last event I received
    said".
    """

    model_config = ConfigDict(extra="allow")

    sessionId: str = Field(default="")
    running: bool = Field(default=False, description="whether the agent is running a turn.")
    hasPending: bool = Field(default=False, description="whether input is still queued and unstarted.")
    turn: int | None = Field(
        default=None, description="the turn of the log's last turn/start; None when there is none."
    )
    seq: int | None = Field(default=None, description="the seq of the log's last event; None for an empty log.")
    attached: bool = Field(default=False, description="whether the kernel holds an agent for this session.")
    policy: SessionPolicy | None = Field(
        default=None,
        description=(
            "where it may act (sandbox) and whether a human must approve (approval); "
            "None = not asked."
        ),
    )


class SessionSummary(BaseModel):
    """One session list item (a value.item of session/list). agentPreset is not top-level — it
    arrives with the follow snapshot's header.agentPreset or projections.values.agentPreset."""

    model_config = ConfigDict(extra="allow")

    sessionId: str = Field(default="")
    updatedAt: int = Field(default=0)
    running: bool = Field(default=False)
    blank: bool = Field(default=False)
    parentSessionId: str | None = Field(default=None)
    origin: str | None = Field(default=None)
    cwd: str | None = Field(default=None)
    projections: SessionProjectionsBlock | None = Field(default=None)


class SessionProjectionsBlock(BaseModel):
    """The projection baseline the history's last page carries."""

    model_config = ConfigDict(extra="allow")

    asOfSeq: int = Field(default=-1)
    values: dict[str, Any] = Field(default_factory=dict)


class PromptContentPart(BaseModel):
    """Prompt content as the browser submits it (an image is base64 here; the host later promotes
    it to an attachment ref)."""

    model_config = ConfigDict(extra="allow")

    type: str | Literal["text", "image"] = Field(default="text")
    text: str = Field(default="")
    mediaType: str | None = Field(default=None)
    data: str = Field(default="", description="the image's bytes, base64-encoded.")
    name: str | None = Field(default=None)


class ModelSelection(BaseModel):
    model_config = ConfigDict(extra="allow")

    provider: str = Field(default="")
    model: str = Field(default="")
    reasoningEffort: str | None = Field(default=None)


class ModelReasoningEffort(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default="")
    name: str = Field(default="")
    description: str | None = Field(default=None)


class ModelReasoning(BaseModel):
    model_config = ConfigDict(extra="allow")

    efforts: list[ModelReasoningEffort] = Field(default_factory=list)
    defaultEffort: str | None = Field(default=None)


class ModelCatalogModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default="")
    name: str = Field(default="")
    description: str | None = Field(default=None)
    reasoning: ModelReasoning | None = Field(default=None)


class ModelProviderGroup(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default="")
    name: str = Field(default="")
    models: list[ModelCatalogModel] = Field(default_factory=list)


class ModelCatalogFailure(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default="")
    name: str = Field(default="")
    message: str = Field(default="")


class ModelCatalog(BaseModel):
    """The browser model catalog of session/modelCatalog — default + routableProviders + groups
    + failures.

    ``routableProviders`` is the list of routable provider ids; it replaces the old
    session.models ``routable`` boolean (which meant "the current route can serve it").
    """

    model_config = ConfigDict(extra="allow")

    default: ModelSelection = Field(default_factory=ModelSelection)
    routableProviders: list[str] = Field(default_factory=list)
    groups: list[ModelProviderGroup] = Field(default_factory=list)
    failures: list[ModelCatalogFailure] = Field(default_factory=list)


class QueueAction(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: str | Literal["edit", "remove", "steer"] = Field(default="remove")
    content: list[ContentBlock] | None = Field(default=None)


# ---- the 12 session.* verb params / values ---- #


class SessionListParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    cursor: str | None = Field(default=None)


class SessionListValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    items: list[SessionSummary] = Field(default_factory=list)


class SessionCreateParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    workspaceId: str | None = Field(default=None)
    cwd: str | None = Field(default=None)
    sessionId: str | None = Field(default=None)
    agentPreset: str | None = Field(default=None)


class SessionCreateValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    agentPreset: str | None = Field(default=None)


class SessionAddress(BaseModel):
    """session/page's durable address (kind=session)."""

    model_config = ConfigDict(extra="allow")

    kind: Literal["session"] = Field(default="session")
    sessionId: str = Field(default="")


class SessionPageParams(BaseModel):
    """A request for one page of session/page history, read backwards.

    ``throughSeq`` is the inclusive log cut — the cursor from the follow stream's opening
    snapshot; paging reads backwards (earlier) from it.
    """

    model_config = ConfigDict(extra="allow")

    address: SessionAddress = Field(default_factory=SessionAddress)
    throughSeq: int = Field(default=0)
    beforeSeq: int | None = Field(default=None)
    maxMessages: int | None = Field(default=None)


class SessionPageRecord(BaseModel):
    """One record of session/page: it wraps a flat wire event (parsed via
    SessionEvent.from_dict)."""

    model_config = ConfigDict(extra="allow")

    type: str = Field(default="event")
    event: dict = Field(default_factory=dict)


class SessionPageValue(BaseModel):
    """One page of session/page: records + hasMore."""

    model_config = ConfigDict(extra="allow")

    records: list[SessionPageRecord] = Field(default_factory=list)
    hasMore: bool = Field(default=False)


class SessionSelectModelParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    provider: str = Field(default="")
    model: str = Field(default="")
    reasoningEffort: str | None = Field(default=None)


class SessionSelectModelValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    selected: ModelSelection = Field(default_factory=ModelSelection)


class SessionRenameParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    title: str = Field(default="")


class SessionRenameValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    title: str = Field(default="")
    seq: int = Field(default=0)


class SessionForkParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    atSeq: int | None = Field(default=None)


class SessionForkValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")


class SessionPromptParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    requestId: str = Field(
        default_factory=new_request_id,
        description="client-minted identity persisted on the accepted user message.",
    )
    sessionId: str = Field(default="")
    mode: str | Literal["queue", "steer"] = Field(default="queue")
    content: list[PromptContentPart] = Field(default_factory=list)
    clientTimeZone: str | None = Field(default=None)


class SessionPromptValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    accepted: bool = Field(default=True)
    command: dict[str, Any] | None = Field(default=None, description="the slash-command result slot.")


class SessionAttachmentParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    attachmentId: str = Field(default="")


class SessionAttachmentValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    attachment: dict[str, Any] = Field(default_factory=dict, description="ImageAttachmentRef, opaque.")
    data: str = Field(default="")


class SessionUpdateQueueParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    itemId: str = Field(default="")
    action: QueueAction = Field(default_factory=QueueAction)


class SessionUpdateQueueValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    accepted: bool = Field(default=True)


class SessionCancelParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")


class SessionCancelValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    accepted: bool = Field(default=True)
