"""
The SDK JSON-RPC protocol types (sdk/protocol/src/types.ts).

Three request/result pairs plus four server→client notification payloads. Independent of the
apiproxy web surface, this is dsh SDK's out-of-process stdio protocol (serverInfo.name is always
deepseek-harness-sdk-runtime).

Type names carry an `Sdk` prefix to disambiguate them from the apiproxy surface
(session.prompt's SessionPromptParams).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .events import SubagentStopReason
from .session_events import ContentBlock, SessionEvent

__all__ = [
    "SdkInitializeParams",
    "SdkInitializeResult",
    "SdkRunStatus",
    "SdkServerInfo",
    "SdkSessionEventNotification",
    "SdkSessionPromptParams",
    "SdkSessionPromptResult",
    "SdkSessionStatusNotification",
    "SdkSubagentFinishedNotification",
    "SdkSubagentStartedNotification",
]

SdkRunStatus = Literal["ok", "error"]


class SdkServerInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str = Field(default="deepseek-harness-sdk-runtime")
    version: str = Field(default="")


class SdkInitializeParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    cwd: str = Field(default="")
    provider: str = Field(default="")
    model: str = Field(default="")
    maxTokens: int | None = Field(default=None)


class SdkInitializeResult(BaseModel):
    model_config = ConfigDict(extra="allow")
    serverInfo: SdkServerInfo = Field(default_factory=SdkServerInfo)


class SdkSessionPromptParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    contentBlocks: list[ContentBlock] = Field(default_factory=list)


class SdkSessionPromptResult(BaseModel):
    model_config = ConfigDict(extra="allow")
    messageId: str = Field(default="")


class SdkSessionEventNotification(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    event: SessionEvent = Field(default_factory=SessionEvent)


class SdkSessionStatusNotification(BaseModel):
    model_config = ConfigDict(extra="allow")
    sessionId: str = Field(default="")
    status: str | Literal["idle", "running"] = Field(default="idle")


class SdkSubagentStartedNotification(BaseModel):
    model_config = ConfigDict(extra="allow")
    parentSessionId: str = Field(default="")
    childSessionId: str = Field(default="")


class SdkSubagentFinishedNotification(BaseModel):
    model_config = ConfigDict(extra="allow")
    provider: str = Field(default="")
    agentId: str = Field(default="")
    parentSessionId: str = Field(default="")
    childSessionId: str = Field(default="")
    status: SdkRunStatus | str = Field(default="ok")
    stopReason: SubagentStopReason | str = Field(default="completed")
    lastAssistantMessage: list[ContentBlock] | None = Field(default=None)
