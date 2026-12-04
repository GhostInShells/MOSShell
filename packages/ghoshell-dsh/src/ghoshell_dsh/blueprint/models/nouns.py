"""
Host-level nouns shared across domains: WorkspaceView / JobView.

WorkspaceView comes from workspace.ts and JobView from jobs.ts. Both are referenced by
sessions, domains and the launcher, so they are declared here first to avoid circular imports.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "JobId",
    "JobView",
    "WorkspaceId",
    "WorkspaceView",
]

WorkspaceId = str
JobId = str


class WorkspaceView(BaseModel):
    """One workspace row: the record projection every workspace.* value carries."""

    model_config = ConfigDict(extra="allow")

    workspaceId: WorkspaceId = Field(default="")
    path: str = Field(default="", description="host-side directory path, normalised via realpath.")
    title: str = Field(default="", description="the display title (defaults to the basename on create).")
    sessionIds: list[str] = Field(
        default_factory=list, description="the sessions that belong here, ordered by hand."
    )
    createdAt: str = Field(default="", description="creation time, ISO-8601.")
    updatedAt: str = Field(default="", description="time of the last change, ISO-8601.")


class JobView(BaseModel):
    """The client-visible view of a background job. The registry's live record never goes on the
    wire; a view is minted fresh for each push."""

    model_config = ConfigDict(extra="allow")

    id: JobId = Field(default="", description="of the form <kind>-N, stable for the job's whole life.")
    kind: str = Field(
        default="", description="the producer kind (bash/pwsh/pty-send/subagent...), an open string."
    )
    label: str = Field(default="", description="a one-line label: the command or a delegate description.")
    status: str | Literal["running", "stopping", "completed", "killed", "failed"] = Field(default="running")
    detail: str | None = Field(default=None, description="kind-specific status detail (an exit code, say).")
    startedAt: int = Field(default=0, description="registration time, epoch ms.")
    finishedAt: int | None = Field(default=None, description="settled time, epoch ms; absent while it lives.")
