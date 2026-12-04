"""
The agentPreset domain — dsh's agent composition declarations, read-only.

Mirrors the ``agentPresets/list`` and ``agentPresets/read`` verbs of
``@deepseek-ai/dsh-agent-preset-registry`` (Typert Remote, the 0.2.0 generation).

A preset is dsh's **composition declaration**: it decides which plugins, tools and instructions
make up a session, which is why the first step of creating an agent in the interface is picking
one. It is not a model and not a workspace — those belong to ``session/selectModel`` and
``workspace/*`` respectively, and do not belong in here.

``agentPresets/select`` swaps the preset on an existing session (and requires that the session
has not started talking yet); this generation has no consumer for it, so it is not modelled;
add ``AgentPresetSelectParams`` when one appears.

All three shapes are a **read face**: the declarations come from the deployment's preset files,
and the client does not change them.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "AgentPresetDocument",
    "AgentPresetRoster",
    "AgentPresetRow",
]


class AgentPresetRow(BaseModel):
    """One row of the roster — the summary of a declaration as a client sees it."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(default="", description="the stable identifier; also the fallback display name.")
    isDefault: bool = Field(
        default=False,
        description=(
            "whether a session that names no preset composes this one. A deployment usually has "
            "exactly one true."
        ),
    )
    name: str | None = Field(default=None, description="the display name the preset publishes itself.")
    description: str | None = Field(default=None, description="one sentence on what it suits.")
    broken: str | None = Field(
        default=None,
        description=(
            "why it cannot compose a session; None when it can. A broken declaration stays in the "
            "roster — disappeared and broken are two different things, and a client must be able "
            "to tell them apart."
        ),
    )


class AgentPresetRoster(BaseModel):
    """Every declaration this deployment currently offers, **the ones that failed to activate
    included**."""

    model_config = ConfigDict(extra="allow")

    presets: list[AgentPresetRow] = Field(
        default_factory=list, description="in the deployment's declaration order."
    )


class AgentPresetDocument(BaseModel):
    """One preset's composition, already rendered into readable text."""

    model_config = ConfigDict(extra="allow")

    agentPreset: str = Field(default="", description="which preset this composition belongs to.")
    content: str = Field(
        default="",
        description=(
            "the declared list of sub-plugins, rendered as entry-list YAML "
            "(``!!js`` expressions kept verbatim)."
        ),
    )
    name: str | None = Field(default=None, description="the display name.")
    description: str | None = Field(default=None, description="one sentence of description.")
