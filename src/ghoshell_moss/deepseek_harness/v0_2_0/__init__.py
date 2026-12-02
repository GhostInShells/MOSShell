"""The dsh 0.2.0 seam — the node entry, the engine's face, and the channels on top.

The engine lives in ``ghoshell_dsh.v0_2_0``; this package is the MOSS-facing side for
that generation. The parent ``deepseek_harness`` keeps the older implementation, so a
new generation never has to edit the one before it.

Consumers — the ghost's runtime, the hive, ordinary tests — import from here and
nowhere deeper. What is listed below is *this generation's face*, not a mirror of the
engine's module tree: a name is here because MOSS uses it, and importing ``ghoshell_dsh``
directly is how a consumer re-couples itself to a version it does not own.
"""

from ghoshell_dsh.blueprint.anchor import DshSessionAnchor
from ghoshell_dsh.blueprint.models.refs import DshSessionRef
from ghoshell_dsh.blueprint.models.session_events import (
    AgentCancelCause,
    AssistantChunk,
    AssistantMessageEvent,
    ContentBlock,
    RequestHeader,
    SessionEvent,
    SessionEventMeta,
    StepEnd,
    StepStart,
    TokenUsage,
    ToolCallEvent,
    TurnEnd,
    TurnEndReason,
    TurnStart,
)
from ghoshell_dsh.blueprint.models.sessions import (
    ModelCatalog,
    ModelCatalogModel,
    ModelProviderGroup,
    ModelReasoning,
    ModelReasoningEffort,
    SessionSummary,
    SessionState,
)
from ghoshell_dsh.v0_2_0.install import bundle_dir, install_bundle, installed_patch, refresh_bundle
from ghoshell_dsh.v0_2_0.launcher import (
    DshConnection,
    DshConnectionConfig,
    DshExit,
    DshLauncher,
    DshLauncherConfig,
    resolve_dsh_binary,
)
from ghoshell_dsh.v0_2_0.session import DshSession, DshRunResult
from ghoshell_dsh.v0_2_0.trajectory import render_transcript
from ghoshell_dsh.v0_2_0.wire import event_from_dict, event_to_dict, model_from_event, model_to_event

from .agent import DshAgentSession
from .hive import DshHive

__all__ = [
    # a node on this generation
    "DshAgentSession",
    "DshHive",
    # process + connection
    "DshLauncher",
    "DshLauncherConfig",
    "DshConnection",
    "DshConnectionConfig",
    "DshExit",
    "resolve_dsh_binary",
    # installing a plugin bundle into a dsh home
    "bundle_dir",
    "install_bundle",
    "refresh_bundle",
    "installed_patch",
    # one session
    "DshSession",
    "DshRunResult",
    # what a session hands back
    "render_transcript",
    "event_from_dict",
    "event_to_dict",
    "model_from_event",
    "model_to_event",
    "DshSessionRef",
    "DshSessionAnchor",
    "ContentBlock",
    "SessionEvent",
    "SessionEventMeta",
    "StepEnd",
    "StepStart",
    "TurnEnd",
    "TurnEndReason",
    "TurnStart",
    "AgentCancelCause",
    "AssistantMessageEvent",
    "AssistantChunk",
    "RequestHeader",
    "TokenUsage",
    "ToolCallEvent",
    "ModelCatalog",
    "ModelCatalogModel",
    "ModelProviderGroup",
    "ModelReasoning",
    "ModelReasoningEffort",
    "SessionSummary",
    "SessionState",
]
