"""
The apiproxy RPC envelope and its error codes.

This mirrors the abstract contract of dsh `packages/host/apiproxy/src/api/rpc.ts`. The
four-quadrant messages (ClientRequest/ServerResponse/ServerRequest/ClientResponse) are the
physical carrier's shape and do not belong to this data plane; only the shared result wrapper
(RpcResult) and the error-code enum (RpcErrorCode) are modelled here.

The envelope is a thin carrier on a hot path (it passes rpcId/result straight through and
validates nothing), so it is a TypedDict — zero runtime cost, faithful to TS's compile-time
interface — rather than a pydantic model; a consumer validates the payload with the concrete
pydantic model the verb calls for. Branded types are str, and discriminated unions use
str | Literal so they can grow.
"""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

__all__ = [
    "RpcError",
    "RpcErrorCode",
    "RpcResult",
]


# The closed error-code enum (source: RpcErrorCode = keyof RpcErrorDetailsMap, a closed
# error-code union).
RpcErrorCode = Literal[
    "bad-request",
    "cancelled",
    "session-not-found",
    "model-unavailable",
    "session-conflict",
    "invalid-time-zone",
    "workspace-attach-failed",
    "workspace-not-found",
    "workspace-invalid-path",
    "workspace-name-conflict",
    "workspace-move-invalid",
    "directory-unreadable",
    "directory-exists",
    "directory-create-failed",
    "directory-picker-unavailable",
    "agent-preset-read-only",
    "agent-preset-locked",
    "agent-preset-conflict",
    "agent-preset-not-found",
    "agent-preset-invalid",
    # The Remote domain added in 0.2.0 spells codes ``{domain}/{reason}``; they coexist with
    # the hyphenated codes of the apiproxy era above. All three come from 0.2.0's
    # RemoteErrorDetailsMap, and ``not-found`` was verified against 0.2.0-rc.2 for real (reading
    # a preset that does not exist returns details with agentPreset + available).
    "agent-preset/not-found",
    "agent-preset/invalid",
    "agent-preset/locked",
    "agent-busy",
    "attachment-error",
    "queue-item-not-found",
    "steer-unavailable",
    "command-error",
    "unknown-command",
    "settings-rejected",
    "settings-not-exposed",
    "settings-conflict",
    "credential-rejected",
    "model-discovery-failed",
    "title-invalid",
    "fork-unavailable",
    "subagent-parent-unavailable",
    "subagent-not-found",
    "subagent-catalog-diagnostic",
    "subagent-not-resumable",
    "subagent-unauthorized",
    "subagent-delivery-unavailable",
    "internal",
]


class RpcError(TypedDict):
    """The business-failure branch. `details` is the typed diagnostic payload for a given code
    (forty shapes), kept as an opaque dict."""

    code: RpcErrorCode
    message: str
    details: dict[str, Any]


class RpcResult(TypedDict):
    """The business result slot (a discriminated union in TS: {ok:true,value} | {ok:false,error}).

    `value` is the success branch's payload, and each verb's concrete type is modelled in its
    own domain module; a consumer validates `value` with the model the verb calls for. `value`
    and `error` are mutually exclusive.
    """

    ok: bool
    value: NotRequired[Any]
    error: NotRequired[RpcError]
