"""
Strongly typed data models for the apiproxy interface surface and the SDK protocol.

The data plane (request payloads / response values / error-code enums / stream frames), with
none of the transport or carrier mechanism (RpcId minting / AbortSignal / the four-quadrant
wire-form). Branded types are str, and discriminated unions use str | Literal so they can grow.

Modules are split in dependency order to avoid circular imports:
  rpc (envelope + errors) → nouns (WorkspaceView/JobView) → events (frames) → sessions → sdk;
  presets depends on pydantic alone and forms no cycle with anyone (the agentPreset composition
  declaration read face).
"""

from . import attachments, events, nouns, presets, refs, rpc, sdk, session_state, sessions
from .attachments import *
from .events import *
from .nouns import *
from .presets import *
from .refs import *
from .rpc import *
from .sdk import *
from .session_state import *
from .sessions import *

__all__ = (
    attachments.__all__
    + session_state.__all__
    + rpc.__all__
    + nouns.__all__
    + presets.__all__
    + events.__all__
    + sessions.__all__
    + sdk.__all__
    + refs.__all__
)
