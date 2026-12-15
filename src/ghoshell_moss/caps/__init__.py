"""The cap vocabulary — the abstract caps a code space can import from its manifest.

Only base classes belong here: `Skill`, `ModelFunc`, `RuntimeFunc` and `MessageBoxScript`.
Concrete capabilities live in the space itself, and tools that are not caps (a plan, an
agent) are imported from their own module by whoever needs them.
"""

from .message_box import MessageBoxScript
from .model_func import ModelFunc
from .runtime_func import RuntimeFunc
from .skill import Skill

__all__ = [
    "MessageBoxScript",
    "ModelFunc",
    "RuntimeFunc",
    "Skill",
]
