"""The cap vocabulary — the abstract caps a code space can import from its manifest.

Only base classes belong here, plus the one concrete capability the shell itself offers:
`MessageBoxScript` is the script-facing manual for the per-ghost message plane (accounts, rooms,
views, roles, notice levels). Concrete capabilities live in the space itself, and tools that
are not caps (a plan, an agent) are imported from their own module by whoever needs them.
"""

from .messagebox import MessageBoxScript
from .model_func import ModelFunc
from .skill import Skill

__all__ = [
    "MessageBoxScript",
    "ModelFunc",
    "Skill",
]
