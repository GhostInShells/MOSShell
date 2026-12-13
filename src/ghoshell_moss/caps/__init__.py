"""The cap vocabulary — the abstract caps a code space can import from its manifest.

Only base classes belong here, plus the one concrete family helper the shell itself composes:
a family is something a scan can be asked about; `MessageBoxGroup` is the sugar that fixes the
ghost/emanation address convention and builds their channels, so every body does not repeat it.
Concrete capabilities live in the space itself, and tools that are not caps (a plan, an agent)
are imported from their own module by whoever needs them.
"""

from .messagebox import MessageBoxGroup
from .model_func import ModelFunc
from .skill import Skill

__all__ = [
    "MessageBoxGroup",
    "ModelFunc",
    "Skill",
]
