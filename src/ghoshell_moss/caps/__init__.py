"""The cap vocabulary — the abstract caps a code space can import from its manifest.

Only base classes belong here: a family is something a scan can be asked about. Concrete
capabilities live in the space itself, and tools that are not caps (a plan, an agent) are
imported from their own module by whoever needs them.
"""

from .model_func import ModelFunc
from .skill import Skill

__all__ = [
    "ModelFunc",
    "Skill",
]
