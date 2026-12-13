"""The Dolores open-box CAP surface — one import for the ghost's code space.

Definitions live beside their mechanisms (``mindset``, ``agent``); this module only re-exports
them, so a ghost-home manifest stays one line and a CAP scan sees every open-box class.
"""

from ghoshell_moss.ghosts.dolores.agent import DoloresAgent, DoloresAgentClass
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationMeta
from ghoshell_moss.ghosts.dolores.emanation.kinds.explorer import ExplorerEmanation
from ghoshell_moss.ghosts.dolores.emanation.kinds.steward import StewardEmanation
from ghoshell_moss.ghosts.dolores.emanation.kinds.worker import WorkerEmanation
from ghoshell_moss.ghosts.dolores.mindset.caps import WhenMindflowIdle

__all__ = [
    "DoloresAgent",
    "DoloresAgentClass",
    "EmanationMeta",
    "ExplorerEmanation",
    "StewardEmanation",
    "WhenMindflowIdle",
    "WorkerEmanation",
]
