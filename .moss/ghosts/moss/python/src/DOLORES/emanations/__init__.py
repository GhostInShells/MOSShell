"""The ghost's own emanation kinds — scanned by the runtime at boot.

The package root is scanned too, so a declaration re-exported here is already found; add your
own kinds as sibling modules, or import them below.
"""

from ghoshell_moss.ghosts.dolores.emanation.kinds.assistant import assistant
from ghoshell_moss.ghosts.dolores.emanation.kinds.commune import commune
from ghoshell_moss.ghosts.dolores.emanation.kinds.engram import engram
from ghoshell_moss.ghosts.dolores.emanation.kinds.explorer import explorer
from ghoshell_moss.ghosts.dolores.emanation.kinds.fanout import fanout
from ghoshell_moss.ghosts.dolores.emanation.kinds.work import work

__all__ = ["assistant", "commune", "engram", "explorer", "fanout", "work"]
