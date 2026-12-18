"""Open-box routines — re-exported so the ghost's code space can load them by home path.

The boot mount still uses the library package paths
(``ghoshell_moss.ghosts.dolores.mindset.routines.journal:JournalRoutine``,
``...routines.features:FeaturesRoutine``); these aliases are the convenience addresses for
``ghost.routines.load``.
"""

from ghoshell_moss.ghosts.dolores.mindset.routines.features import FeaturesRoutine
from ghoshell_moss.ghosts.dolores.mindset.routines.journal import JournalRoutine

__all__ = ["JournalRoutine", "FeaturesRoutine"]
