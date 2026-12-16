"""Open-box routines — re-exported so the ghost's code space can load them by home path.

The boot mount still uses the library package path
(``ghoshell_moss.ghosts.dolores.mindset.routines.journal:JournalRoutine``); this alias is
the convenience address for ``ghost.routines.load``.
"""

from ghoshell_moss.ghosts.dolores.mindset.routines.journal import JournalRoutine

__all__ = ["JournalRoutine"]
