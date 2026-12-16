"""The routines this home ships — the default set mounted by ``ghost.routines``.

The boot mount uses the library spec
(``ghoshell_moss.ghosts.dolores.mindset.routines.journal:JournalRoutine``) through
``RoutinesConfig.defaults``; ``openbox.py`` re-exports the same class as the human-facing
alias for ``ghost.routines.load``.
"""

from .openbox import JournalRoutine

__all__ = ["JournalRoutine"]
