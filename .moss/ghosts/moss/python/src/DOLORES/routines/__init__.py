"""The routines this home ships — the default set mounted by ``ghost.routines``.

The boot mount uses the library specs
(``ghoshell_moss.ghosts.dolores.mindset.routines.journal:JournalRoutine`` and
``...routines.features:FeaturesRoutine``) through ``RoutinesConfig.defaults``;
``openbox.py`` re-exports the same classes as human-facing aliases.
"""

from .openbox import FeaturesRoutine, JournalRoutine

__all__ = ["JournalRoutine", "FeaturesRoutine"]
