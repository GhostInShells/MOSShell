"""Reference Routines — pure-code behaviours that mount through ``ghost.routines``.

These are not kernel mechanisms: they exist to show what a Routine CAP can be, and to be a
loadable sample for verification::

    <ghost.routines:load>ghoshell_moss.ghosts.dolores.mindset.routines:MessageboxWake(
        account="ghost/moss", priority="info")</ghost.routines:load>
"""

from .messagebox_wake import MessageboxWake

__all__ = ["MessageboxWake"]
