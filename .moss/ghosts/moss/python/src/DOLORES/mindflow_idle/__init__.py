"""The idle hooks this home offers — the default face of one slot.

`on_idle` installs a hook by address, and `moss codex cap` answers "who is here" by reading
this namespace: the manifest names the families, a home package names the things you can
actually install. So the plan hooks are declared here rather than imported by the manifest
directly — future hooks of this slot belong beside them.
"""

from ghoshell_moss.ghosts.dolores.mindset.plan import Plan, PlanWatch

__all__ = ["Plan", "PlanWatch"]
