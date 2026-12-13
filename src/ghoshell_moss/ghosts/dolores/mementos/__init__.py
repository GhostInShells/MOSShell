"""Dolores memento layer — owner registry, branch-scoped control, and the shared view.

Four modules, one concept:

- ``manager`` — opens an owner inside the ghost's memento home;
- ``control`` — binds one owner + one current branch, reads/renders it, and projects it as a
  channel;
- ``branch_ground`` — renders one branch's own field, or nothing, from a caller-supplied root;
- ``view`` — the ``<memento>`` renderer both sides will share.

The layer is deliberately independent of the ego and of emanations: callers bring their own
read/chat/commit hooks, and the manager only knows owner names.
"""

from .branch_ground import render_branch_ground
from .control import CommitDigest, MementoControl
from .manager import DOLORES_MEMENTO_ROOT, EGO_OWNER, DoloresMementoManager, FsDoloresMementosProvider
from .view import MementoViewConfig, render_memento

__all__ = [
    "DOLORES_MEMENTO_ROOT",
    "EGO_OWNER",
    "CommitDigest",
    "DoloresMementoManager",
    "FsDoloresMementosProvider",
    "MementoControl",
    "MementoViewConfig",
    "render_branch_ground",
    "render_memento",
]
