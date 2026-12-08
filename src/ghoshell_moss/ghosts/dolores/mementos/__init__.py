"""Dolores memento layer — owner registry, branch-scoped control, and the shared view.

Three modules, one concept:

- ``manager`` — opens an owner inside the ghost's memento home;
- ``control`` — binds one owner + one current branch, reads/renders it, and projects it as a
  channel;
- ``view`` — the ``<memento>`` renderer both sides will share.

The layer is deliberately independent of the ego and of emanations: callers bring their own
read/chat/commit hooks, and the manager only knows owner names.
"""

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
    "render_memento",
]
