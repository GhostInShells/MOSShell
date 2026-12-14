"""The shipped emanation kinds — the aggregate a ghost's ``openbox.py`` star-imports.

Declare a module-level ``EmanationMeta`` here — or import one from a module under this package —
and every ghost home that star-imports this aggregate picks it up at boot, with no change on the
ghost side.

``worker`` is a parallel developer bound to one directory; ``steward`` is a long-term keeper
of one ground field. The explorer kind stays in the package but is not shipped from openbox
while its mechanism is under review. The rest are still declarations in the ghost's own home,
or not built yet.
"""

from .steward import steward
from .worker import worker

__all__ = ["steward", "worker"]
