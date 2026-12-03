"""The shipped emanation kinds — the aggregate a ghost's ``openbox.py`` star-imports.

Declare a module-level ``EmanationMeta`` here — or import one from a module under this package —
and every ghost home that star-imports this aggregate picks it up at boot, with no change on the
ghost side.

``worker`` is the first shipped kind: a parallel developer bound to one directory. The rest are
still declarations in the ghost's own home, or not built yet.
"""

from .worker import worker

__all__ = ["worker"]
