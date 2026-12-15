"""The shipped emanation kinds — the aggregate a ghost's ``openbox.py`` star-imports.

Declare a module-level ``EmanationMeta`` here — or import one from a module under this package —
and every ghost home that star-imports this aggregate picks it up at boot, with no change on the
ghost side.

``explorer`` is the research line with a desk of its own. ``worker`` and ``steward`` are being
reworked: their modules stay in this package, but nothing ships them until the redo lands.
"""

from .explorer import explorer

__all__ = ["explorer"]
