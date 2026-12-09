"""ghoshell CLI — Ghost In Shells command line tool.

The package must import on a bare core install: the CLI's implementation depends on the
``cli`` extra, so ``main`` / ``app`` / ``main_entry`` are resolved lazily (PEP 562).
Console scripts go through :mod:`ghoshell_moss.cli._entry`, which turns a missing extra
into a one-line message instead of a traceback.
"""

from __future__ import annotations

__all__ = ["main", "main_entry", "app"]


def __getattr__(name: str):
    if name == "main_entry":
        from ._entry import moss_entry

        return moss_entry
    if name in ("main", "app"):
        from . import main as _main

        return getattr(_main, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
