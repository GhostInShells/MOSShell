"""Console entry points that degrade cleanly on a bare core install.

The base distribution declares ``moss`` / ``moss-shell`` / ``moss-ghost``, but their
implementations live behind extras: ``cli`` (typer / rich / dotenv), ``matrix`` (zenoh)
and ``host``. A bare ``pip install ghoshell-moss`` still installs those commands, and
without this module it would answer with an ImportError traceback — the user cannot
tell "wrong extra" from "broken tool".

So this module imports only the standard library: it checks what an entry needs, then
either hands off to the real module or prints the one line that says which extra to
install. The real module is imported *after* the check, so a missing dependency never
raises here.
"""

from __future__ import annotations

import importlib.util
import sys

__all__ = ["moss_entry", "moss_shell_entry", "moss_ghost_entry"]

# entry -> (extra to install, modules that must be importable)
_ENTRIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "moss": (
        "ghoshell-moss[cli]",
        ("typer", "rich", "dotenv"),
    ),
    "moss-shell": (
        "ghoshell-moss[host]",
        ("typer", "rich", "dotenv", "zenoh", "prompt_toolkit"),
    ),
    "moss-ghost": (
        "ghoshell-moss[host]",
        ("typer", "rich", "dotenv", "zenoh", "pydantic_ai"),
    ),
}


def _missing(modules: tuple[str, ...]) -> list[str]:
    """Top-level modules this install cannot address. ``find_spec`` runs no package code."""
    return [name for name in modules if importlib.util.find_spec(name) is None]


def _require(entry: str) -> None:
    extra, modules = _ENTRIES[entry]
    missing = _missing(modules)
    if missing:
        print(
            f"{entry}: this install is missing {', '.join(missing)} — "
            f"install '{extra}'.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def moss_entry() -> None:
    """``moss`` — the CLI itself; needs the ``cli`` extra."""
    _require("moss")
    from .main import main_entry

    main_entry()


def moss_shell_entry() -> None:
    """``moss-shell`` — the debug shell runtime; needs the host layer."""
    _require("moss-shell")
    from .moss_debug_repl import moss_shell_main

    moss_shell_main()


def moss_ghost_entry() -> None:
    """``moss-ghost`` — launch a ghost; needs the host layer."""
    _require("moss-ghost")
    from .ghost_run import ghost_run_main

    ghost_run_main()
