"""Running Python the way ``python`` does, inside a MOSS runtime.

Three inputs, one semantic: the source runs as ``__main__`` with the environment
already loaded. ``-m`` alone runs a module as a script; ``-m`` together with a source
runs that source inside a shadow of the module, compiled by :class:`Compiler` so the
real module is not rebound.

The shadow is **best-effort**: an attribute it cannot deep-copy is shared by reference.
It keeps a probe from accidentally rebinding a module's names — it is not a sandbox,
and nothing here should claim to be one.
"""

from __future__ import annotations

import importlib
import runpy
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

__all__ = [
    "load_environment",
    "run_code",
    "run_file",
    "run_in_module_context",
    "run_module",
]


def load_environment() -> None:
    """Load the environment this process already carries, then the project.

    ``moss codex`` is not a command the CLI seals for, so a runner bootstraps the way a
    cell's ``main.py`` does: construct from the inherited ``MOSS_*`` and seal. When the
    CLI was given explicit scope flags its singleton is already there, and discovery
    returns it unchanged — the same environment either way.
    """
    from ghoshell_moss.core.blueprint.environment import Environment
    from ghoshell_moss.core.blueprint.project import Project

    Environment.discover()
    Project.discover()


def run_code(code: str, argv: Sequence[str] = ()) -> None:
    """``python -c``: run the source as ``__main__``. No ``__file__``, exactly like ``-c``."""
    filename = "<moss codex run -c>"
    with _argv(["-c", *argv]):
        # Running user-supplied source *is* the command; the CLI already outranks this.
        exec(compile(code, filename, "exec"), {"__name__": "__main__"})  # noqa: S102


def run_module(name: str, argv: Sequence[str] = ()) -> None:
    """``python -m``: run the module itself as ``__main__``."""
    with _argv([name, *argv]):
        runpy.run_module(name, run_name="__main__", alter_sys=True)


def run_file(path: str | Path, argv: Sequence[str] = ()) -> None:
    """``python file.py``: run the file as ``__main__``, its directory first on the path."""
    file = Path(path).expanduser().resolve()
    if not file.is_file():
        raise FileNotFoundError(f"no such Python file: {path}")
    origin_path = list(sys.path)
    sys.path.insert(0, str(file.parent))
    try:
        with _argv([str(file), *argv]):
            runpy.run_path(str(file), run_name="__main__")
    finally:
        sys.path[:] = origin_path


def run_in_module_context(module: str, code: str, argv: Sequence[str] = ()) -> None:
    """Run ``code`` inside a disposable copy of ``module``.

    ``__name__`` stays the module's own name, so an ``if __name__ == "__main__"`` block
    does not fire: this is probing a module, not running it.
    """
    from .compiler import Compiler

    origin = importlib.import_module(module)
    with _argv([module, *argv]):
        Compiler(
            source=code,
            origin=origin,
            filename=f"<moss codex run -c @ {module}>",
        )


@contextmanager
def _argv(argv: list[str]) -> Generator[None, None, None]:
    """Set ``sys.argv`` for the duration of one run — an in-process caller keeps its own."""
    origin = sys.argv
    sys.argv = list(argv)
    try:
        yield
    finally:
        sys.argv = origin
