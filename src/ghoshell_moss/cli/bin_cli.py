"""``moss bin`` — what this workspace exports to child processes, and how to seed it.

Not a runner: the shims are ``moss`` and the interpreter, written into ``<workspace>/bin``.
Running commands is ``moss codex run`` and ``python -m`` — this group only makes the names
exist and shows where they went.
"""

from __future__ import annotations

import os
import shutil
import typer

from ghoshell_moss.project.bin_export import BIN_DIRNAME, bin_dir, seed

from .utils import print_error, print_info, print_simple_table

bin_app = typer.Typer(
    name="bin",
    help="The workspace's exported binaries (moss / python) — list and seed.",
    no_args_is_help=True,
)

_EXPORTS = ("moss", "python", "python3", "assets")


def _environment():
    from ghoshell_moss.core.blueprint.environment import Environment

    try:
        return Environment.discover()
    except Exception as exc:  # noqa: BLE001 — the CLI reports discovery failure as a message
        print_error(f"Environment discovery failed: {exc}")
        raise typer.Exit(code=1) from None


@bin_app.command(name="list")
def list_bins():
    """Show the shims, and whether this process's PATH resolves to them."""
    env = _environment()
    directory = bin_dir(env.workspace_path)
    active = False
    first = os.environ.get("PATH", "").split(os.pathsep)[0]
    if first:
        active = _same(first, directory)
    rows = []
    for name in _EXPORTS:
        shim = directory / name
        resolved = shutil.which(name) or "—"
        present = "yes" if shim.is_file() else "no"
        rows.append([name, present, str(shim), resolved])
    if rows:
        print_simple_table(
            rows,
            headers=["Name", "Shim", "Path", "Resolves to"],
            title=f"moss bin — {directory}",
        )
    print_info(f"PATH: {'active' if active else 'not active'}")
    if not active:
        print_info(f'Activate in a shell: export PATH="{directory}:$PATH"')


@bin_app.command(name="seed")
def seed_bins():
    """Write the shims for this runtime's interpreter; safe to repeat."""
    env = _environment()
    directory = bin_dir(env.workspace_path)
    try:
        written = seed(env.workspace_path)
    except OSError as exc:
        print_error(f"Could not seed {directory}: {exc}")
        raise typer.Exit(code=1) from None
    print_info(f"seeded {directory}: {len(written)} written, {len(_EXPORTS) - len(written)} unchanged")
    print_info(f'Activate in a shell: export PATH="{directory}:$PATH"')


def _same(left: str, right) -> bool:
    try:
        return os.path.samefile(left, right)
    except OSError:
        return os.path.realpath(left) == os.path.realpath(str(right))
