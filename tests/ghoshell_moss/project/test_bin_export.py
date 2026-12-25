"""The workspace's exported binaries — seeded shims, PATH, and staleness."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from ghoshell_moss.project.bin_export import (
    BIN_DIRNAME,
    SHIM_MARKER,
    activate,
    bin_dir,
    seed,
)


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / ".moss"
    workspace.mkdir()
    return workspace


def test_seed_writes_the_shims_with_a_pinned_interpreter(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    written = seed(workspace)

    names = sorted(path.name for path in written)
    assert names == ["assets", "moss", "python", "python3"]
    shim = bin_dir(workspace) / "moss"
    text = shim.read_text(encoding="utf-8")
    assert text.startswith("#!/bin/sh\n")
    assert SHIM_MARKER in text
    assert str(Path(sys.executable)) in text
    assert " -m ghoshell_moss.cli " in text
    if os.name != "nt":
        assert os.access(shim, os.X_OK)
    assert (bin_dir(workspace) / ".gitignore").is_file()


def test_seed_is_idempotent_and_rewrites_a_stale_or_foreign_shim(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    seed(workspace)
    assert seed(workspace) == []  # nothing changed

    foreign = bin_dir(workspace) / "moss"
    foreign.write_text("#!/bin/sh\nexec /bin/false\n", encoding="utf-8")
    seed(workspace)
    assert SHIM_MARKER in foreign.read_text(encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="symlinked interpreter is a POSIX shape")
def test_seed_does_not_resolve_the_interpreter_symlink(tmp_path: Path, monkeypatch) -> None:
    """A venv's ``bin/python`` is a symlink to the base interpreter, which has no
    ``ghoshell_moss``; the shim must keep the venv path, not the thing it points at."""
    base = tmp_path / "base" / "python3"
    base.parent.mkdir()
    base.write_bytes(b"")
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(base)

    monkeypatch.setattr(sys, "executable", str(link))
    workspace = _workspace(tmp_path)
    seed(workspace)

    text = (bin_dir(workspace) / "python").read_text(encoding="utf-8")
    assert shlex.quote(str(link)) in text
    assert shlex.quote(str(base)) not in text


def test_activate_puts_the_directory_first_and_sets_moss_bin(tmp_path: Path, monkeypatch) -> None:
    workspace = _workspace(tmp_path)
    seed(workspace)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    activate(workspace)
    activate(workspace)  # no duplicates

    parts = os.environ["PATH"].split(os.pathsep)
    assert parts[0] == str(bin_dir(workspace).resolve())
    assert parts.count(parts[0]) == 1
    assert os.environ["MOSS_BIN"] == str(bin_dir(workspace).resolve())


@pytest.mark.skipif(os.name == "nt", reason="POSIX shim")
def test_the_python_shim_runs_this_interpreter(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    seed(workspace)

    out = subprocess.check_output(
        [str(bin_dir(workspace) / "python"), "-c", "print(1)"], text=True
    )
    assert out.strip() == "1"


def test_bin_dir_lives_under_the_workspace(tmp_path: Path) -> None:
    assert bin_dir(tmp_path / ".moss") == tmp_path / ".moss" / BIN_DIRNAME
