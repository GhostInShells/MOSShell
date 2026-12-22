"""Host sandbox — the argv confinement wrapper for the headless host worker."""

from pathlib import Path

import pytest

from ghoshell_moss.host.sandbox import (
    SandboxUnavailable,
    build_sandbox_argv,
    default_writable_roots,
)


def _fake_which(monkeypatch, name: str = "/usr/bin/runner"):
    monkeypatch.setattr("ghoshell_moss.host.sandbox.shutil.which", lambda _: name)


def test_seatbelt_argv_grants_only_writable_roots(monkeypatch, tmp_path):
    _fake_which(monkeypatch)
    root = tmp_path / "project"
    root.mkdir()

    argv = build_sandbox_argv(["python", "run.py"], [root], platform="darwin")

    assert argv[0] == "sandbox-exec"
    assert argv[1] == "-p"
    profile = argv[2]
    assert "(deny file-write*)" in profile
    assert f'(subpath "{root.resolve()}")' in profile
    assert argv[3:] == ["--", "python", "run.py"]


def test_bwrap_argv_binds_writable_roots(monkeypatch, tmp_path):
    _fake_which(monkeypatch)
    root = tmp_path / "project"
    root.mkdir()

    argv = build_sandbox_argv(["python", "run.py"], [root], platform="linux")

    assert argv[0] == "bwrap"
    assert "--die-with-parent" in argv
    bind = argv.index("--bind")
    assert argv[bind + 1] == str(root.resolve())
    assert argv[-3:] == ["--", "python", "run.py"]


def test_unsupported_platform_fails_closed():
    with pytest.raises(SandboxUnavailable):
        build_sandbox_argv(["python"], [], platform="win32")


def test_missing_runner_fails_closed(monkeypatch):
    monkeypatch.setattr("ghoshell_moss.host.sandbox.shutil.which", lambda _: None)
    with pytest.raises(SandboxUnavailable):
        build_sandbox_argv(["python"], [], platform="darwin")


def test_default_roots_include_project_workspace_ghost_and_temp(tmp_path: Path):
    project = tmp_path / "proj"
    workspace = project / ".moss"
    ghost_home = workspace / "ghosts" / "moss"
    roots = default_writable_roots(project, workspace, ghost_home)
    resolved = [r.resolve() for r in roots]
    assert project.resolve() in resolved
    assert workspace.resolve() in resolved
    assert ghost_home.resolve() in resolved
    assert len(resolved) == len(set(resolved))
