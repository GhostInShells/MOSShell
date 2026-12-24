"""The optional ghoshell-dolores-kernel seam: binary preference and built-in plugins.

Two paths, exercised with a fake kernel package:

- without the package: the copied bundle + --patch path is unchanged;
- with the package: the bundled runtime is preferred and the copied bundles are retired so
  the built-in web-profile rows never mount twice or get shadowed by a stale copy.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from ._support import _dolores


def _fake_kernel(monkeypatch, *, binary: Path | None = None, builtin: bool = True, broken: bool = False):
    package = types.ModuleType("ghoshell_dolores_kernel")
    runtime = types.ModuleType("ghoshell_dolores_kernel.runtime")
    if broken:
        def fail():
            raise RuntimeError("broken kernel runtime")
        runtime.bundled_runtime_path = fail
        runtime.has_builtin_plugins = fail
    else:
        runtime.bundled_runtime_path = lambda: binary if binary is not None else str(Path("/missing/exe"))
        runtime.has_builtin_plugins = lambda: builtin
    package.runtime = runtime
    monkeypatch.setitem(sys.modules, "ghoshell_dolores_kernel", package)
    monkeypatch.setitem(sys.modules, "ghoshell_dolores_kernel.runtime", runtime)


def test_kernel_flag_false_when_package_absent(monkeypatch):
    from ghoshell_moss.ghosts.dolores._runtime import _kernel_has_builtin_plugins

    monkeypatch.setitem(sys.modules, "ghoshell_dolores_kernel", None)
    monkeypatch.setitem(sys.modules, "ghoshell_dolores_kernel.runtime", None)
    assert _kernel_has_builtin_plugins() is False


def test_kernel_flag_false_when_package_broken(monkeypatch):
    from ghoshell_moss.ghosts.dolores._runtime import _kernel_has_builtin_plugins

    _fake_kernel(monkeypatch, broken=True)
    assert _kernel_has_builtin_plugins() is False


def test_kernel_flag_true_with_fake_package(monkeypatch):
    from ghoshell_moss.ghosts.dolores._runtime import _kernel_has_builtin_plugins

    _fake_kernel(monkeypatch, builtin=True)
    assert _kernel_has_builtin_plugins() is True


def _patch_binary(monkeypatch, tmp_path: Path) -> Path:
    exe = tmp_path / "ghoshell-dolores-kernel-runtime"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    import ghoshell_moss.deepseek_harness.v0_2_0 as harness
    monkeypatch.setattr(harness, "resolve_dsh_binary", lambda: str(exe))
    return exe


def test_prepare_dsh_home_with_bundled_kernel_skips_copy_and_retires_old_copies(tmp_path, monkeypatch):
    from ghoshell_moss.ghosts.dolores import _runtime

    _patch_binary(monkeypatch, tmp_path)
    monkeypatch.setattr(_runtime, "_kernel_has_builtin_plugins", lambda: True)
    home = tmp_path / ".dsh"
    for name in ("@local/ghoshell-dsh", "@local/ghoshell-dsh-bridge", "@local/moss-dolores-ghost"):
        old = home / "profiles" / "node_modules" / name
        old.mkdir(parents=True, exist_ok=True)
        (old / "index.js").write_text("stale")
    (home / "profiles" / "node_modules" / "@local" / "unrelated").mkdir(parents=True)
    ghost = _dolores(home=tmp_path)
    ghost._prepare_dsh_home()
    assert ghost._plugin_patches == []
    for name in ("@local/ghoshell-dsh", "@local/ghoshell-dsh-bridge", "@local/moss-dolores-ghost"):
        assert not (home / "profiles" / "node_modules" / name).exists()
    assert (home / "profiles" / "node_modules" / "@local" / "unrelated").is_dir()
    seeded = (home / "profiles" / "web" / "cordis.patch.yml").read_text()
    assert "ui-deliverables" in seeded


def test_prepare_dsh_home_without_kernel_keeps_bundle_copy_path(tmp_path, monkeypatch):
    from ghoshell_moss.ghosts.dolores import _runtime
    import ghoshell_moss.deepseek_harness.v0_2_0 as harness

    _patch_binary(monkeypatch, tmp_path)
    monkeypatch.setattr(_runtime, "_kernel_has_builtin_plugins", lambda: False)
    calls: list[tuple[str, str]] = []

    def fake_refresh_bundle(*, source, name, home, profile, binary, init, transform=None, verify_marker=None):
        calls.append(("refresh", name))
        return home / "profiles" / "node_modules" / name / "cordis.patch.yml"

    monkeypatch.setattr(harness, "bundle_dir", lambda: tmp_path / "bundle")
    monkeypatch.setattr(harness, "installed_patch", lambda home, name: home / name / "cordis.patch.yml")
    monkeypatch.setattr(harness, "refresh_bundle", fake_refresh_bundle)
    ghost = _dolores(home=tmp_path)
    ghost._prepare_dsh_home()
    assert calls == [("refresh", "@local/moss-dolores-ghost"), ("refresh", "@local/ghoshell-dsh")]
    assert len(ghost._plugin_patches) == 2
    assert "moss-dolores-ghost" in str(ghost._plugin_patches[0])
    assert "ghoshell-dsh" in str(ghost._plugin_patches[1])
