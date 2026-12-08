"""Running Python like `python` does, without leaving the process behind."""

import importlib
import sys
from pathlib import Path

import pytest

from ghoshell_moss.core.codex import runner


def _drop(*prefixes: str) -> None:
    for name in [n for n in sys.modules if any(n == p or n.startswith(p + ".") for p in prefixes)]:
        sys.modules.pop(name, None)


# ── -c ───────────────────────────────────────────────────────────────


def test_code_runs_as_main(capsys):
    runner.run_code("print(__name__)")
    assert capsys.readouterr().out.strip() == "__main__"


def test_code_restores_argv():
    origin = list(sys.argv)
    runner.run_code("import sys\nseen = sys.argv[0]")
    assert sys.argv == origin


# ── file ─────────────────────────────────────────────────────────────


def test_file_runs_as_main_with_its_directory_first(tmp_path: Path, capsys):
    script = tmp_path / "probe.py"
    script.write_text("import sys\nprint(__name__)\nprint(sys.path[0])\n")
    before = list(sys.path)
    runner.run_file(script)
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "__main__"
    assert lines[1] == str(tmp_path.resolve())
    assert sys.path == before


def test_missing_file_is_an_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="nope.py"):
        runner.run_file(tmp_path / "nope.py")


# ── -m ───────────────────────────────────────────────────────────────


def test_module_runs_as_main(tmp_path: Path, monkeypatch, capsys):
    pkg = tmp_path / "runmod"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text("print(__name__)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        runner.run_module("runmod")
        assert capsys.readouterr().out.strip() == "__main__"
    finally:
        _drop("runmod")


# ── -m with -c: the shadow ───────────────────────────────────────────


def test_code_in_module_context_reads_the_module_but_does_not_rebind_it(
    tmp_path: Path, monkeypatch, capsys
):
    pkg = tmp_path / "ctxpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "state.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        module = importlib.import_module("ctxpkg.state")
        runner.run_in_module_context("ctxpkg.state", "print(VALUE)\nVALUE = 999\n")
        assert capsys.readouterr().out.strip() == "1"
        assert module.VALUE == 1
    finally:
        _drop("ctxpkg")


def test_module_context_does_not_fire_main_guard(tmp_path: Path, monkeypatch, capsys):
    pkg = tmp_path / "guardpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "state.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        runner.run_in_module_context(
            "guardpkg.state", "import sys\nprint(__name__)\nprint(sys.argv[0])\n"
        )
        lines = capsys.readouterr().out.strip().splitlines()
        assert lines[0] == "guardpkg.state"
    finally:
        _drop("guardpkg")


# ── arguments after `--` ─────────────────────────────────────────────


def test_code_receives_extra_arguments(capsys):
    runner.run_code("import sys\nprint(sys.argv[1:])", ["done", "Ship"])
    assert capsys.readouterr().out.strip() == "['done', 'Ship']"


def test_file_receives_extra_arguments(tmp_path: Path, capsys):
    script = tmp_path / "echo_argv.py"
    script.write_text("import sys\nprint(sys.argv[0].endswith('echo_argv.py'))\nprint(sys.argv[1:])\n")
    runner.run_file(script, ["done", "Ship"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "True"
    assert lines[1] == "['done', 'Ship']"
