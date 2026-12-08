"""A plan is one file; its state is a fold over one log beside that file."""

import importlib.util
import sys
from pathlib import Path

import pytest

from ghoshell_moss.caps.plan import Plan

SOURCE = '''
"""A probe plan."""

from ghoshell_moss.caps.plan import Plan

PLAN = Plan(
    name="probe",
    brief="do the probe",
    tasks={
        "define": {"brief": "Write it down.", "status": "done"},
        "build": {"after": "define"},
        "verify": {"after": "build"},
    },
)
'''

TASKS = {
    "define": {"brief": "Write it down.", "status": "done"},
    "build": {"after": "define"},
    "verify": {"after": "build"},
}


def _load(tmp_path: Path, source: str = SOURCE, name: str = "plan_probe"):
    """Import a plan file the way the runner does — as a real module with a __file__."""
    file = tmp_path / f"{name}.py"
    file.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _forget():
    yield
    for name in [n for n in sys.modules if n.startswith("plan_probe")]:
        sys.modules.pop(name, None)


def _plan(tmp_path: Path) -> Plan:
    return Plan(name="probe", brief="do the probe", tasks=TASKS, file=tmp_path / "plan_probe.py")


# ── reading ──────────────────────────────────────────────────────────


def test_status_renders_the_tree(tmp_path: Path):
    text = _plan(tmp_path).status()
    assert "probe — 1/3 done" in text
    assert "  do the probe" in text
    assert "  [done] define  — Write it down." in text
    assert "    [created] build" in text
    assert "      [created] verify" in text
    assert "ready: build" in text


def test_ready_is_the_frontier_of_the_tree(tmp_path: Path):
    assert _plan(tmp_path).ready() == ["build"]


def test_a_waiting_task_is_not_ready(tmp_path: Path):
    plan = _plan(tmp_path)
    plan.done("build")
    assert plan.ready() == ["verify"]


# ── moving ───────────────────────────────────────────────────────────


def test_done_appends_one_event(tmp_path: Path):
    plan = _plan(tmp_path)
    plan.done("build")
    assert plan.state()["build"] == "done"
    assert len(plan.store().read_text(encoding="utf-8").splitlines()) == 1


def test_reopen_puts_it_back_in_play(tmp_path: Path):
    plan = _plan(tmp_path)
    plan.done("build")
    plan.reopen("build")
    assert plan.state()["build"] == "created"
    assert plan.ready() == ["build"]


def test_unknown_task_is_refused(tmp_path: Path):
    with pytest.raises(KeyError, match="nope"):
        _plan(tmp_path).done("nope")


# ── where it writes ──────────────────────────────────────────────────


def test_state_lives_beside_the_file_and_nowhere_else(tmp_path: Path):
    plan = _plan(tmp_path)
    assert plan.store() == tmp_path / ".plans" / "plan_probe.jsonl"
    plan.done("build")
    written = {
        path.relative_to(tmp_path).as_posix()
        for path in tmp_path.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert written == {".plans/plan_probe.jsonl"}


def test_a_plan_takes_its_address_from_the_file_it_is_declared_in(tmp_path: Path):
    plan = _load(tmp_path).PLAN
    assert plan.store() == tmp_path / ".plans" / "plan_probe.jsonl"


# ── the tree is checked where it is declared ─────────────────────────


def test_a_parent_outside_the_plan_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match="is not in this plan"):
        Plan(name="bad", tasks={"build": {"after": "nowhere"}}, file=tmp_path / "plan_bad.py")


def test_a_task_cannot_wait_for_itself(tmp_path: Path):
    with pytest.raises(ValueError, match="waits for itself"):
        Plan(name="bad", tasks={"build": {"after": "build"}}, file=tmp_path / "plan_bad.py")


def test_a_loop_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match="not a tree"):
        Plan(
            name="bad",
            tasks={"a": {"after": "b"}, "b": {"after": "a"}},
            file=tmp_path / "plan_bad.py",
        )


# ── the entry ────────────────────────────────────────────────────────


def test_main_prints_status(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["plan.py"])
    assert _plan(tmp_path).main() == 0
    assert "1/3 done" in capsys.readouterr().out


def test_main_moves_a_task(tmp_path: Path, monkeypatch, capsys):
    plan = _plan(tmp_path)
    monkeypatch.setattr(sys, "argv", ["plan.py", "done", "build"])
    assert plan.main() == 0
    assert plan.state()["build"] == "done"
    capsys.readouterr()


def test_main_refuses_an_unknown_command(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["plan.py", "bogus"])
    assert _plan(tmp_path).main() == 2
    assert "unknown command" in capsys.readouterr().err
