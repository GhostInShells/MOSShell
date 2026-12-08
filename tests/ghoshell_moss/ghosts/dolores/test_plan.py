"""Plan and PlanWatch — the two operators of the plan state machine.

The protocol promises: no plan → one knock (write one, or clear); a plan appears → the
operator hands over to PlanWatch, whose notice carries the path; every step done → the
finished plan is staged and the slot clears. None of this repeats every idle window.
"""

import asyncio
import logging
from pathlib import Path

from ghoshell_moss.ghosts.dolores.mindset.plan import (
    Plan,
    PlanWatch,
    read_plan,
    write_plan,
)
from ghoshell_moss.memento import new_local_memento_from_root

logger = logging.getLogger("test_plan")


class _Branch:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.staged: list[tuple[str, str, str, bool]] = []

    async def astage(self, title: str, path: str, *, to: str = "", mv: bool = True):
        self.staged.append((title, path, to, mv))


class _Memento:
    def __init__(self, branches: dict[str, _Branch]) -> None:
        self._branches = branches

    async def aget_branch(self, name: str):
        return self._branches.get(name)


class _Registry:
    def __init__(self, memento: _Memento) -> None:
        self._memento = memento

    def get(self, owner: str):
        return self._memento


class _State:
    def __init__(self, branch: str = "main") -> None:
        self.branch = branch


class _IoC:
    def __init__(self, registry: _Registry, state: _State) -> None:
        self._registry = registry
        self._state = state

    def force_fetch(self, key):
        from ghoshell_moss.ghosts.dolores._ego import EgoState
        from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager

        if key is DoloresMementoManager:
            return self._registry
        if key is EgoState:
            return self._state
        raise KeyError(key)


def _ioc(branch_dir: Path, *, name: str = "main", branch: _Branch | None = None) -> _IoC:
    return _IoC(
        _Registry(_Memento({name: branch or _Branch(branch_dir)})), _State(name),
    )


def _run(operator, ioc: _IoC):
    return asyncio.run(operator.idle(ioc))


def _branch_env(tmp_path: Path):
    """A real memento owner with one branch — enough for write_plan's address inference."""
    root = tmp_path / "memento"
    memento = new_local_memento_from_root(root, "owner", logger=logger)
    with memento:
        branch = memento.create_branch("main")
    return root, branch


def test_missing_plan_knocks_once_and_stays(tmp_path: Path):
    plan = Plan()
    first_hook, first = _run(plan, _ioc(tmp_path))
    second_hook, second = _run(plan, _ioc(tmp_path))

    assert first_hook is plan
    text = first.messages[0].to_content_string()
    assert "no plan" in text
    assert str(tmp_path / "plan.md") in text
    assert "moss codex" not in text  # commands belong to the CAP surface, not the knock
    assert "<ghost:" not in text
    assert second is None
    assert second_hook is plan
    assert plan.description() == "no plan"


def test_plan_appears_and_hands_over_to_watch(tmp_path: Path):
    path = tmp_path / "plan.md"
    Plan.Doc(name="demo", steps=[Plan.Step(name="build")]).write(tmp_path)

    plan = Plan()
    next_hook, signal = _run(plan, _ioc(tmp_path))

    assert signal is None
    assert isinstance(next_hook, PlanWatch)
    assert next_hook.description() == str(path)


def test_watch_stages_a_finished_plan_and_clears_the_slot(tmp_path: Path):
    Plan.Doc(name="demo", steps=[Plan.Step(name="only", status="done")]).write(tmp_path)
    branch = _Branch(tmp_path)

    watch = PlanWatch(tmp_path)
    next_hook, signal = _run(watch, _ioc(tmp_path, branch=branch))

    assert next_hook is None
    assert branch.staged and branch.staged[0][2] == "plan.md"
    assert "complete" in signal.messages[0].to_content_string()


def test_watch_returns_to_plan_when_the_file_disappears(tmp_path: Path):
    watch = PlanWatch(tmp_path)
    next_hook, signal = _run(watch, _ioc(tmp_path))

    assert signal is None
    assert isinstance(next_hook, Plan)


def test_watch_reports_an_unreadable_plan_quietly(tmp_path: Path):
    (tmp_path / "plan.md").write_text("not a frontmatter document", encoding="utf-8")
    watch = PlanWatch(tmp_path)
    next_hook, signal = _run(watch, _ioc(tmp_path))

    assert next_hook is watch
    assert signal is None
    assert "unreadable" in watch.description()


def test_write_plan_bakes_the_address_into_the_guide(tmp_path: Path, monkeypatch):
    root, branch = _branch_env(tmp_path)
    monkeypatch.chdir(branch.path)

    receipt = write_plan(name="demo", description="d")
    assert receipt.startswith("wrote ")
    text = (branch.path / "plan.md").read_text(encoding="utf-8")
    assert str(root) in text
    assert "owner/main" in text
    assert "Plan.done(" in text and "Plan.status(" in text


def test_verbs_resolve_the_branch_without_a_working_directory(tmp_path: Path, monkeypatch):
    root, branch = _branch_env(tmp_path)
    monkeypatch.chdir(branch.path)
    write_plan(name="demo", steps=[{"name": "build"}])
    monkeypatch.chdir(tmp_path)  # the verbs must not depend on cwd

    assert Plan.done(str(root), "owner/main", "build").startswith("done: build")
    text = Plan.status(str(root), "owner/main")
    assert "[x] build" in text
    assert "next: —" in text


def test_an_unknown_branch_is_refused(tmp_path: Path):
    root, _ = _branch_env(tmp_path)
    try:
        Plan.done(str(root), "owner/nope", "x")
    except ValueError as exc:
        assert "no branch" in str(exc)
    else:
        raise AssertionError("a missing branch must not resolve")


def test_write_plan_refuses_a_directory_that_is_not_a_branch(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        write_plan(name="demo")
    except ValueError as exc:
        assert "branch directory" in str(exc)
    else:
        raise AssertionError("write_plan outside a branch must be refused")


def test_doc_read_keeps_the_guide_body(tmp_path: Path, monkeypatch):
    root, branch = _branch_env(tmp_path)
    monkeypatch.chdir(branch.path)
    write_plan(name="demo", steps=[{"name": "build"}])
    mark_text = (branch.path / "plan.md").read_text(encoding="utf-8")

    Plan.done(str(root), "owner/main", "build")
    after = (branch.path / "plan.md").read_text(encoding="utf-8")
    assert "Plan.status(" in after  # the guide survived the rewrite
    assert "Plan.done(" in mark_text


def test_read_plan_refuses_duplicate_steps(tmp_path: Path):
    path = tmp_path / "plan.md"
    path.write_text("---\nsteps:\n  - name: a\n  - name: a\n---\n", encoding="utf-8")
    try:
        read_plan(tmp_path)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate step names must be refused")
