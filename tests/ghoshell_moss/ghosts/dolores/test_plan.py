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


class _Ref:
    def __init__(self, name: str) -> None:
        self.name = name


class _Branch:
    def __init__(self, path: Path, name: str = "main") -> None:
        self.path = path
        self.ref = _Ref(name)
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
    """A ghost home whose ego lives on one line — enough for write_plan to discover it."""
    home = tmp_path / "ghost"
    home.mkdir()
    memento = new_local_memento_from_root(home / ".memento", "ego", logger=logger)
    with memento:
        branch = memento.create_branch("main")
    return home, branch


def test_install_writes_the_plan_and_notifies(tmp_path: Path):
    """Installing the hook is the init: the file appears, and the notice cannot be dropped."""
    plan = Plan(name="demo", description="d")

    next_hook, signal = _run(plan, _ioc(tmp_path))

    path = tmp_path / "plan.md"
    assert path.is_file()
    assert read_plan(tmp_path).name == "demo"
    assert isinstance(next_hook, PlanWatch)
    assert next_hook.description() == str(path)
    assert signal.name == "notify"  # an action with a side effect owes a message that lands
    text = signal.messages[0].to_content_string()
    assert "wrote" in text and str(path) in text


def test_plan_appears_and_hands_over_to_watch_with_the_next_step(tmp_path: Path):
    path = tmp_path / "plan.md"
    Plan.Doc(name="demo", steps=[Plan.Step(name="build")]).write(tmp_path)

    plan = Plan()
    next_hook, signal = _run(plan, _ioc(tmp_path))

    assert isinstance(next_hook, PlanWatch)
    assert next_hook.description() == str(path)
    text = signal.messages[0].to_content_string()
    assert "next: build" in text
    assert str(path) in text


def test_watch_knocks_once_per_change_and_again_after_a_step_is_done(tmp_path: Path):
    Plan.Doc(
        name="demo",
        steps=[Plan.Step(name="build"), Plan.Step(name="verify")],
    ).write(tmp_path)
    ioc = _ioc(tmp_path)

    watch = PlanWatch(tmp_path)
    first_hook, first = _run(watch, ioc)
    assert first_hook is watch
    assert "next: build" in first.messages[0].to_content_string()

    _, repeat = _run(watch, ioc)
    assert repeat is None  # the same next step is not news

    doc = read_plan(tmp_path)
    doc.steps[0].status = "done"
    doc.write(tmp_path)

    _, changed = _run(watch, ioc)
    assert "1/2 done, next: verify" in changed.messages[0].to_content_string()


def test_watch_stages_a_finished_plan_and_stays(tmp_path: Path):
    Plan.Doc(name="demo", steps=[Plan.Step(name="only", status="done")]).write(tmp_path)
    branch = _Branch(tmp_path)

    watch = PlanWatch(tmp_path)
    next_hook, signal = _run(watch, _ioc(tmp_path, branch=branch))

    assert next_hook is watch  # a finished plan is not a missing one: the slot stays
    assert branch.staged and branch.staged[0][2] == "plan.md"
    assert "complete" in signal.messages[0].to_content_string()
    assert "no plan" in watch.description()


def test_watch_keeps_the_slot_when_the_line_has_no_plan(tmp_path: Path):
    watch = PlanWatch(tmp_path)
    next_hook, signal = _run(watch, _ioc(tmp_path))

    assert signal is None
    assert next_hook is watch
    assert "no plan" in watch.description()
    assert "cap:" in watch.description()  # how to start one, said once by the notice


def test_watch_reports_an_unreadable_plan_quietly(tmp_path: Path):
    (tmp_path / "plan.md").write_text("not a frontmatter document", encoding="utf-8")
    watch = PlanWatch(tmp_path)
    next_hook, signal = _run(watch, _ioc(tmp_path))

    assert next_hook is watch
    assert signal is None
    assert "unreadable" in watch.description()


def test_write_plan_needs_no_working_directory(tmp_path: Path, monkeypatch):
    """The line is given; the root is discovered. cwd is neither."""
    home, branch = _branch_env(tmp_path)
    monkeypatch.chdir(tmp_path)  # nowhere near the branch directory

    receipt = write_plan("ego/main", name="demo", description="d", home=home)
    assert receipt.startswith("wrote ")
    text = (branch.path / "plan.md").read_text(encoding="utf-8")
    assert "Plan.done('ego/main'" in text  # the root is the process's business, not the guide's
    assert str(home) not in text


def test_write_plan_writes_the_line_it_is_given(tmp_path: Path):
    home, main = _branch_env(tmp_path)
    memento = new_local_memento_from_root(home / ".memento", "ego", logger=logger)
    with memento:
        side = memento.create_branch("side")

    write_plan("ego/side", name="demo", home=home)
    assert (side.path / "plan.md").is_file()
    assert not (main.path / "plan.md").exists()


def test_write_plan_refuses_an_archived_line(tmp_path: Path):
    home, _ = _branch_env(tmp_path)
    memento = new_local_memento_from_root(home / ".memento", "ego", logger=logger)
    with memento:
        gone = memento.create_branch("gone")
        memento.archive_branch("gone")

    try:
        write_plan("ego/gone", name="demo", home=home)
    except ValueError as exc:
        assert "archived" in str(exc)
    else:
        raise AssertionError("a released name must not be written into")
    assert not (gone.path / "plan.md").exists()


def test_verbs_resolve_the_branch_without_a_working_directory(tmp_path: Path, monkeypatch):
    home, branch = _branch_env(tmp_path)
    monkeypatch.chdir(branch.path)
    write_plan("ego/main", name="demo", steps=[{"name": "build"}], home=home)
    monkeypatch.chdir(tmp_path)  # the verbs must not depend on cwd

    assert Plan.done("ego/main", "build", home=home).startswith("done: build")
    text = Plan.status("ego/main", home=home)
    assert "[x] build" in text
    assert "next: —" in text


def test_an_unknown_branch_is_refused(tmp_path: Path):
    home, _ = _branch_env(tmp_path)
    try:
        Plan.done("ego/nope", "x", home=home)
    except ValueError as exc:
        assert "no branch" in str(exc)
    else:
        raise AssertionError("a missing branch must not resolve")


def test_write_plan_refuses_a_home_without_an_ego_line(tmp_path: Path):
    try:
        write_plan("ego/main", name="demo", home=tmp_path)
    except ValueError as exc:
        assert "no ego memento" in str(exc)
    else:
        raise AssertionError("a home with no ego line must be refused")


def test_doc_read_keeps_the_guide_body(tmp_path: Path):
    home, branch = _branch_env(tmp_path)
    write_plan("ego/main", name="demo", steps=[{"name": "build"}], home=home)
    mark_text = (branch.path / "plan.md").read_text(encoding="utf-8")

    Plan.done("ego/main", "build", home=home)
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
