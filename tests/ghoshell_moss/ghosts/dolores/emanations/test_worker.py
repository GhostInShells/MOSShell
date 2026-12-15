"""The worker kind's promises that hold without a live dsh.

What is real here: the scope rules, the branch identity, the commit note, the module's
create-or-feed routing, the gated body assembly, and the park/settle rules that decide when a
run lets go. What is out of scope: anything that needs a live dsh wire (a round, a real commit) —
those are the live run, not a fake this file would have to maintain.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor
from ghoshell_moss.ghosts.dolores._ego import EgoState
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationInfo, EmanationLoopState
from ghoshell_moss.ghosts.dolores.emanation.kinds.worker import (
    WorkerConfig,
    WorkerEmanation,
    WorkerLoop,
    WorkerModule,
    branch_name_for,
    commit_note,
    instance_name_for,
    normalize_target,
    scope_conflict,
    scope_key,
    scope_metadata,
    task_head,
    task_note,
)
from ghoshell_moss.ghosts.dolores.emanation.session import DshEmanationSession
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager


def _ctx(project: Path, ghost: Path) -> DoloresContext:
    async def _refresh() -> None:
        return None

    return DoloresContext(
        project_home=project,
        project_name="moss",
        name="moss",
        mode="default",
        instruction=lambda: "the ghost's face",
        memories=lambda: [],
        refresh_memory=_refresh,
        ghost_home=ghost,
    )


def _module(tmp_path: Path, *, ego_state: EgoState | None = None) -> WorkerModule:
    project = tmp_path / "project"
    ghost = tmp_path / "ghost"
    project.mkdir()
    ghost.mkdir()
    return WorkerModule(
        meta=WorkerEmanation(),
        connection=None,  # type: ignore[arg-type] — no round runs in this file
        context=_ctx(project, ghost),
        mementos=DoloresMementoManager(tmp_path / "memento", logger=logging.getLogger("test")),
        journal=None,
        config=WorkerConfig(),
        ego_state=ego_state,
    )


def _scope(tmp_path: Path, *parts: str) -> Path:
    target = tmp_path / "project" / "packages" / Path(*parts)
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def _loop(module: WorkerModule, target: Path, name: str = "probe") -> WorkerLoop:
    return WorkerLoop(
        info=EmanationInfo(kind="worker", name=name),
        target=target,
        project_home=module.context.project_home,
        task="do the thing",
        config=module.config,
    )


def test_the_worker_declaration_exists_but_is_not_shipped_while_it_is_reworked():
    from ghoshell_moss.ghosts.dolores.emanation.kinds import openbox
    from ghoshell_moss.ghosts.dolores.emanation.kinds.worker import worker

    assert isinstance(worker, WorkerEmanation)
    assert "worker" not in openbox.__all__


# ── the scope identity ────────────────────────────────────────────────────


def test_a_relative_target_is_resolved_against_the_project_home(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")

    normalized = normalize_target("packages/foo", module.context.project_home)

    assert normalized == target
    assert normalized.is_absolute()


def test_a_ghost_home_scope_keeps_its_key_relative_to_the_ghost_home(tmp_path: Path):
    """The ghost home may move or leave the project: its scopes are keyed from its own root."""
    module = _module(tmp_path)
    ghost_field = module.context.ghost_home / "journal"
    project_twin = module.context.project_home / "journal"
    for path in (ghost_field, project_twin):
        path.mkdir()

    ghost_key = scope_key(ghost_field, module.context.project_home, module.context.ghost_home)
    project_key = scope_key(project_twin, module.context.project_home, module.context.ghost_home)

    assert ghost_key == "ghost:journal"
    assert project_key == "journal"
    assert branch_name_for(
        ghost_field, module.context.project_home, module.context.ghost_home,
    ) != branch_name_for(project_twin, module.context.project_home, module.context.ghost_home)
    metadata = scope_metadata(ghost_field, module.context.project_home, module.context.ghost_home)
    assert metadata["workspace"] == str(ghost_field)
    assert metadata["scope_root"] == "ghost_home"
    assert metadata["scope_key"] == "ghost:journal"


def test_a_branch_is_named_from_the_relative_path_and_survives_a_rebuild(tmp_path: Path):
    home = tmp_path / "project"
    one = _scope(tmp_path, "one", "foo")
    two = _scope(tmp_path, "two", "foo")

    assert branch_name_for(one, home) == branch_name_for(one, home)
    assert branch_name_for(one, home) != branch_name_for(two, home)
    # A branch name is a file stem: one segment, no whitespace, not dot-leading.
    name = branch_name_for(one, home)
    assert "/" not in name
    assert "\\" not in name
    assert " " not in name
    assert not name.startswith(".")


def test_the_branch_key_is_stable_when_the_project_is_copied(tmp_path: Path):
    """The identity is the relative path, not the host's absolute prefix."""
    home_a = tmp_path / "host-a" / "project"
    home_b = tmp_path / "host-b" / "project"
    target_a = home_a / "packages" / "foo"
    target_b = home_b / "packages" / "foo"
    for target in (target_a, target_b):
        target.mkdir(parents=True)

    assert branch_name_for(target_a, home_a) == branch_name_for(target_b, home_b)

    # A worktree outside the project home keeps its relative position too.
    work_a = tmp_path / "host-a" / "worktrees" / "foo"
    work_b = tmp_path / "host-b" / "worktrees" / "foo"
    for target in (work_a, work_b):
        target.mkdir(parents=True)
    assert branch_name_for(work_a, home_a) == branch_name_for(work_b, home_b)


def test_two_scopes_with_the_same_basename_get_distinct_instance_names(tmp_path: Path):
    home = tmp_path / "project"
    one = _scope(tmp_path, "one", "foo")
    two = _scope(tmp_path, "two", "foo")

    assert instance_name_for(one, home) != instance_name_for(two, home)
    assert "/" not in instance_name_for(one, home)
    assert instance_name_for(one, home)


def test_scopes_conflict_only_when_one_contains_the_other(tmp_path: Path):
    parent = _scope(tmp_path, "pkg")
    child = _scope(tmp_path, "pkg", "inner")
    sibling = _scope(tmp_path, "other")

    assert scope_conflict(parent, child)
    assert scope_conflict(child, parent)
    assert scope_conflict(parent, parent)
    assert not scope_conflict(child, sibling)


# ── what a scope may be ───────────────────────────────────────────────────


def test_the_project_root_the_ghost_home_and_the_filesystem_root_are_refused(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")
    (target / "file.txt").write_text("x")

    module.validate_target(target)  # the ordinary case passes

    with pytest.raises(ValueError, match="project root"):
        module.validate_target(module.context.project_home)
    with pytest.raises(ValueError, match="ghost home"):
        module.validate_target(module.context.ghost_home)
    with pytest.raises(ValueError, match="filesystem root"):
        module.validate_target(Path(target.anchor))
    with pytest.raises(ValueError, match="not a directory"):
        module.validate_target(target / "file.txt")
    with pytest.raises(ValueError, match="not a directory"):
        module.validate_target(target / "missing")


# ── the ask's ego anchor ──────────────────────────────────────────────────


def test_the_ask_is_anchored_to_the_ego_turn_that_proposed_it(tmp_path: Path):
    state = EgoState()
    state.session_id = "ego-session"
    state.turn = 2
    state.turn_in_flight = 3
    module = _module(tmp_path, ego_state=state)

    ref = module.task_ref()

    assert ref is not None
    assert ref.session_id == "ego-session"
    assert (ref.start_turn, ref.end_turn) == (2, 3)


def test_without_a_live_ego_state_there_is_no_ask_anchor(tmp_path: Path):
    module = _module(tmp_path)

    assert module.task_ref() is None


# ── the scope's line exists before a run starts ──────────────────────────


@pytest.mark.asyncio
async def test_a_line_exists_at_definition_and_returns_after_archive(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")

    branch = await module.ensure_line(target)
    works = await module.describe_works()
    # The notice names the proposition, not the memento address: the scope key is the
    # fallback description, and the line name is a debug coordinate, not a label.
    assert "packages/foo" in works
    assert branch not in works
    assert "idle" in works  # no loop on it yet — a work, not a running executor

    memento = module.mementos.get("worker", or_create=True)
    async with memento:
        await memento.async_archive_branch(branch)
    assert "no work yet" in await module.describe_works()

    again = await module.ensure_line(target)
    assert again == branch
    assert "packages/foo" in await module.describe_works()


@pytest.mark.asyncio
async def test_a_line_records_its_scope_in_branch_metadata(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")

    branch = await module.ensure_line(target)

    memento = module.mementos.get("worker", or_create=True)
    handle = await memento.aget_branch(branch)
    assert handle is not None
    metadata = handle.meta().metadata
    assert metadata["workspace"] == str(target)
    assert metadata["scope_root"] == "project"
    assert metadata["scope_key"] == "packages/foo"


@pytest.mark.asyncio
async def test_describe_works_reads_the_scope_from_metadata_not_the_description(tmp_path: Path):
    """A line created without the old description prefix still shows its scope."""
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")
    memento = module.mementos.get("worker", or_create=True)
    async with memento:
        await memento.acreate_branch(
            "custom-line",
            "not a scope description",
            metatype="worker",
            metadata={
                "workspace": str(target),
                "scope_root": "project",
                "scope_key": "packages/foo",
            },
        )

    works = await module.describe_works()

    # The scope comes from metadata; the description is rendered as the proposition and the
    # memento name stays out of the notice.
    assert "packages/foo" in works
    assert "not a scope description" in works


# ── what a commit remembers ───────────────────────────────────────────────


def test_the_line_description_is_the_tasks_first_line():
    """The works notice names the proposition; a path or a hash tells a reader nothing."""
    assert task_head("write the parser\nwith tests") == "write the parser with tests"
    long = task_head("x" * 200)
    assert len(long) == 80
    assert long.endswith("…")


@pytest.mark.asyncio
async def test_a_line_created_with_a_task_head_shows_it(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")

    await module.ensure_line(target, description=task_head("add the inbox read face"))

    works = await module.describe_works()
    assert "add the inbox read face" in works
    assert "packages/foo" in works  # the scope label still rides along


@pytest.mark.asyncio
async def test_read_without_a_live_run_says_so(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")

    result = await module.read_scope(str(target))
    assert "no live run" in result


def test_the_ask_is_its_own_marker_note():
    note = task_note("write the parser\nwith tests")

    assert note.splitlines()[0] == "write the parser"
    assert "with tests" in note
    assert "round" not in note


def test_the_answer_note_is_title_plus_body():
    assert commit_note("Parser landed", "all tests green") == "Parser landed\n\nall tests green"
    assert commit_note("Only a title", "") == "Only a title"


def test_a_reply_is_an_explicit_act_with_a_title(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _scope(tmp_path, "foo"))
    outputs: list = []

    assert "needs a one-line title" in loop.record_reply(outputs.append, "", "")
    assert outputs == []

    assert "Parser landed" in loop.record_reply(outputs.append, "Parser landed", "all tests green")
    assert len(outputs) == 1


def test_a_reply_between_tasks_still_reaches_the_ego(tmp_path: Path):
    """The regression: park is not silence. An act outside a task must still speak.

    A reply is a pending, not a delivery. Between tasks there is no turn end to wait for, so
    it speaks at call time; the ego gets the question instead of a receipt with no signal.
    """
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")
    loop = _loop(module, target)
    outputs: list = []

    receipt = loop.record_reply(outputs.append, "Parser landed", "all tests green")

    assert "recorded" in receipt
    assert len(outputs) == 1
    output = outputs[0]
    assert output.state is EmanationLoopState.idled
    pending = output.messages[0]
    assert pending.meta.tag == "worker_pending"
    assert pending.meta.attributes["waiting"] == "ego"
    assert pending.meta.attributes["line"] == branch_name_for(target, module.context.project_home)
    assert pending.meta.attributes["scope"] == str(target)
    # The scope's coordinates belong to the task that just ended; a between-tasks act has none.
    assert "ask" not in pending.meta.attributes
    assert "coord" not in pending.meta.attributes


def test_state_notice_describes_the_live_round_and_scope(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")
    loop = _loop(module, target)

    notice = loop.state_notice()

    assert "progress" in notice
    assert "0 commit(s)" in notice
    assert str(target) in notice
    assert branch_name_for(target, module.context.project_home) in notice


# ── the ego's verb: create or feed ────────────────────────────────────────


@pytest.mark.asyncio
async def test_develop_creates_one_loop_and_a_second_call_feeds_it(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "foo")

    async with module:
        first = await module.develop("packages/foo", "first task")
        loop = module.pending_loops()[instance_name_for(target, module.context.project_home)]
        assert "queued" in first
        assert loop.target == target

        second = await module.develop("packages/foo", "second task")
        assert "fed" in second
        assert module.live_for(target) is loop
        assert len(module.pending_loops()) == 1


@pytest.mark.asyncio
async def test_an_overlapping_target_is_refused_while_the_first_is_live(tmp_path: Path):
    module = _module(tmp_path)
    _scope(tmp_path, "pkg", "inner")

    async with module:
        await module.develop("packages/pkg/inner", "work")
        receipt = await module.develop("packages/pkg", "parent work")

    assert "overlaps" in receipt


@pytest.mark.asyncio
async def test_a_scope_must_be_a_real_directory_and_a_real_task(tmp_path: Path):
    module = _module(tmp_path)
    _scope(tmp_path, "pkg")

    async with module:
        missing = await module.develop("packages/missing", "work")
        empty = await module.develop("packages/pkg", "")

    assert "not a directory" in missing
    assert "task must not be empty" in empty


@pytest.mark.asyncio
async def test_a_run_works_on_the_project_and_writes_only_in_its_scope(tmp_path: Path):
    module = _module(tmp_path)
    target = _scope(tmp_path, "pkg")
    loop = _loop(module, target)
    seen: dict = {}

    async def _stop_before_the_transport(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop before the transport")

    module.new_emanation_session = _stop_before_the_transport  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="stop before the transport"):
        await loop.run(
            module,
            DshSessionAnchor(session_id="ego-session", turn=1, seq=1),
            lambda output: None,
        )

    # The target is the sandbox cwd (dsh 0.2.0 has one root per session). No workspace attach:
    # the worker does not own a dsh panel workspace.
    assert seen.get("workspace") is None
    assert seen["writable"] == target
    assert callable(seen["main_commands"])


@pytest.mark.asyncio
async def test_archive_without_a_work_is_an_honest_receipt(tmp_path: Path):
    module = _module(tmp_path)
    _scope(tmp_path, "pkg")

    async with module:
        receipt = await module.archive_scope("packages/pkg")

    assert "no work" in receipt


# ── the loop refuses what the module would refuse ─────────────────────────


@pytest.mark.asyncio
async def test_a_second_loop_on_an_overlapping_scope_is_refused_at_admission(tmp_path: Path):
    module = _module(tmp_path)
    outer = _scope(tmp_path, "pkg")
    inner = _scope(tmp_path, "pkg", "inner")

    async with module:
        await module.add(_loop(module, outer, "outer"))
        intruder = _loop(module, inner, "inner")
        with pytest.raises(ValueError, match="overlaps"):
            intruder.validate_against(module)


# ── the body: gated organs ────────────────────────────────────────────────


async def _session(tmp_path: Path, channels) -> DshEmanationSession:
    project = tmp_path / "project"
    ghost = tmp_path / "ghost"
    project.mkdir(exist_ok=True)
    ghost.mkdir(exist_ok=True)
    return DshEmanationSession(
        None,  # type: ignore[arg-type] — nothing enters
        info=EmanationInfo(kind="worker", name="foo"),
        ctx=_ctx(project, ghost),
        reminder="you are not the ego",
        workspace=_scope(tmp_path, "foo"),
        channels=channels,
    )


@pytest.mark.asyncio
async def test_the_body_declares_its_organs_as_gated_children(tmp_path: Path):
    session = await _session(tmp_path, [
        new_channel(name="ground", description="the ground"),
        new_channel(name="memento", description="the history"),
    ])

    main = session.build_main_channel()

    assert main.gate() is True
    assert set(main.virtual_children()) == {"ground", "memento"}


@pytest.mark.asyncio
async def test_a_body_without_organs_is_not_gated(tmp_path: Path):
    session = await _session(tmp_path, [])

    main = session.build_main_channel()

    assert main.gate() is False
    assert main.virtual_children() == {}


@pytest.mark.asyncio
async def test_two_organs_with_the_same_name_are_refused(tmp_path: Path):
    session = await _session(tmp_path, [
        new_channel(name="same", description="one"),
        new_channel(name="same", description="two"),
    ])

    with pytest.raises(ValueError, match="duplicate channel name"):
        session.build_main_channel()


# ── a run's ending: settle the conversation, not the work ─────────────────


class _Talking:
    """Stand-in for a session: only the two answers `_settle` and `_park` ask for."""

    def __init__(self, *, busy: bool = False) -> None:
        self.busy = busy
        self.archived = False

    async def is_busy(self) -> bool:
        return self.busy

    async def archive(self) -> None:
        self.archived = True

    async def wait_messagebox_hint(self, timeout: float):
        await asyncio.sleep(timeout)
        return None


@pytest.mark.asyncio
async def test_a_quiet_run_puts_its_conversation_away(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _scope(tmp_path, "pkg"))
    session = _Talking(busy=False)

    await loop._settle(session)

    assert session.archived is True


@pytest.mark.asyncio
async def test_a_conversation_someone_is_talking_in_is_left_alive(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _scope(tmp_path, "pkg"))
    session = _Talking(busy=True)

    await loop._settle(session)

    # Archiving here would cut a human's conversation: the identity is revoked by __aexit__, and
    # the session goes on as a bypass one.
    assert session.archived is False


@pytest.mark.asyncio
async def test_a_task_arriving_during_the_park_is_returned(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _scope(tmp_path, "pkg"))
    session = _Talking(busy=False)
    loop._inbox.put_nowait(("next round", None))

    pair = await asyncio.wait_for(loop._park(session), timeout=2.0)

    assert pair is not None
    assert pair[0] == "next round"


@pytest.mark.asyncio
async def test_a_quiet_park_expires(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _scope(tmp_path, "pkg"))
    loop._config.idle_timeout = 0.02
    session = _Talking(busy=False)

    assert await asyncio.wait_for(loop._park(session), timeout=2.0) is None


@pytest.mark.asyncio
async def test_a_talked_in_session_keeps_restarting_the_park_clock(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _scope(tmp_path, "pkg"))
    loop._config.idle_timeout = 0.02

    class _BusyTwice(_Talking):
        def __init__(self) -> None:
            super().__init__(busy=True)
            self.asked = 0

        async def is_busy(self) -> bool:
            self.asked += 1
            if self.asked > 2:
                self.busy = False
            return self.busy

    session = _BusyTwice()
    assert await asyncio.wait_for(loop._park(session), timeout=2.0) is None
    # Three asks can only happen if the first two restarted the clock: one window would have
    # expired after a single ask.
    assert session.asked >= 3
