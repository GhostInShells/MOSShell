"""The commune kind without a live dsh: records, tree, budget, goal, wait, work, retire.

Everything here runs against real memento storage, a real sqlite message bus and the real
workspace arbiter; only the dsh transport is replaced by a scripted session.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_container import Container

from ghoshell_moss.core.blueprint.message_bus import MessageBus
from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.kinds.commune import (
    COMMUNE_FILE,
    COMMUNE_OWNER,
    CommuneConfig,
    CommuneEmanation,
    CommuneLoop,
    CommuneModule,
    CommuneRecord,
    CommuneWorkLoop,
)
from ghoshell_moss.ghosts.dolores.emanation.workspace import WorkspaceArbiter
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore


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


def _bus(tmp_path: Path) -> LocalMessageBus:
    return LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss",
    )


def _module(
        tmp_path: Path,
        *,
        bus: MessageBus | None = None,
        arbiter: WorkspaceArbiter | None = None,
        config: CommuneConfig | None = None,
) -> CommuneModule:
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    project.mkdir(parents=True, exist_ok=True)
    ghost.mkdir(parents=True, exist_ok=True)
    container = Container()
    if bus is not None:
        container.set(MessageBus, bus)
    return CommuneModule(
        meta=CommuneEmanation(),
        connection=None,  # type: ignore[arg-type] — no run opens a real transport here
        context=_ctx(project, ghost),
        mementos=DoloresMementoManager(
            ghost / ".memento", logger=logging.getLogger("test"),
        ),
        arbiter=arbiter or WorkspaceArbiter(),
        config=config or CommuneConfig(wait_poll_interval=0.02),
        container=container,
    )


class _ScriptSession:
    """A scripted emanation session — just enough for the commune/work loops."""

    def __init__(self, *, steer=None, anchor_turn: int = 1, anchor_seq: int = 5) -> None:
        self.steer_fn = steer
        self.turn = anchor_turn
        self.seq = anchor_seq
        self.injected: list[list] = []
        self.turns = 0
        self.folds: list[tuple[int, str]] = []
        self.archived = False
        self.busy = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def inject(self, messages):
        self.injected.append(list(messages))

    async def steer(self, messages):
        self.turns += 1
        result = await self.steer_fn(self, messages, self.turns)
        self.turn = result.turn
        return result

    async def to_anchor(self):
        return DshSessionAnchor(session_id="fake-session", turn=self.turn, seq=self.seq)

    async def is_busy(self):
        return self.busy

    async def archive(self):
        self.archived = True

    async def fold(self, *, cut_turn: int, notice: str):
        self.folds.append((cut_turn, notice))

    def read_inbox(self):
        return [], []

    async def wait_messagebox_hint(self, timeout: float):
        await asyncio.sleep(min(timeout, 30))
        return None


class _BlockingSession:
    """A session whose opening never completes — keeps a spawned work 'running'."""

    async def __aenter__(self):
        await asyncio.Event().wait()
        return self

    async def __aexit__(self, *exc):
        return None


def test_commune_is_the_shipped_declaration():
    from ghoshell_moss.ghosts.dolores.emanation.kinds.commune import commune

    assert isinstance(commune, CommuneEmanation)
    assert commune.kind() == "commune"
    assert commune.default_child is True


# ── creation ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_create_commune_requires_an_existing_directory_and_records_the_line(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    field.mkdir(parents=True)
    try:
        async with module:
            receipt = await module.create_commune("Field One", "field", "maintain field", works=3)
            assert "[commune] commune/field-one created" in receipt
            assert str(field.resolve()) in receipt
            assert "works 3 slot(s)" in receipt
            record = module.require_record("field-one")
            assert record is not None
            assert record.parent == "" and record.owner == "ego"
            assert record.path == str(field.resolve())
            assert record.works_remaining == 3
            # The durable record and the memento branch exist.
            owner = module.mementos.get(COMMUNE_OWNER)
            branch = await owner.aget_branch("field-one")
            assert branch is not None
            doc = CommuneRecord.from_file(branch.path / COMMUNE_FILE)
            assert doc is not None and doc.name == "field-one" and doc.room == record.room
            # The directory is claimed under the commune holder.
            assert module.arbiter.holder_of(field) == "commune/field-one"
            # The room belongs to the commune; the ego has no view in it.
            box = bus.account("emanation/commune/field-one")
            assert record.room in {view.room for view in box.views()}
            assert bus.account("ghost/moss").view(record.room) is None
            # Refusals: missing dir, project home, duplicate name, empty description.
            missing = await module.create_commune("nope", "missing-dir", "d")
            home = await module.create_commune("home", ".", "d")
            duplicate = await module.create_commune("field-one", "field", "again")
            empty = await module.create_commune("empty", "field", "  ")
            outside_dir = tmp_path / "outside"
            outside_dir.mkdir()
            outside = await module.create_commune("outside", str(outside_dir), "outside")
            assert "does not exist" in missing
            assert "inside the project home or the ghost home" in outside
            assert "home root itself" in home
            assert "already exists" in duplicate
            assert "description must not be empty" in empty
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_a_sub_commune_forks_the_branch_and_carves_its_budget(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    sub = field / "sub"
    sub.mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "parent", works=4)
            receipt = await module.create_commune(
                "sub", "sub", "child", works=2, parent="alpha",
            )
            assert "commune/sub created" in receipt
            parent = module.require_record("alpha")
            child = module.require_record("sub")
            assert parent is not None and child is not None
            assert child.parent == "alpha" and child.owner == "alpha"
            assert child.works_remaining == 2
            # A sub-commune costs one node slot plus its quota: 4 - (1 + 2) = 1.
            assert parent.works_remaining == 1
            assert parent.children_list() == ["sub"]
            assert module.arbiter.holder_of(sub) == "commune/sub"
            owner = module.mementos.get(COMMUNE_OWNER)
            assert await owner.aget_branch("sub") is not None
            # Over-allocating the parent's remaining budget is refused.
            other = field / "other"
            other.mkdir()
            over = await module.create_commune(
                "other", "other", "too big", works=5, parent="alpha",
            )
            assert "exceeds the parent's remaining budget" in over
            assert module.require_record("other") is None
    finally:
        bus.close()


# ── goals / wait ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_assign_goal_queues_once_and_refuses_while_busy(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    (tmp_path / "project" / "field").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor")
            receipt = await module.assign_goal("alpha", "maintain the facts")
            loop = module.pending_loops()["alpha"]
            assert isinstance(loop, CommuneLoop)
            assert "queued" in receipt and "goal for `alpha`" in receipt
            assert loop.goal_text == "maintain the facts"
            busy = await module.assign_goal("alpha", "another goal")
            assert "busy with a goal" in busy
            empty = await module.assign_goal("alpha", "   ")
            # The empty text is checked before the busy state.
            assert "must not be empty" in empty
            missing = await module.assign_goal("missing", "x")
            assert "no commune `missing`" in missing
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_a_goal_run_ends_on_terminal_status_and_reports_to_the_creator(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    field.mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor")
            await module.assign_goal("alpha", "maintain the facts")
            loop = module.pending_loops()["alpha"]
            seen: dict = {}
            sessions: list[_ScriptSession] = []

            async def _steer(session, messages, n):
                await loop.set_goal_status(module, "done", "facts updated")
                return SimpleNamespace(turn=n, final_response="done")

            async def _factory(**kwargs):
                seen.update(kwargs)
                session = _ScriptSession(steer=_steer, anchor_turn=1, anchor_seq=5)
                sessions.append(session)
                return session

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            outputs: list = []
            await loop.run(
                module, DshSessionAnchor(session_id="ego", turn=1, seq=1), outputs.append,
            )

            assert seen["workspace"] == field.resolve()
            assert seen["writable"] == field.resolve()
            # A goal opens from facts by default: fresh conversation, no ego-context fork.
            assert seen["anchor"] is None
            assert "goal" in " ".join(seen["position_paragraphs"]).lower()
            channel_names = {channel.name() for channel in seen["channels"]}
            assert {"ground", "memento"} <= channel_names
            assert sessions[0].archived is True
            goal_inputs = sessions[0].injected[0]
            assert goal_inputs[0].meta.tag == "commune_goal"
            assert "maintain the facts" in goal_inputs[0].to_content_string()
            # One compressed report to the creator.
            report = outputs[-1]
            message = report.messages[0]
            assert message.meta.tag == "commune_goal"
            assert message.meta.attributes["status"] == "done"
            assert message.meta.attributes["commune"] == "alpha"
            assert "facts updated" in message.to_content_string()
            # The terminal status is recorded and committed on the commune's own line.
            record = module.require_record("alpha")
            assert record is not None
            assert record.goal_status == "done" and record.goal_summary == "facts updated"
            owner = module.mementos.get(COMMUNE_OWNER)
            branch = await owner.aget_branch("alpha")
            commits = await branch.acommits()
            view = await owner.aresolve_commit(f"{branch.index}-{commits[-1].seq}")
            assert view is not None and view.note is not None
            assert "goal done:" in (view.note.message or "")
            assert "facts updated" in (view.note.message or "")
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_goal_anchor_forks_a_memento_anchor_and_zero_context_keeps_memory(tmp_path: Path):
    from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionRef

    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    field.mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor")
            control = module.control_for("alpha")
            ref = await control.commit(
                "seed",
                anchor=DshSessionRef(
                    session_id="seed-session", start_turn=0, end_turn=1, end_seq=2,
                ),
            )
            assert ref is not None
            index = await control.branch_index()
            bad = await module.assign_goal("alpha", "x", anchor="nope/1-1")
            assert "does not resolve" in bad
            assert module.live_commune_loop("alpha") is None

            receipt = await module.assign_goal(
                "alpha", "with seed", anchor=f"commune/{index}-{ref.seq}",
            )
            assert "goal for `alpha`" in receipt
            loop = module.pending_loops()["alpha"]
            seen: dict = {}

            async def _steer(session, messages, n):
                await loop.set_goal_status(module, "done", "ok")
                return SimpleNamespace(turn=n, final_response="ok")

            async def _factory(**kwargs):
                seen.update(kwargs)
                return _ScriptSession(steer=_steer, anchor_turn=1, anchor_seq=5)

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            await loop.run(
                module, DshSessionAnchor(session_id="ego", turn=1, seq=1), lambda _: None,
            )
            assert seen["anchor"] is not None
            assert seen["anchor"].session_id == "seed-session"
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_replan_commit_folds_the_context_after_the_turn(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    (tmp_path / "project" / "field").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor")
            await module.assign_goal("alpha", "establish the ground")
            loop = module.pending_loops()["alpha"]
            control = module.control_for("alpha")
            sessions: list[_ScriptSession] = []

            async def _steer(session, messages, n):
                if n == 1:
                    receipt = await loop.record_commit(
                        module, control, "establish note", "what holds", "replan",
                    )
                    assert "folds" in receipt
                    return SimpleNamespace(turn=1, final_response="noted")
                await loop.set_goal_status(module, "done", "established")
                return SimpleNamespace(turn=2, final_response="done")

            async def _factory(**kwargs):
                session = _ScriptSession(steer=_steer, anchor_turn=1, anchor_seq=2)
                sessions.append(session)
                return session

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            outputs: list = []
            await loop.run(
                module, DshSessionAnchor(session_id="ego", turn=1, seq=1), outputs.append,
            )
            session = sessions[0]
            assert len(session.folds) == 1
            cut_turn, notice = session.folds[0]
            assert cut_turn == 1 and "establish note" in notice
            owner = module.mementos.get(COMMUNE_OWNER)
            branch = await owner.aget_branch("alpha")
            commits = await branch.acommits()
            first = await owner.aresolve_commit(f"{branch.index}-{commits[0].seq}")
            assert first is not None and first.note is not None
            assert (first.note.message or "").startswith("replan: establish note")
            assert module.require_record("alpha").goal_status == "done"
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_wait_parks_until_a_work_settles_then_wakes_once(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "w1").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor", works=2)
            await module.assign_goal("alpha", "run a probe and merge")
            loop = module.pending_loops()["alpha"]
            assert isinstance(loop, CommuneLoop)

            work_steered = asyncio.Event()
            release_work = asyncio.Event()
            receipts: list[str] = []
            sessions: dict[str, _ScriptSession] = {}

            async def _commune_steer(session, messages, n):
                if n == 1:
                    receipts.append(await loop.register_wait(module, "w1", "all", None))
                    return SimpleNamespace(turn=1, final_response="waiting")
                retired = await module.retire_work("alpha", "w1")
                assert "retired" in retired
                await loop.set_goal_status(module, "done", "merged report")
                return SimpleNamespace(turn=2, final_response="done")

            async def _work_steer(session, messages, n):
                work_steered.set()
                await release_work.wait()
                return SimpleNamespace(turn=n, final_response="probe done")

            async def _factory(**kwargs):
                if kwargs["name"] == "alpha":
                    session = _ScriptSession(steer=_commune_steer, anchor_turn=1, anchor_seq=9)
                else:
                    session = _ScriptSession(steer=_work_steer, anchor_turn=1, anchor_seq=4)
                sessions[kwargs["name"]] = session
                return session

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            await module.spawn_work("alpha", "w1", "probe the field", name="w1")
            await asyncio.wait_for(work_steered.wait(), 2.0)

            outputs: list = []
            runner = asyncio.create_task(
                loop.run(module, DshSessionAnchor(session_id="ego", turn=1, seq=1), outputs.append),
            )
            for _ in range(200):
                if loop.parked:
                    break
                await asyncio.sleep(0.01)
            assert loop.parked is True
            # The first receipt said pending, and the goal notice is pending while parked.
            assert receipts and "pending: waiting for 1 target(s) (all)" in receipts[0]
            assert module.require_record("alpha").goal_status == "pending"
            overwrite = await loop.register_wait(module, "w1", "any", None)
            assert "already registered" in overwrite

            # Let the work finish its turn and park: the commune wakes exactly once.
            release_work.set()
            await asyncio.wait_for(runner, 5.0)
            wake_inputs = sessions["alpha"].injected[-1]
            wake_text = " ".join(message.to_content_string() for message in wake_inputs)
            assert "wait is satisfied" in wake_text
            assert "work w1: settled" in wake_text
            assert "probe done" in wake_text
            assert module.require_record("alpha").goal_status == "done"
    finally:
        bus.close()


# ── works ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_spawn_work_validates_books_budget_and_claim_room_and_retires(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "w1" / "sub").mkdir(parents=True)
    (field / "w2").mkdir(parents=True)
    (field / "w3").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor", works=2)

            async def _factory(**kwargs):
                return _BlockingSession()

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            receipt = await module.spawn_work("alpha", "w1", "probe the field", name="probe")
            assert "work `probe` started" in receipt
            assert "works left 1" in receipt
            assert module.require_record("alpha").works_remaining == 1
            assert module.arbiter.holder_of(field / "w1") == "commune/alpha-work-probe"
            assert module.live_for("alpha-work-probe") is not None
            work_account = bus.account("emanation/commune/alpha-work-probe")
            record = module.require_record("alpha")
            assert record is not None
            assert record.room in {view.room for view in work_account.views()}
            box = bus.account("emanation/commune/alpha")
            latest = box.read(record.room, offset=0)[-1]
            assert latest.message_type == "system/work"
            assert "work probe started" in latest.body

            # Sibling overlap under the same commune is refused; the slot is untouched.
            nested = await module.spawn_work("alpha", "w1/sub", "late", name="late")
            outside = await module.spawn_work("alpha", "../outside", "x", name="outside")
            missing = await module.spawn_work("alpha", "nope", "x", name="miss")
            assert "workspace occupied by commune/alpha-work-probe" in nested
            assert "subdirectory" in outside
            assert "does not exist" in missing
            assert module.require_record("alpha").works_remaining == 1

            # The second slot is spent; the third is refused by the budget.
            second = await module.spawn_work("alpha", "w2", "second probe", name="probe2")
            exhausted = await module.spawn_work("alpha", "w3", "third", name="probe3")
            assert "work `probe2` started" in second
            assert "budget exhausted" in exhausted
            assert module.require_record("alpha").works_remaining == 0

            retired = await module.retire_work("alpha", "probe")
            assert "[commune] work `probe` retired" in retired
            assert module.live_for("alpha-work-probe") is None
            assert module.require_record("alpha").works_remaining == 1
            assert work_account.view(record.room) is None
            # The work claim is gone; only its commune's claim still covers the directory.
            assert module.arbiter.holder_of(field / "w1") == "commune/alpha"
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_retire_star_sweeps_all_works_and_leaves_sub_communes(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "w1").mkdir(parents=True)
    (field / "w2").mkdir(parents=True)
    (field / "kid").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor", works=4)
            await module.create_commune("kid", "kid", "child", works=1, parent="alpha")

            async def _factory(**kwargs):
                return _BlockingSession()

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            await module.spawn_work("alpha", "w1", "one", name="probe")
            await module.spawn_work("alpha", "w2", "two", name="probe2")
            assert module.require_record("alpha").works_remaining == 0

            swept = await module.retire_from_commune("alpha", "*")
            assert "work `probe` retired" in swept
            assert "work `probe2` retired" in swept
            assert module.live_for("alpha-work-probe") is None
            assert module.live_for("alpha-work-probe2") is None
            assert module.require_record("alpha").works_remaining == 2
            # `*` sweeps works only — the idle sub-commune and its quota stay.
            assert module.require_record("kid") is not None
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_goal_done_is_refused_while_children_are_live(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "sub").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "parent", works=4)
            await module.create_commune("sub", "sub", "child", works=1, parent="alpha")
            await module.assign_goal("sub", "child goal", parent_commune="alpha")
            await module.assign_goal("alpha", "parent goal")
            loop = module.pending_loops()["alpha"]
            assert isinstance(loop, CommuneLoop)

            refused = await loop.set_goal_status(module, "done", "done early")
            assert "live children remain" in refused
            assert "commune sub" in refused
            assert module.require_record("alpha").goal_status != "done"

            # Recursive stop clears the queued child, then the goal may finish.
            await module.stop("alpha", "test")
            assert module.live_for("sub") is None
            done = await loop.set_goal_status(module, "done", "built")
            assert "[commune] goal done" in done
            assert module.require_record("alpha").goal_status == "done"
    finally:
        bus.close()


# ── visibility and retirement ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_ego_notice_shows_only_top_level_communes_with_a_child_count(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "sub").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "parent", works=4)
            await module.create_commune("sub", "sub", "child", works=1, parent="alpha")
            chan = module.as_ego_channel()
            async with chan.bootstrap() as runtime:
                await runtime.refresh_metas()
                notices = dict(runtime.self_meta().named_notices)
            assert "alpha" in notices and "sub" not in notices
            text = notices["alpha"]
            assert "parent" in text
            assert "1 sub-commune(s)" in text
            assert "works left 2" in text
            meta = await module.describe_communes()
            assert "commune/alpha" in meta and "commune/sub" not in meta
            assert "1 sub-commune(s): sub" in meta
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_retire_commune_recurses_and_releases_claims_and_branches(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "sub").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "parent", works=4)
            await module.create_commune("sub", "sub", "child", works=1, parent="alpha")
            receipt = await module.retire_commune("alpha")
            assert "commune `alpha` retired" in receipt
            assert module.require_record("alpha") is None
            assert module.require_record("sub") is None
            assert module.arbiter.holder_of(field) is None
            assert module.arbiter.holder_of(field / "sub") is None
            owner = module.mementos.get(COMMUNE_OWNER)
            assert await owner.aget_branch("alpha", archived=False) is None
            assert await owner.aget_branch("alpha", archived=True) is not None
            assert await owner.aget_branch("sub", archived=False) is None
            assert await owner.aget_branch("sub", archived=True) is not None
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_the_commune_main_channel_mounts_the_goal_notice_and_its_verbs(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    (tmp_path / "project" / "field").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor")
            await module.assign_goal("alpha", "maintain the facts")
            loop = module.pending_loops()["alpha"]
            control = module.control_for("alpha")
            session = await module.new_emanation_session(
                name="alpha",
                description="commune alpha",
                position_paragraphs=[],
                main_commands=loop.main_commands(module, control),
                channels=[],
            )
            main = session.build_main_channel()
            # The main channel keeps its model notice and primitives; the commune channel
            # carries the goal notice and the commune verbs.
            main_notices = await main.build.get_named_notices()
            assert "model" in main_notices and "goal" not in main_notices
            # An emanation body has the primitives minus `exec` (exec is the ego's hand:
            # it spawns processes and reaches the IoC, bypassing the session's boundary).
            commands = set(main.build.own_commands())
            assert {"sleep", "noop", "mark_observe"} <= commands
            assert "exec" not in commands
            children = main.build.get_children()
            assert "commune" in children
            commune_channel = children["commune"]
            notices = await commune_channel.build.get_named_notices()
            assert "goal" in notices
            goal_notice = notices["goal"]
            assert "running" in goal_notice and "maintain the facts" in goal_notice
            commands = set(commune_channel.build.own_commands())
            assert {"goal", "wait", "work", "commune", "sub_goal", "retire", "commit"} <= commands
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_records_restore_and_reclaim_after_a_restart(tmp_path: Path):
    bus = _bus(tmp_path)
    arbiter = WorkspaceArbiter()
    field = tmp_path / "project" / "field"
    (field / "sub").mkdir(parents=True)
    try:
        module = _module(tmp_path, bus=bus, arbiter=arbiter)
        async with module:
            await module.create_commune("alpha", "field", "parent", works=4)
            await module.create_commune("sub", "sub", "child", works=1, parent="alpha")
        assert arbiter.holder_of(field) is None

        restarted = _module(tmp_path, bus=bus, arbiter=arbiter)
        async with restarted:
            parent = restarted.require_record("alpha")
            child = restarted.require_record("sub")
            assert parent is not None and child is not None
            assert parent.path == str(field.resolve())
            assert parent.parent == "" and child.parent == "alpha"
            assert parent.children_list() == ["sub"]
            # Quota accounting survives: one node slot plus the child's carved quota.
            assert parent.works_remaining == 2
            assert child.works_remaining == 1
            # Directories are re-claimed, hierarchy intact.
            assert restarted.arbiter.holder_of(field) == "commune/alpha"
            assert restarted.arbiter.holder_of(field / "sub") == "commune/sub"
    finally:
        bus.close()


# ── review-driven contract tests ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_sub_commune_goal_needs_its_parent_and_wait_waits_for_its_loop(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "sub").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "parent", works=4)
            await module.create_commune("sub", "sub", "child", works=1, parent="alpha")
            # Ego cannot drive a sub-commune: only its parent may give it goals.
            denied = await module.assign_goal("sub", "from the ego")
            assert "only its parent commune can give it goals" in denied
            await module.assign_goal("sub", "child goal", parent_commune="alpha")
            child_record = module.require_record("sub")
            # Terminal record while the child loop is still alive is not settled.
            child_record.goal_status = "done"
            lines, settled = module.wait_status("alpha", ["sub"], "all")
            assert settled is False and "finishing" in lines[0]
            # Once the loop is gone the wait is satisfied and the parent may finish.
            await module.stop("sub", "test")
            lines, settled = module.wait_status("alpha", ["sub"], "all")
            assert settled is True
            await module.assign_goal("alpha", "parent goal")
            loop = module.pending_loops()["alpha"]
            done = await loop.set_goal_status(module, "done", "parent done")
            assert "[commune] goal done" in done
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_a_session_setup_failure_marks_the_goal_failed(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    (tmp_path / "project" / "field").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor")
            await module.assign_goal("alpha", "do it")
            loop = module.pending_loops()["alpha"]

            async def _broken(**kwargs):
                raise RuntimeError("session setup exploded")

            module.new_emanation_session = _broken  # type: ignore[method-assign]
            with pytest.raises(RuntimeError, match="session setup exploded"):
                await loop.run(
                    module, DshSessionAnchor(session_id="ego", turn=1, seq=1), lambda _: None,
                )
            record = module.require_record("alpha")
            assert record is not None and record.goal_status == "failed"
            assert "before the goal reached a terminal status" in record.goal_summary
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_work_names_are_retired_before_reuse_and_namespaces_stay_disjoint(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "w1").mkdir(parents=True)
    (field / "sub").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "parent", works=3)
            reserved = await module.create_commune("alpha-work-x", "sub", "reserved", parent="alpha")
            assert "`-work-`" in reserved

            async def _factory(**kwargs):
                return _BlockingSession()

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            first = await module.spawn_work("alpha", "w1", "probe", name="probe")
            assert "work `probe` started" in first
            again = await module.spawn_work("alpha", "w1", "probe", name="probe")
            assert "already exists" in again or "occupied" in again
            assert module.require_record("alpha").works_remaining == 2

            # A sub-commune cannot take the name of a work under the same parent.
            clash = await module.create_commune("probe", "sub", "child", works=1, parent="alpha")
            assert "already a work name" in clash

            retired = await module.retire_work("alpha", "probe")
            assert "work `probe` retired" in retired
            assert module.require_record("alpha").works_remaining == 3
            reused = await module.spawn_work("alpha", "w1", "probe again", name="probe")
            assert "work `probe` started" in reused
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_spawn_work_add_failure_releases_view_slot_and_claim(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "w1").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor", works=2)

            async def _broken_add(loop):
                raise RuntimeError("registry refused the run")

            module.add = _broken_add  # type: ignore[method-assign]
            receipt = await module.spawn_work("alpha", "w1", "probe", name="probe")
            assert "could not start work" in receipt
            record = module.require_record("alpha")
            assert record is not None and record.works_remaining == 2
            assert module.arbiter.holder_of(field / "w1") == "commune/alpha"
            account = bus.account("emanation/commune/alpha-work-probe")
            assert account.view(record.room) is None
            # The room still exists with only the owner view.
            owner_view = bus.account("emanation/commune/alpha").view(record.room)
            assert owner_view is not None
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_restart_prunes_stale_work_views_and_fails_a_running_goal(tmp_path: Path):
    bus = _bus(tmp_path)
    arbiter = WorkspaceArbiter()
    field = tmp_path / "project" / "field"
    field.mkdir(parents=True)
    try:
        module = _module(tmp_path, bus=bus, arbiter=arbiter)
        async with module:
            await module.create_commune("alpha", "field", "parent", works=2)
            record = module.require_record("alpha")
            assert record is not None
            room = bus.account("emanation/commune/alpha").room_at(record.room)
            stale = "emanation/commune/alpha-work-old"
            room.add(stale, alias="old")
            record.goal_status = "running"
            module.save_record(record)
        assert bus.account("emanation/commune/alpha-work-old").view(record.room) is not None

        restarted = _module(tmp_path, bus=bus, arbiter=arbiter)
        async with restarted:
            restored = restarted.require_record("alpha")
            assert restored is not None
            assert restored.goal_status == "failed"
            assert "restart" in restored.goal_summary
            assert bus.account("emanation/commune/alpha-work-old").view(restored.room) is None
            owner_view = bus.account("emanation/commune/alpha").view(restored.room)
            assert owner_view is not None
            assert restored.works_remaining == 2
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_retiring_and_recreating_a_commune_gets_a_fresh_room(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    field.mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "first", works=1)
            first_room = module.require_record("alpha").room
            box = bus.account("emanation/commune/alpha")
            first_messages = len(box.read(first_room, offset=0))
            await module.retire_commune("alpha")

            await module.create_commune("alpha", "field", "second", works=1)
            second_room = module.require_record("alpha").room
            assert second_room != first_room
            box = bus.account("emanation/commune/alpha")
            second_messages = box.read(second_room, offset=0)
            assert len(second_messages) == 1
            assert "commune alpha created" in second_messages[0].body
            # The retired incarnation's room keeps its own ledger.
            assert len(box.read(first_room, offset=0)) == first_messages
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_the_works_budget_bounds_the_sub_commune_tree(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "sub" / "deep").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("root", "field", "root", works=2)
            child = await module.create_commune(
                "child", "sub", "child", works=1, parent="root",
            )
            assert "commune/child created" in child
            root = module.require_record("root")
            assert root is not None and root.works_remaining == 0
            grand = await module.create_commune(
                "grand", "deep", "grand", works=1, parent="child",
            )
            assert "slot(s) left" in grand or "exceeds" in grand
            assert module.require_record("grand") is None
            retired = await module.retire_commune("child")
            assert "returned" in retired
            assert module.require_record("root").works_remaining == 2
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_a_work_ending_by_ttl_releases_slot_claim_and_view(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(
        tmp_path, bus=bus, config=CommuneConfig(idle_timeout=0.2, wait_poll_interval=0.02),
    )
    field = tmp_path / "project" / "field"
    (field / "w1").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor", works=1)

            async def _steer(session, messages, n):
                return SimpleNamespace(turn=n, final_response="probe done")

            async def _factory(**kwargs):
                return _ScriptSession(steer=_steer, anchor_turn=1, anchor_seq=2)

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            await module.spawn_work("alpha", "w1", "probe", name="probe")
            for _ in range(400):
                if module.live_for("alpha-work-probe") is None:
                    break
                await asyncio.sleep(0.02)
            assert module.live_for("alpha-work-probe") is None
            record = module.require_record("alpha")
            assert record is not None and record.works_remaining == 1
            assert module.arbiter.holder_of(field / "w1") == "commune/alpha"
            assert bus.account("emanation/commune/alpha-work-probe").view(record.room) is None
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_commit_ops_are_limited_and_work_target_renders_in_the_op_line(tmp_path: Path):
    from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionRef

    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    (tmp_path / "project" / "field").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor")
            await module.assign_goal("alpha", "x")
            loop = module.pending_loops()["alpha"]
            control = module.control_for("alpha")
            seen: dict = {}

            async def _steer(session, messages, n):
                seen["bad"] = await loop.record_commit(module, control, "t", "b", "bogus")
                seen["ok"] = await loop.record_commit(module, control, "t", "b", "")
                await loop.set_goal_status(module, "done", "done")
                return SimpleNamespace(turn=1, final_response="ok")

            async def _factory(**kwargs):
                return _ScriptSession(steer=_steer, anchor_turn=1, anchor_seq=2)

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            await loop.run(
                module, DshSessionAnchor(session_id="ego", turn=1, seq=1), lambda _: None,
            )
            assert "must be empty or `replan`" in seen["bad"]
            assert "committed at" in seen["ok"]
            owner = module.mementos.get(COMMUNE_OWNER)
            branch = await owner.aget_branch("alpha")
            commits = await branch.acommits()
            # The record commit plus the terminal commit can share a turn span; the record is
            # the first commit and an op with a target renders as `work(<name>): <title>`.
            ref = await control.commit(
                "wrote hello\n\nbody", op="work", target="w1",
                anchor=DshSessionRef(session_id="s", start_turn=0, end_turn=1),
            )
            assert ref is not None
            commits = await branch.acommits()
            view = await owner.aresolve_commit(f"{branch.index}-{commits[-1].seq}")
            assert view is not None and view.note is not None
            assert (view.note.message or "").startswith("work(w1): wrote hello")
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_a_freshly_started_work_can_be_retired_before_its_task_runs(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    field = tmp_path / "project" / "field"
    (field / "w1").mkdir(parents=True)
    try:
        async with module:
            await module.create_commune("alpha", "field", "field governor", works=1)

            async def _factory(**kwargs):
                return _BlockingSession()

            module.new_emanation_session = _factory  # type: ignore[method-assign]
            await module.spawn_work("alpha", "w1", "probe", name="probe")
            # Retire immediately, before the freshly created task has run: the loop must not
            # leak in the registry and the claim/slot/view must still be released.
            retired = await module.retire_work("alpha", "probe")
            assert "work `probe` retired" in retired
            assert module.live_for("alpha-work-probe") is None
            record = module.require_record("alpha")
            assert record is not None and record.works_remaining == 1
            assert module.arbiter.holder_of(field / "w1") == "commune/alpha"
            assert bus.account("emanation/commune/alpha-work-probe").view(record.room) is None
    finally:
        bus.close()
