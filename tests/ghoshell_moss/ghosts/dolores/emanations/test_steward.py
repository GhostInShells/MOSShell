"""The steward kind — a field is delegated while its line exists, and no longer.

These tests never touch dsh: they cover the address arithmetic, the eligibility rules, the three
verbs, and what a turn's acts produce. A run's own turn loop is exercised live, not here.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionRef
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationInfo
from ghoshell_moss.ghosts.dolores.emanation.kinds.steward import (
    STEWARD_OWNER,
    StewardConfig,
    StewardEmanation,
    StewardLoop,
    StewardModule,
    field_branch,
    field_instance,
    normalize_field,
)
from ghoshell_moss.ghosts.dolores.emanation.kinds.worker import WorkerConfig, WorkerEmanation, WorkerModule
from ghoshell_moss.ghosts.dolores.emanation.scope import scope_key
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


def _module(tmp_path: Path) -> StewardModule:
    project = tmp_path / "project"
    ghost = tmp_path / "ghost"
    project.mkdir()
    ghost.mkdir()
    return StewardModule(
        meta=StewardEmanation(),
        connection=None,  # type: ignore[arg-type] — no run opens a session here
        context=_ctx(project, ghost),
        mementos=DoloresMementoManager(tmp_path / "memento", logger=logging.getLogger("test")),
        journal=None,
        config=StewardConfig(),
    )


def _field(tmp_path: Path, *parts: str, ground: bool = True, home: str = "project") -> Path:
    path = tmp_path / home / Path(*parts)
    path.mkdir(parents=True, exist_ok=True)
    if ground:
        (path / "GROUND.md").write_text("# a field\n", encoding="utf-8")
    return path.resolve()


def _loop(module: StewardModule, field: Path, name: str = "probe") -> StewardLoop:
    return StewardLoop(
        info=EmanationInfo(kind="steward", name=name),
        field=field,
        project_home=module.context.project_home,
        ghost_home=module.context.ghost_home,
        config=module.config,
        first="what is here?",
    )


# ── the declaration ──────────────────────────────────────────────────────


def test_the_steward_declaration_exists_but_is_not_shipped_while_it_is_reworked():
    from ghoshell_moss.ghosts.dolores.emanation.kinds import openbox
    from ghoshell_moss.ghosts.dolores.emanation.kinds.steward import steward

    assert isinstance(steward, StewardEmanation)
    assert steward.kind() == "steward"
    assert "steward" not in openbox.__all__


# ── the field's identity ─────────────────────────────────────────────────


def test_a_ghost_field_can_be_addressed_the_way_it_is_spoken(tmp_path: Path):
    module = _module(tmp_path)
    field = _field(tmp_path, "journal", home="ghost")

    resolved = normalize_field("journal", module.context.project_home, module.context.ghost_home)

    assert resolved == field
    assert scope_key(field, module.context.project_home, module.context.ghost_home) == "ghost:journal"


def test_a_branch_is_named_from_the_relative_path_and_survives_a_rebuild(tmp_path: Path):
    home = tmp_path / "project"
    one = _field(tmp_path, "one", "foo")
    two = _field(tmp_path, "two", "foo")

    assert field_branch(one, home) == field_branch(one, home)
    assert field_branch(one, home) != field_branch(two, home)
    assert field_branch(one, home).startswith("steward-foo-")
    assert field_instance(one, home) != field_instance(two, home)


# ── eligibility ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_field_is_a_directory_but_not_a_whole_home(tmp_path: Path):
    """A missing ground is a debt the first ask pays; a whole home is not a field at all."""
    module = _module(tmp_path)
    _field(tmp_path, "bare", ground=False)

    async with module:
        no_ground = await module.establish("bare")
        project_root = await module.establish(str(module.context.project_home))
        ghost_root = await module.establish(str(module.context.ghost_home))

    assert "is delegated" in no_ground
    assert "No GROUND.md yet" in no_ground
    assert "project root" in project_root
    assert "ghost home" in ghost_root


@pytest.mark.asyncio
async def test_two_fields_may_not_overlap(tmp_path: Path):
    module = _module(tmp_path)
    _field(tmp_path, "pkg", "inner")
    _field(tmp_path, "pkg")

    async with module:
        await module.establish("pkg/inner")
        receipt = await module.establish("pkg")

    assert "overlaps" in receipt


# ── the three verbs ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_establish_delegates_without_opening_a_session(tmp_path: Path):
    module = _module(tmp_path)
    field = _field(tmp_path, "journal", home="ghost")

    async with module:
        receipt = await module.establish("journal")
        assert "is delegated" in receipt
        assert "No session is open" in receipt
        # The line exists; nothing is running.
        assert module.governed() == [field]
        assert module.running_loops() == {}
        assert module.pending_loops() == {}
        again = await module.establish("journal")

    assert "already has a steward" in again


@pytest.mark.asyncio
async def test_ask_refuses_an_undelegated_field_and_queues_one_for_a_delegated_one(tmp_path: Path):
    module = _module(tmp_path)
    _field(tmp_path, "journal", home="ghost")

    async with module:
        refused = await module.ask("journal", "what changed?")
        await module.establish("journal")
        queued = await module.ask("journal", "what changed?")
        live = module.pending_loops()

    assert "no steward" in refused
    assert "queued" in queued
    assert len(live) == 1
    loop = next(iter(live.values()))
    assert loop.field.name == "journal"


@pytest.mark.asyncio
async def test_a_second_ask_feeds_the_live_steward_instead_of_starting_another(tmp_path: Path):
    module = _module(tmp_path)
    _field(tmp_path, "journal", home="ghost")

    async with module:
        await module.establish("journal")
        await module.ask("journal", "first")
        fed = await module.ask("journal", "second")
        live = module.pending_loops()

    assert "delivered" in fed
    assert len(live) == 1


@pytest.mark.asyncio
async def test_retire_archives_the_line_and_returns_the_field(tmp_path: Path):
    module = _module(tmp_path)
    _field(tmp_path, "journal", home="ghost")

    async with module:
        await module.establish("journal")
        receipt = await module.retire("journal")
        assert module.governed() == []
        again = await module.retire("journal")

    assert "retired" in receipt
    assert "archived" in receipt
    assert "nothing to retire" in again


# ── the run's words and acts ─────────────────────────────────────────────


def test_state_notice_names_the_field_and_its_line(tmp_path: Path):
    module = _module(tmp_path)
    field = _field(tmp_path, "journal", home="ghost")
    loop = _loop(module, field)

    notice = loop.state_notice()

    assert "idled" in notice
    assert str(field) in notice
    assert field_branch(field, module.context.project_home, module.context.ghost_home) in notice


def test_the_reminder_paragraphs_state_the_two_acts_and_the_ttl(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _field(tmp_path, "journal", home="ghost"))

    text = "\n".join(loop.reminder_paragraphs())

    assert "`answer(title, text__)`" in text
    assert "`commit(title, text__)`" in text
    assert "GROUND.md" in text
    # The frame is the session's: a kind never writes the container itself.
    assert "<emanation-reminder" not in text


def test_an_answer_is_explicit_and_leaves_no_anchor(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _field(tmp_path, "journal", home="ghost"))
    outputs: list = []

    empty = loop.answer(outputs.append, "", "")
    receipt = loop.answer(outputs.append, "read only", "nothing changed")

    assert "needs a one-line title" in empty
    assert "answered" in receipt
    # Between asks a human is talking to us: the answer speaks at once, and it is an answer —
    # a read leaves the line alone, so nothing committed was emitted.
    assert len(outputs) == 1
    message = outputs[0].messages[0]
    assert message.meta.tag == "steward_answer"
    assert message.meta.attributes["from"] == "steward"
    assert "read only" in message.to_content_string()


def test_a_commit_can_record_the_line_it_governs(tmp_path: Path):
    """The control must have a commit anchor bound.

    Without one, `commit` raises `no memento commit anchor is bound` *after* the steward has
    already edited the field: the work lands and the record does not, which is the worse half
    of a half-write. The `commit` act itself needs a live session to cut a span, so this pins
    the line's side of the contract — a control that can write at all.
    """
    module = _module(tmp_path)
    loop = _loop(module, _field(tmp_path, "journal", home="ghost"))

    async def _record():
        control = await loop._open_line(module)
        assert control.can_commit
        loop._pending_ref = DshSessionRef(session_id="s-1", start_turn=0, end_turn=1)
        async with control:
            return await control.commit("governed", op="maintain", metadata={"scope": "journal"})

    ref = asyncio.run(_record())

    assert ref is not None


# ── the run's ending: the conversation goes away ────────────────────────


class _Talking:
    """Stand-in for a session: only what `_settle` asks for."""

    def __init__(self, *, busy: bool = False) -> None:
        self.busy = busy
        self.archived = False

    async def is_busy(self) -> bool:
        return self.busy

    async def archive(self) -> None:
        self.archived = True


@pytest.mark.asyncio
async def test_a_quiet_steward_puts_its_conversation_away(tmp_path: Path):
    """The ttl expiring ends the run, and a run that ends leaves no live agent behind: the
    next ask builds a new session regardless, so archiving costs no continuity."""
    module = _module(tmp_path)
    loop = _loop(module, _field(tmp_path, "journal", home="ghost"))
    session = _Talking()

    await loop._settle(session)

    assert session.archived is True


@pytest.mark.asyncio
async def test_a_steward_leaves_a_session_someone_is_talking_in(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module, _field(tmp_path, "journal", home="ghost"))
    session = _Talking(busy=True)

    await loop._settle(session)

    # Archiving here would cut a person mid-question; the identity is revoked by __aexit__,
    # so the conversation continues as a bypass one.
    assert session.archived is False


# ── the boundary with the worker ─────────────────────────────────────────


class _Manager:
    def __init__(self, modules: dict) -> None:
        self._modules = modules

    def modules(self) -> dict:
        return dict(self._modules)


class _Container:
    def __init__(self, modules: dict) -> None:
        self._manager = _Manager(modules)

    def force_fetch(self, _contract):
        return self._manager


@pytest.mark.asyncio
async def test_a_governed_field_refuses_a_worker(tmp_path: Path):
    """Two writers on one truth is the thing this boundary exists to prevent."""
    steward_module = _module(tmp_path)
    _field(tmp_path, "pkg")
    _field(tmp_path, "free", ground=False)
    worker = WorkerModule(
        meta=WorkerEmanation(),
        connection=None,  # type: ignore[arg-type] — no run opens a session here
        context=steward_module.context,
        mementos=steward_module.mementos,
        journal=None,
        config=WorkerConfig(),
        container=_Container({"steward": steward_module}),
    )

    async with steward_module:
        await steward_module.establish("pkg")
        async with worker:
            refused = await worker.develop("pkg", "take it over")
            other = await worker.develop("free", "work here")

    assert "has a steward" in refused
    assert "queued" in other


# ── automation ───────────────────────────────────────────────────────────


async def _write_automation(module: StewardModule, field: Path, body: str) -> Path:
    branch = field_branch(field, module.context.project_home, module.context.ghost_home)
    control = module.mementos.control(STEWARD_OWNER, branch, or_create=True)
    directory = await control.branch_path()
    source = Path(directory) / "automation.py"
    source.write_text(body, encoding="utf-8")
    return source


@pytest.mark.asyncio
async def test_an_automation_opens_with_the_module_and_asks(tmp_path: Path):
    """The module owns the automation's task: opening the module is what starts it."""
    module = _module(tmp_path)
    field = _field(tmp_path, "journal", home="ghost")
    await module.establish("journal")
    await _write_automation(module, field, (
        "async def main(ctx):\n"
        "    await ctx.ask('check the news')\n"
    ))

    async with module:
        await asyncio.sleep(0.05)
        queued = module.pending_loops()
        face = await module.describe_fields()

    assert len(queued) == 1
    assert "automation on" in face


@pytest.mark.asyncio
async def test_a_broken_automation_costs_only_its_field(tmp_path: Path):
    module = _module(tmp_path)
    field = _field(tmp_path, "journal", home="ghost")
    await module.establish("journal")
    await _write_automation(module, field, "raise ValueError('no main here')\n")

    async with module:
        face = await module.describe_fields()
        # The module is open and the field is usable; only the automation is broken.
        assert "automation error" in face
        still_ok = await module.ask("journal", "hello")

    assert "queued" in still_ok


@pytest.mark.asyncio
async def test_a_rewritten_automation_is_picked_up_without_a_restart(tmp_path: Path):
    module = _module(tmp_path)
    field = _field(tmp_path, "journal", home="ghost")
    await module.establish("journal")
    await _write_automation(module, field, (
        "import asyncio\n"
        "async def main(ctx):\n"
        "    await asyncio.sleep(3600)\n"
    ))

    async with module:
        await asyncio.sleep(0.05)
        assert module.pending_loops() == {}

        await _write_automation(module, field, (
            "async def main(ctx):\n"
            "    await ctx.ask('second version')\n"
        ))
        await module.refresh_automation("ghost:journal")
        await asyncio.sleep(0.05)
        queued = module.pending_loops()

    assert len(queued) == 1


@pytest.mark.asyncio
async def test_an_automation_may_not_spend_faster_than_the_interval(tmp_path: Path):
    module = _module(tmp_path)
    _field(tmp_path, "journal", home="ghost")
    await module.establish("journal")

    async with module:
        first = await module.automation_ask("ghost:journal", "one")
        second = await module.automation_ask("ghost:journal", "two")

    assert "queued" in first
    assert "refused" in second


@pytest.mark.asyncio
async def test_retiring_a_field_stops_its_automation(tmp_path: Path):
    module = _module(tmp_path)
    field = _field(tmp_path, "journal", home="ghost")
    await module.establish("journal")
    await _write_automation(module, field, (
        "async def main(ctx):\n"
        "    await ctx.ask('tick')\n"
    ))

    async with module:
        await asyncio.sleep(0.05)
        await module.retire("journal")
        face = await module.describe_fields()

    assert face == "no field yet"
