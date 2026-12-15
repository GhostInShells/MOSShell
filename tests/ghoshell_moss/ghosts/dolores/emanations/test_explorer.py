"""The explorer kind without a live dsh.

What is real here: the topic's address, the line and its desk, the metadata that lets a cold
read rebuild the pointer, the create-or-feed routing, the archive rule, and the body's organs.
What needs a live wire — a round, a commit through a session, the park clock under a real
conversation — is covered by the worker/kind loop tests and the live acceptance, not faked here.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor, DshSessionRef
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.kinds.explorer import (
    EXPLORER_OWNER,
    ExplorerConfig,
    ExplorerEmanation,
    ExplorerLoop,
    ExplorerModule,
    _MESSAGEBOX_HINT,
    topic_name,
)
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


def _module(tmp_path: Path, *, container=None) -> ExplorerModule:
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    project.mkdir(parents=True)
    ghost.mkdir(parents=True)
    return ExplorerModule(
        meta=ExplorerEmanation(),
        connection=None,  # type: ignore[arg-type] — no round runs in this file
        context=_ctx(project, ghost),
        mementos=DoloresMementoManager(ghost / ".memento", logger=logging.getLogger("test")),
        journal=None,
        config=ExplorerConfig(),
        container=container,
    )


def _loop(module: ExplorerModule, topic: str = "memento history") -> ExplorerLoop:
    branch = topic_name(topic)
    return ExplorerLoop(
        info=module.meta.new_info(branch, description=topic),
        topic=topic,
        branch=branch,
        desk=Path("/tmp/does-not-matter") / branch,
        project_home=module.context.project_home,
        ghost_home=module.context.ghost_home,
        config=module.config,
    )


def test_the_shipped_aggregate_exposes_the_explorer_declaration():
    from ghoshell_moss.ghosts.dolores.emanation.kinds import openbox

    assert "explorer" in openbox.__all__
    assert isinstance(openbox.explorer, ExplorerEmanation)
    assert openbox.explorer.kind() == "explorer"


# ── the topic address ─────────────────────────────────────────────────────


def test_a_topic_becomes_a_safe_lowercase_name():
    assert topic_name("Memento  History!") == "memento-history"
    assert topic_name("  dsh cache probe  ") == "dsh-cache-probe"


def test_an_empty_or_punctuation_only_topic_is_refused():
    with pytest.raises(ValueError, match="empty"):
        topic_name("   ")
    with pytest.raises(ValueError, match="usable name"):
        topic_name("!!!")


# ── the line and its desk ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ensure_line_creates_the_branch_and_its_desk(tmp_path: Path):
    module = _module(tmp_path)

    branch, desk = await module.create_line("Memento History")

    assert branch == "memento-history"
    assert desk.is_dir()
    assert desk.name == "ground"
    handle = await module.mementos.get(EXPLORER_OWNER).aget_branch(branch)
    assert handle is not None
    assert desk == handle.path / "ground"
    metadata = handle.meta().metadata
    assert metadata["scope_root"] == EXPLORER_OWNER
    assert metadata["scope_key"] == "memento-history"


@pytest.mark.asyncio
async def test_the_pointer_surface_is_empty_before_a_line_exists(tmp_path: Path):
    module = _module(tmp_path)

    assert "no explorer line" in await module.describe_explorers()


@pytest.mark.asyncio
async def test_the_pointer_lists_the_desk_line_and_mailbox(tmp_path: Path):
    module = _module(tmp_path)
    branch, desk = await module.create_line("Memento History")

    text = await module.describe_explorers()

    assert "memento-history" in text
    assert str(desk) in text
    assert f"emanation/explorer/{branch}" in text
    assert "idle" in text


@pytest.mark.asyncio
async def test_one_topic_has_one_pointer(tmp_path: Path):
    module = _module(tmp_path)
    branch, desk = await module.create_line("Memento History")

    ref = await module.ref("Memento History")

    assert ref is not None
    assert ref.info.unique_name == "explorer/memento-history"
    assert ref.branch == branch
    assert ref.branch_index == 1
    assert ref.branch_dir == str(desk.parent)
    assert ref.workspace == str(desk)
    assert ref.mailbox == "emanation/explorer/memento-history"
    assert ref.state == "idle"
    assert await module.ref("missing") is None


@pytest.mark.asyncio
async def test_a_commit_on_the_line_becomes_the_pointer_coordinate(tmp_path: Path):
    module = _module(tmp_path)
    branch, _ = await module.create_line("Memento History")
    control = module.mementos.control(EXPLORER_OWNER, branch, or_create=True)
    anchor = DshSessionRef(session_id="ego-session", start_turn=0, end_turn=3)

    async with control:
        ref = await control.commit("what changed", op="task", anchor=anchor)

    assert ref is not None
    text = await module.describe_explorers()
    assert "last 1-1" in text
    assert "fork ego-sess/t3" in text


# ── create or feed ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_explore_queues_one_run_and_a_second_call_feeds_it(tmp_path: Path):
    module = _module(tmp_path)

    async with module:
        created = await module.create("memento history", "how the memento line is kept")
        assert "line `memento-history`" in created
        first = await module.explore("memento history", "first research")
        loop = module.pending_loops()["memento-history"]
        assert "queued" in first
        assert loop.desk.is_dir()

        second = await module.explore("memento history", "second research")
        assert "fed" in second
        assert module.live_for("memento-history") is loop
        assert len(module.pending_loops()) == 1


@pytest.mark.asyncio
async def test_explore_on_a_line_that_was_never_created_is_refused(tmp_path: Path):
    module = _module(tmp_path)

    async with module:
        receipt = await module.explore("missing line", "go")

    assert "no line" in receipt
    assert "create(name, description)" in receipt


@pytest.mark.asyncio
async def test_create_writes_the_desks_default_ground(tmp_path: Path):
    module = _module(tmp_path)

    receipt = await module.create("Memento History", "how the memento line is kept")
    branch, desk = await module.create_line("Memento History")

    assert "memento-history" in receipt
    ground = desk / "GROUND.md"
    assert ground.is_file()
    text = ground.read_text(encoding="utf-8")
    assert "short-lived" in text
    assert "persistent" in text
    handle = await module.mementos.get(EXPLORER_OWNER).aget_branch(branch)
    assert handle.meta().description == "how the memento line is kept"


@pytest.mark.asyncio
async def test_an_empty_direction_and_a_bad_name_are_refused(tmp_path: Path):
    module = _module(tmp_path)

    async with module:
        empty = await module.explore("memento history", "")
        bad = await module.explore("!!!", "research")

    assert "must not be empty" in empty
    assert "usable name" in bad


# ── archive ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_without_a_line_is_an_honest_receipt(tmp_path: Path):
    module = _module(tmp_path)

    receipt = await module.archive("memento history")

    assert "nothing to archive" in receipt


@pytest.mark.asyncio
async def test_archive_closes_the_line_and_keeps_the_desk(tmp_path: Path):
    module = _module(tmp_path)
    branch, desk = await module.create_line("Memento History")

    receipt = await module.archive("memento history")

    assert "archived" in receipt
    assert desk.is_dir()
    text = await module.describe_explorers()
    assert "archived" in text


# ── the body's organs ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_body_stands_in_the_desk_and_mounts_its_organs(tmp_path: Path):
    module = _module(tmp_path)
    branch, desk = await module.create_line("Memento History")
    loop = ExplorerLoop(
        info=module.meta.new_info(branch, description="memento history"),
        topic="memento history",
        branch=branch,
        desk=desk,
        project_home=module.context.project_home,
        ghost_home=module.context.ghost_home,
        config=module.config,
    )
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

    # The desk is the sandbox cwd; no workspace attach (the desk is per-topic and would grow
    # the dsh panel by one workspace per explorer).
    assert seen.get("workspace") is None
    assert seen["writable"] == desk
    names = {channel.name() for channel in seen["channels"]}
    assert names == {"ground", "memento"}


@pytest.mark.asyncio
async def test_every_emanation_gets_the_messagebox_read_face(tmp_path: Path):
    """The base adds the read face for every kind; the kind does not declare it."""
    module = _module(tmp_path)
    branch, desk = await module.create_line("Memento History")

    session = await module.new_emanation_session(
        name=branch,
        description="memento history",
        workspace=desk,
    )
    main = session.build_main_channel()

    # The read face is a direct child (its notice is the in-turn surface); the organs stay
    # gated, so the body starts thin.
    assert "messagebox" in {channel.name() for channel in main.children().values()}


# ── the loop's small promises ─────────────────────────────────────────────


def test_state_notice_names_the_topic_desk_and_line(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module)

    notice = loop.state_notice()

    assert "progress" in notice
    assert "memento history" in notice
    assert "memento-history" in notice
    assert "0 commit(s)" in notice


class _Talking:
    def __init__(self, *, busy: bool = False, hint=None) -> None:
        self.busy = busy
        self.archived = False
        self.hint = hint

    async def is_busy(self) -> bool:
        return self.busy

    async def archive(self) -> None:
        self.archived = True

    async def wait_messagebox_hint(self, timeout: float):
        if self.hint is not None:
            hint, self.hint = self.hint, None
            return hint
        await asyncio.sleep(timeout)
        return None


@pytest.mark.asyncio
async def test_a_quiet_run_puts_its_conversation_away(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module)
    session = _Talking(busy=False)

    await loop._settle(session)

    assert session.archived is True


@pytest.mark.asyncio
async def test_a_conversation_someone_is_talking_in_is_left_alive(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module)
    session = _Talking(busy=True)

    await loop._settle(session)

    assert session.archived is False


@pytest.mark.asyncio
async def test_a_messagebox_hint_wakes_the_park(tmp_path: Path):
    from ghoshell_moss.message import Message

    module = _module(tmp_path)
    loop = _loop(module)
    hint = Message.new(tag="messagebox_hint", attributes={"room": "ghost/moss:table"}).with_content(
        "a message arrived"
    )
    session = _Talking(busy=False, hint=hint)

    pair = await asyncio.wait_for(loop._park(session), timeout=2.0)

    assert pair is not None
    assert pair[0] == _MESSAGEBOX_HINT
    assert pair[1] is hint


@pytest.mark.asyncio
async def test_a_task_arriving_during_the_park_is_returned(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module)
    session = _Talking(busy=False)
    loop._inbox.put_nowait(("next round", None))

    pair = await asyncio.wait_for(loop._park(session), timeout=2.0)

    assert pair is not None
    assert pair[0] == "next round"


def test_the_explorer_desk_template_is_shipped_in_the_ghost_stubs():
    """The desk's default face travels with the ghost's seed, so a fresh home has it."""
    from pathlib import Path

    import ghoshell_moss.ghosts.dolores as dolores

    path = Path(dolores.__file__).parent / "stubs" / ".grounds" / "explorer-desk.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "name: explorer-desk" in text
    assert "GROUND.md" in text


@pytest.mark.asyncio
async def test_the_memento_channel_notice_carries_the_line_name_and_latest_direction(tmp_path: Path):
    module = _module(tmp_path)
    branch, desk = await module.create_line("Memento History", "how the memento line is kept")
    control = module.mementos.control(EXPLORER_OWNER, branch, or_create=True)
    anchor = DshSessionRef(session_id="ego-session", start_turn=0, end_turn=2)
    async with control:
        await control.commit("probe the fork prefix", op="task", anchor=anchor)

    chan = control.as_channel(cross_owner=True, commit=False, chat=False, latest_title=True)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        notice = runtime.self_meta().notice

    assert "memento-history" in notice
    assert "task: probe the fork prefix" in notice
