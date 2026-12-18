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

from ghoshell_container import Container

from ghoshell_moss.contracts.logger import get_moss_logger
from ghoshell_moss.core.blueprint.message_bus import MessageBus
from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor, DshSessionRef
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.kinds.explorer import (
    EXPLORER_OWNER,
    ExplorerConfig,
    ExplorerEmanation,
    ExplorerLoop,
    ExplorerModule,
    _Inbox,
    rebuild_note,
    topic_name,
)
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


def _module(tmp_path: Path, *, container=None, bus: MessageBus | None = None) -> ExplorerModule:
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    project.mkdir(parents=True, exist_ok=True)
    ghost.mkdir(parents=True, exist_ok=True)
    if container is None:
        container = Container()
        if bus is not None:
            container.set(MessageBus, bus)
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


def test_explorer_is_the_shipped_declaration():
    from ghoshell_moss.ghosts.dolores.emanation.kinds.explorer import explorer

    assert isinstance(explorer, ExplorerEmanation)
    assert explorer.kind() == "explorer"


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

    async with module:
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
    async with module:
        branch, desk = await module.create_line("Memento History")

    text = await module.describe_explorers()

    assert "memento-history" in text
    assert str(desk) in text
    assert f"emanation/explorer/{branch}" in text
    assert "idle" in text


@pytest.mark.asyncio
async def test_one_topic_has_one_pointer(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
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
    async with module:
        branch, _ = await module.create_line("Memento History")
        control = module.mementos.control(EXPLORER_OWNER, branch, or_create=True)
        anchor = DshSessionRef(session_id="ego-session", start_turn=0, end_turn=3)
        ref = await control.commit("what changed", op="rebuild", anchor=anchor)

    assert ref is not None
    text = await module.describe_explorers()
    assert "last 1-1" in text
    assert "fork ego-sess/t3" in text


@pytest.mark.asyncio
async def test_create_records_the_lines_anchor_in_branch_metadata(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
        receipt = await module.create("stage3 review", "review the code", anchor="")
        assert "line `stage3-review`" in receipt
        control = module.mementos.control(EXPLORER_OWNER, "stage3-review", or_create=True)
        meta = await control.branch_meta()

    assert meta.metadata["anchor"] == ""


@pytest.mark.asyncio
async def test_create_accepts_an_owner_coord_anchor_and_refuses_a_missing_one(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
        ego_control = module.mementos.control("ego", "main", or_create=True)
        async with ego_control:
            await ego_control.ensure_branch("main")
            await ego_control.commit(
                "the stage3 opening",
                anchor=DshSessionRef(session_id="e1", start_turn=0, end_turn=2, end_seq=5),
            )
        ok = await module.create("from history", "uses an anchor", anchor="ego/1-1")
        assert "line `from-history`" in ok
        control = module.mementos.control(EXPLORER_OWNER, "from-history", or_create=True)
        meta = await control.branch_meta()
        assert meta.metadata["anchor"] == "ego/1-1"

        missing = await module.create("nowhere", "bad anchor", anchor="ego/9-9")
        assert "does not resolve" in missing

    assert await module.ref("nowhere") is None


# ── create or feed ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_explore_queues_one_run_and_a_second_call_sends_another_message(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    try:
        async with module:
            created = await module.create("memento history", "how the memento line is kept")
            assert "line `memento-history`" in created
            first = await module.explore("memento history", "first research")
            loop = module.pending_loops()["memento-history"]
            assert "queued" in first
            assert "sent #" in first
            assert loop.desk.is_dir()

            second = await module.explore("memento history", "second research")
            assert "sent #" in second
            assert module.live_for("memento-history") is loop
            assert len(module.pending_loops()) == 1

        box = bus.account("emanation/explorer/memento-history")
        messages = box.read("emanation/explorer/memento-history")
        assert [m.body for m in messages] == ["first research", "second research"]
        assert messages[0].sender == "ghost/moss"
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_explore_on_a_line_that_was_never_created_is_refused(tmp_path: Path):
    module = _module(tmp_path)

    async with module:
        receipt = await module.explore("missing line", "go")

    assert "no line" in receipt
    assert "create(name, description)" in receipt


@pytest.mark.asyncio
async def test_create_makes_the_desk_without_a_ground(tmp_path: Path):
    """A fresh desk has no GROUND.md of its own: the template is its face until it writes one."""
    module = _module(tmp_path)

    async with module:
        receipt = await module.create("Memento History", "how the memento line is kept")
        branch, desk = await module.create_line("Memento History")

    assert "memento-history" in receipt
    assert desk.is_dir()
    assert not (desk / "GROUND.md").exists()
    handle = await module.mementos.get(EXPLORER_OWNER).aget_branch(branch)
    assert handle.meta().description == "how the memento line is kept"


@pytest.mark.asyncio
async def test_an_empty_direction_and_a_bad_name_are_refused(tmp_path: Path):
    module = _module(tmp_path)

    async with module:
        empty = await module.explore("memento history", "")
        bad = await module.explore("!!!", "research")
        half_model = await module.explore("memento history", "research", provider="openai-lynn")

    assert "must not be empty" in empty
    assert "usable name" in bad
    assert "together" in half_model


# ── archive ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_without_a_line_is_an_honest_receipt(tmp_path: Path):
    module = _module(tmp_path)

    async with module:
        receipt = await module.archive("memento history")

    assert "nothing to archive" in receipt


@pytest.mark.asyncio
async def test_archive_closes_the_line_and_keeps_the_desk(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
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
    seen: dict = {}
    async with module:
        branch, desk = await module.create_line("Memento History")
        control = module.mementos.control(EXPLORER_OWNER, branch, or_create=True)
        await control.commit(
            "task: first direction", op="task",
            anchor=DshSessionRef(session_id="ego-session", start_turn=0, end_turn=1),
        )
        # A sibling line must not leak into this line's epoch face.
        other, _ = await module.create_line("Other Topic")
        other_control = module.mementos.control(EXPLORER_OWNER, other, or_create=True)
        await other_control.commit(
            "task: other line", op="task",
            anchor=DshSessionRef(session_id="ego-session", start_turn=0, end_turn=1),
        )
        loop = ExplorerLoop(
            info=module.meta.new_info(branch, description="memento history"),
            topic="memento history",
            branch=branch,
            desk=desk,
            project_home=module.context.project_home,
            ghost_home=module.context.ghost_home,
            config=module.config,
        )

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

        # The line's memento face rides the epoch — own line only, no sibling line.
        providers = seen["epoch_context"]
        face = providers["memento"]()
        assert face and face[0].meta.tag == "memento"
        text = face[0].to_content_string()
        assert f'branch name="{branch}"' in text
        assert "first direction" in text
        assert "other line" not in text and 'name="other-topic"' not in text

        # The refresher exists for compaction: a commit written after the first render
        # appears once the refresher runs again.
        refreshers = list(seen["epoch_refreshers"])
        assert refreshers
        await control.commit(
            "explore: second conclusion", op="explore",
            anchor=DshSessionRef(session_id="ego-session", start_turn=1, end_turn=2),
        )
        for refresh in refreshers:
            await refresh()
        assert "second conclusion" in providers["memento"]()[0].to_content_string()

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
    async with module:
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


def test_state_notice_is_the_loop_phase(tmp_path: Path):
    module = _module(tmp_path)
    loop = _loop(module)

    assert loop.state_notice() == "running"


@pytest.mark.asyncio
async def test_notice_is_name_description_and_the_session_state(tmp_path: Path):
    from types import SimpleNamespace

    module = _module(tmp_path)
    loop = _loop(module)

    class _Session:
        async def state(self):
            return SimpleNamespace(running=True, hasPending=False, turn=3)

    loop._session = _Session()
    assert await loop.notice() == "memento-history: memento history (running · turn 3)"


def test_rebuild_note_names_the_session_on_the_line():
    note = rebuild_note("memento-history", "abc123")
    assert note.splitlines()[0] == "session rebuilt — memento-history"
    assert "abc123" in note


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


def test_explorer_wake_is_only_a_reminder(tmp_path: Path):
    loop = _loop(_module(tmp_path))

    text = loop._wake_message().to_content_string()

    assert "message-box update" in text.lower()
    for imperative in ("send(", "commit(", "wait_next"):
        assert imperative not in text


@pytest.mark.asyncio
async def test_a_hint_only_turn_does_not_reuse_the_previous_message(tmp_path: Path):
    from types import SimpleNamespace

    class _Session:
        async def inject(self, inputs):
            self.injected = inputs

        async def steer(self, messages):
            return SimpleNamespace(turn=1)

    loop = _loop(_module(tmp_path))
    loop._last_message = "the opening direction"
    payload = _Inbox(messages=[], others=["ghost/moss:room"], hint=None)

    await loop._run_turn(_Session(), payload)

    assert loop._last_message == ""


@pytest.mark.asyncio
async def test_a_messagebox_hint_wakes_the_park(tmp_path: Path):
    from ghoshell_moss.message import Message

    module = _module(tmp_path)
    loop = _loop(module)
    hint = Message.new(tag="messagebox_hint", attributes={"room": "ghost/moss:table"}).with_content(
        "a message arrived"
    )
    session = _Talking(busy=False, hint=hint)

    payload = await asyncio.wait_for(loop._park(session), timeout=2.0)

    assert payload is hint


class _Drainable(_Talking):
    def __init__(self, messages) -> None:
        super().__init__(busy=False)
        self.messages = list(messages)

    def read_inbox(self):
        messages, self.messages = self.messages, []
        return messages, []


@pytest.mark.asyncio
async def test_unread_inbox_messages_are_returned_by_the_park(tmp_path: Path):
    from types import SimpleNamespace

    module = _module(tmp_path)
    loop = _loop(module)
    message = SimpleNamespace(
        sender="ghost/moss", room="emanation/explorer/memento-history:inbox", seq=1, body="go",
    )
    session = _Drainable([message])

    payload = await asyncio.wait_for(loop._park(session), timeout=2.0)

    assert isinstance(payload, _Inbox)
    assert [m.body for m in payload.messages] == ["go"]


@pytest.mark.asyncio
async def test_a_quiet_park_pings_once_per_warm_window(tmp_path: Path):
    from types import SimpleNamespace

    module = _module(tmp_path)
    config = ExplorerConfig(idle_timeout=0.2)
    loop = ExplorerLoop(
        info=module.meta.new_info("memento-history", description="t"),
        topic="t",
        branch="memento-history",
        desk=tmp_path / "desk",
        project_home=module.context.project_home,
        ghost_home=module.context.ghost_home,
        config=config,
        warm_interval=0.05,
    )
    session = _Talking(busy=False)

    async def to_anchor():
        return SimpleNamespace(session_id="s-1", seq=3)

    session.to_anchor = to_anchor

    class _Tasks:
        def __init__(self):
            self.pings = []

        async def ping(self, anchor):
            self.pings.append(anchor)

    tasks = _Tasks()
    loop._tasks = tasks

    payload = await asyncio.wait_for(loop._park(session), timeout=2.0)

    assert payload is None, "the TTL expires after the pings"
    assert len(tasks.pings) >= 2, "one ping per warm window while parked"


@pytest.mark.asyncio
async def test_explore_can_extend_the_ttl_and_the_parked_deadline(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    try:
        async with module:
            await module.create("memento history", "how the memento line is kept")
            await module.explore("memento history", "go", ttl=900)
            loop = module.live_for("memento-history")
            assert loop is not None
            assert loop.ttl == 900

            await module.explore("memento history", "again", ttl=1800)
            assert loop.ttl == 1800
    finally:
        bus.close()


def test_the_explorer_desk_template_is_shipped_in_the_ghost_stubs():
    """The desk's default face travels with the ghost's seed, so a fresh home has it."""
    from pathlib import Path

    import ghoshell_moss.ghosts.dolores as dolores

    path = Path(dolores.__file__).parent / "stubs" / ".grounds" / "explorer-desk.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "name: explorer-desk" in text
    assert "template" in text
    assert "GROUND.md" in text


@pytest.mark.asyncio
async def test_the_memento_channel_notice_carries_the_line_name_and_latest_commit(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
        branch, desk = await module.create_line("Memento History", "how the memento line is kept")
        control = module.mementos.control(EXPLORER_OWNER, branch, or_create=True)
        anchor = DshSessionRef(session_id="ego-session", start_turn=0, end_turn=2)
        await control.commit("probe the fork prefix", op="explore", anchor=anchor)

    chan = control.as_channel(cross_owner=True, commit=False, chat=False, latest_title=True)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        notice = runtime.self_meta().notice

    assert "memento-history" in notice
    assert "explore: probe the fork prefix" in notice
