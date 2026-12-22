"""The work kind without a live dsh.

What is real here: the Task.md contract, the task room and its announcement, the workspace
claim on enter, the status line and the special archived status, the unfinished notice, and
the cross-owner memento read/chat route from the ego's channel into the work owner.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from ghoshell_container import Container

from ghoshell_moss.core.blueprint.message_bus import MessageBus
from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionRef
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.kinds.work import (
    ARCHIVED_STATUS,
    TASK_FILE,
    WORK_OWNER,
    TaskDoc,
    WorkConfig,
    WorkEmanation,
    WorkLoop,
    WorkModule,
    task_name,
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
        mementos: DoloresMementoManager | None = None,
        arbiter: WorkspaceArbiter | None = None,
) -> WorkModule:
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    project.mkdir(parents=True, exist_ok=True)
    ghost.mkdir(parents=True, exist_ok=True)
    container = Container()
    if bus is not None:
        container.set(MessageBus, bus)
    return WorkModule(
        meta=WorkEmanation(),
        connection=None,  # type: ignore[arg-type] — no round runs in this file
        context=_ctx(project, ghost),
        mementos=mementos or DoloresMementoManager(ghost / ".memento", logger=logging.getLogger("test")),
        arbiter=arbiter or WorkspaceArbiter(),
        config=WorkConfig(),
        container=container,
    )


def test_work_is_the_shipped_declaration():
    from ghoshell_moss.ghosts.dolores.emanation.kinds.work import work

    assert isinstance(work, WorkEmanation)
    assert work.kind() == "work"
    assert work.default_child is True


def test_a_task_name_becomes_a_safe_lowercase_branch():
    assert task_name("Refactor  Memento!") == "refactor-memento"
    with pytest.raises(ValueError):
        task_name("   ")
    with pytest.raises(ValueError, match="usable name"):
        task_name("!!!")


@pytest.mark.asyncio
async def test_create_task_writes_the_line_task_md_and_room(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    try:
        async with module:
            receipt = await module.create_task(
                "memento history",
                "how the memento line is kept",
                "the announcement text",
                verification="read/chat works for the work owner",
            )
            # The catalog hint reads the in-memory index, not Task.md.
            assert "1 open task" in module.brief() and "memento-history" in module.brief()
        assert "task `memento-history` created" in receipt
        assert "ghost/moss:task-memento-history" in receipt
        memento = module.mementos.get(WORK_OWNER)
        branch = await memento.aget_branch("memento-history")
        assert branch is not None
        doc = TaskDoc.from_file(branch.path / TASK_FILE)
        assert doc is not None
        assert doc.name == "memento-history"
        assert doc.description == "how the memento line is kept"
        assert doc.room == "ghost/moss:task-memento-history"
        assert doc.verification == "read/chat works for the work owner"
        assert doc.status == ""
        assert doc.content == "the announcement text"

        owner = bus.account("ghost/moss")
        detail = owner.room_at("ghost/moss:task-memento-history")
        assert detail.announcement == "the announcement text"
        assert detail.description == "how the memento line is kept"
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_create_task_refuses_a_duplicate_or_empty_description(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    try:
        async with module:
            await module.create_task("task-a", "first")
            again = await module.create_task("task-a", "second")
            empty = await module.create_task("task-b", "  ")
        assert "already exists" in again
        assert "description must not be empty" in empty
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_enter_claims_the_workspace_and_sends_the_request_to_the_room(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    workspace = tmp_path / "project" / "pkg"
    try:
        async with module:
            await module.create_task("task-a", "a task", "board")
            receipt = await module.enter("w1", "task-a", "change pkg", str(workspace))
            loop = module.pending_loops()["w1"]
            assert isinstance(loop, WorkLoop)
            assert loop.task == "task-a"
            assert loop.workspace.resolve() == workspace.resolve()
            assert "queued" in receipt
            assert "[work] workspace occupied by work/w1" not in receipt
            assert module.arbiter.holder_of(workspace) == "work/w1"
            # Task.md records the run and its workspace.
            branch = await module.mementos.get(WORK_OWNER).aget_branch("task-a")
            doc = TaskDoc.from_file(branch.path / TASK_FILE)
            assert doc.work == "w1"
            assert doc.workspace == str(workspace.resolve())
            # The work account is a member of the task room and received the request.
            box = bus.account("emanation/work/w1")
            views = {view.room for view in box.views()}
            assert "ghost/moss:task-task-a" in views
            messages = box.read("ghost/moss:task-task-a")
            # The announcement is the room's first (system) message; the request follows.
            assert messages[-1].body == "change pkg"
            assert messages[-1].sender == "ghost/moss"
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_overlapping_workspace_is_refused_by_holder_name(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    first = tmp_path / "project" / "pkg"
    nested = first / "sub"
    sibling = tmp_path / "project" / "pkg-extra"
    try:
        async with module:
            await module.create_task("task-a", "a task")
            await module.enter("w1", "task-a", "first", str(first))
            clashes = await module.enter("w2", "task-a", "second", str(first))
            nested_clash = await module.enter("w3", "task-a", "third", str(nested))
            parallel = await module.enter("w4", "task-a", "parallel", str(sibling))
            assert "workspace occupied by work/w1" in clashes
            assert "workspace occupied by work/w1" in nested_clash
            assert "workspace occupied by work/w1" not in parallel
            assert module.live_for("w2") is None
            assert module.live_for("w3") is None
            assert module.live_for("w4") is not None
            assert module.arbiter.holder_of(sibling) == "work/w4"
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_enter_validates_its_inputs_and_task_existence(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    workspace = tmp_path / "project" / "pkg"
    try:
        async with module:
            no_workspace = await module.enter("w1", "missing", "go", "")
            no_task = await module.enter("w1", "missing", "go", str(workspace))
            await module.create_task("task-a", "a task")
            empty_request = await module.enter("w1", "task-a", "  ", str(workspace))
            home_refused = await module.enter(
                "w1", "task-a", "go", str(tmp_path / "project"),
            )
        assert "needs a workspace" in no_workspace
        assert "no task `missing`" in no_task
        assert "request must not be empty" in empty_request
        assert "must not be or contain the project home" in home_refused
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_set_status_marks_the_task_and_releases_its_workspace(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    workspace = tmp_path / "project" / "pkg"
    try:
        async with module:
            await module.create_task("task-a", "a task")
            await module.enter("w1", "task-a", "go", str(workspace))
            receipt = await module.set_status("w1", "blocked on review")
            assert "blocked on review" in receipt
            assert module.live_for("w1") is None
            assert module.arbiter.holder_of(workspace) is None
            branch = await module.mementos.get(WORK_OWNER).aget_branch("task-a")
            doc = TaskDoc.from_file(branch.path / TASK_FILE)
            assert doc.status == "blocked on review"
            # The statused task no longer rides the unfinished notice.
            chan = module.as_ego_channel()
            async with chan.bootstrap() as runtime:
                await runtime.refresh_metas()
                notices = dict(runtime.self_meta().named_notices)
            assert "task-a" not in notices
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_archived_status_retires_the_task_and_archives_the_branch(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    workspace = tmp_path / "project" / "pkg"
    try:
        async with module:
            await module.create_task("task-a", "a task")
            await module.enter("w1", "task-a", "go", str(workspace))
            receipt = await module.set_status("w1", ARCHIVED_STATUS)
            assert "branch archived" in receipt
            memento = module.mementos.get(WORK_OWNER)
            assert await memento.aget_branch("task-a", archived=False) is None
            assert await memento.aget_branch("task-a", archived=True) is not None
            assert module.arbiter.holder_of(workspace) is None
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_the_notice_lists_only_unfinished_tasks_with_room_description_and_verification(
        tmp_path: Path,
):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    try:
        async with module:
            await module.create_task(
                "open-task", "still open", "board", verification="tests pass",
            )
            await module.create_task("done-task", "finished", "board")
            await module.set_status("done-task", "done")
            chan = module.as_ego_channel()
            async with chan.bootstrap() as runtime:
                await runtime.refresh_metas()
                notices = dict(runtime.self_meta().named_notices)
        assert "open-task" in notices
        text = notices["open-task"]
        assert "still open" in text
        assert "ghost/moss:task-open-task" in text
        assert "tests pass" in text
        assert "done-task" not in notices
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_meta_lists_the_task_and_its_pointer_fields(tmp_path: Path):
    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    workspace = tmp_path / "project" / "pkg"
    try:
        async with module:
            await module.create_task("task-a", "a task", "board", verification="green")
            await module.enter("w1", "task-a", "go", str(workspace))
        text = await module.describe_works()
        assert "task `task-a`" in text
        assert "ghost/moss:task-task-a" in text
        assert str(workspace.resolve()) in text
        assert "verification green" in text
    finally:
        bus.close()


def test_a_work_commit_title_carries_the_run_identity():
    module = _module(Path("/tmp"))
    loop = WorkLoop(
        info=module.meta.new_info("w1", description="task-a"),
        task="task-a",
        workspace=Path("/tmp/ws"),
        project_home=Path("/tmp/project"),
        config=WorkConfig(),
    )
    signed = loop._signed("finished the parser")
    assert signed == "finished the parser by emanation/work/w1"
    assert len(loop._signed("x" * 500)) <= 120
    assert loop._signed("x" * 500).endswith("by emanation/work/w1")


# ── cross-owner: the ego's memento channel reads and chats a work commit ─────


class _FakeConnection:
    """Stands in for the ego's dsh connection: read route + chat-off-record."""

    def __init__(self, reply: str = "the answer") -> None:
        self.reply = reply
        self.calls: list[tuple[str, dict]] = []
        self.chats: list[tuple[str, object]] = []

    async def call(self, path, payload=None, *, timeout=None):
        self.calls.append((path, payload or {}))
        return {
            "events": [
                {"type": "user/message", "seq": 1, "time": 1,
                 "data": {"role": "user", "source": {"kind": "user"},
                          "content": [{"type": "text", "text": "why"}]}},
                {"type": "assistant/message", "seq": 2, "time": 1,
                 "data": {"message": {"role": "assistant", "source": {"kind": "model"},
                                      "content": [{"type": "text", "text": "because"}]}}},
            ],
        }

    def attach_session(self, session_id, logger=None, *, follow=True):
        conn = self

        class _Session:
            async def chat_off_record(self, messages, *, anchor=None, **kwargs):
                conn.chats.append((session_id, anchor))
                from ghoshell_dsh.blueprint.agent import ChatReply

                return ChatReply.model_validate({"text": conn.reply})

            async def close(self) -> None:
                return None

        return _Session()


@pytest.mark.asyncio
async def test_ego_memento_channel_reads_and_chats_a_work_owner_commit(tmp_path, monkeypatch):
    from ghoshell_moss.core.blueprint.channel_builder import CommandUtil
    from ghoshell_moss.ghosts.dolores._ego_memento import EgoMementoConfig, EgoMementoManager
    from ghoshell_moss.ghosts.dolores.memento_channel import build_memento_channel
    from ghoshell_moss.memento import new_local_memento

    bus = _bus(tmp_path)
    module = _module(tmp_path, bus=bus)
    try:
        async with module:
            await module.create_task("task-a", "a task")
            control = module.mementos.control(WORK_OWNER, "task-a", or_create=True)
            ref = await control.commit(
                "a work conclusion by emanation/work/w1", op="work",
                anchor=DshSessionRef(session_id="work-s1", start_turn=0, end_turn=1, end_seq=4),
            )
            assert ref is not None
            coord = await control.branch_index()
            work_coord = f"{coord}-{ref.seq}"
    finally:
        bus.close()

    conn = _FakeConnection("because it does")
    ego_memento = new_local_memento(tmp_path / "ego", owner="ego", logger=logging.getLogger("test"))
    ego_memento.__enter__()
    ego_memento.create_branch("main")
    manager = EgoMementoManager(
        connection=conn,
        memento=ego_memento,
        config=EgoMementoConfig(),
        mementos=module.mementos,
    )
    sent = []
    monkeypatch.setattr(CommandUtil, "send_signal", lambda signal: sent.append(signal))
    channel = build_memento_channel(manager)
    async with channel.bootstrap() as runtime:
        await runtime.refresh_metas()
        await runtime.mount_child("lines")
        lines_chan = runtime.virtual_sub_channels()["lines"]
        async with lines_chan.bootstrap() as lines_runtime:
            transcript = await runtime.execute_command(
                "read", kwargs={"coord": work_coord, "owner": WORK_OWNER},
            )
            assert "> why" in transcript and "~ because" in transcript
            assert conn.calls and conn.calls[0][0].endswith("/moss-api/ghost/dolores/read")

            receipt = await lines_runtime.execute_command(
                "chat", kwargs={"anchor": f"{WORK_OWNER}/{work_coord}", "prompt": "why?"},
            )
            assert receipt.startswith("[memento] asking")
            for _ in range(100):
                if sent:
                    break
                await asyncio.sleep(0.01)
    assert sent and sent[0].messages[0].to_content_string() == "because it does"
    assert conn.chats and conn.chats[0][0] == "work-s1"
    ego_memento.__exit__(None, None, None)
