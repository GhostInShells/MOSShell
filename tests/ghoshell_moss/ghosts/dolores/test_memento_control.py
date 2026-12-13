"""MementoControl — one owner and one current branch, projected as view and channel.

The tests use the real filesystem memento and a fresh owner under ``tmp_path``; no mocks.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionRef
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager


def _manager(tmp_path: Path) -> DoloresMementoManager:
    return DoloresMementoManager(tmp_path / ".memento", logger=logging.getLogger("test.memento-control"))


def _anchor(session_id: str = "s1", start: int = 0, end: int = 1):
    ref = DshSessionRef(session_id=session_id, start_turn=start, end_turn=end)

    async def call() -> DshSessionRef:
        return ref

    return call


@pytest.mark.asyncio
async def test_binds_owner_and_current_branch(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control("emanation", "main", or_create=True)
    assert control.owner == "emanation"
    assert control.current_branch == "main"


@pytest.mark.asyncio
async def test_renders_an_empty_branch_as_a_memento_container(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control("emanation", "main", or_create=True)
    async with control:
        await control.ensure_branch("main")
        message = await control.aview()
    assert message is not None
    text = message.to_content_string()
    assert '<memento root="' in text
    assert '<branch name="main" index="1" total="0"' in text
    assert "<commit" not in text
    assert "<ground" not in text  # no ground_dir = no branch ground child


@pytest.mark.asyncio
async def test_ground_dir_renders_the_branch_ground(tmp_path: Path):
    mementos = _manager(tmp_path)
    owner = mementos.get("emanation", or_create=True)
    control = mementos.control(
        "emanation", "main", or_create=True, ground_dir=owner.root / "branches",
    )
    async with control:
        await control.ensure_branch("main")
    owner.get_branch("main").path.joinpath("GROUND.md").write_text(
        "# branch\n\nCONTROL-GROUND", encoding="utf-8"
    )

    async with control:
        message = await control.aview()

    assert message is not None
    text = message.to_content_string()
    assert "CONTROL-GROUND" in text
    assert "<ground" in text


@pytest.mark.asyncio
async def test_commit_with_op_writes_the_message_and_the_view_reads_it(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control(
        "emanation", "main", or_create=True, commit_anchor=_anchor(),
    )
    async with control:
        await control.ensure_branch("main")
        ref = await control.commit("move on\n\nbody", op="replan")
        assert ref is not None
        assert ref.seq == 1
        message = await control.aview()
    text = message.to_content_string()
    assert "replan: move on" in text
    assert "body" in text


@pytest.mark.asyncio
async def test_caller_metadata_is_kept_and_the_coordinate_keys_win(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control(
        "emanation", "main", or_create=True, commit_anchor=_anchor(),
    )
    async with control:
        await control.ensure_branch("main")
        ref = await control.commit(
            "note",
            metadata={
                "fork": {"session_id": "ego", "seq": 3},
                "task": "the ask",
                "ref": {"session_id": "forged"},  # reserved: the control's own ref wins
            },
        )
        view = await control.resolve(f"1-{ref.seq}")

    assert view is not None
    assert view.ref.metadata["task"] == "the ask"
    assert view.ref.metadata["fork"]["seq"] == 3
    assert view.ref.metadata["ref"]["session_id"] == "s1"
    assert view.ref.metadata["prev_turn"] == 0


@pytest.mark.asyncio
async def test_an_explicit_anchor_overrides_the_bound_hook(tmp_path: Path):
    """A line can carry an ask anchored in the ego's turn and an answer in its own session."""
    mementos = _manager(tmp_path)
    hook_called = False

    async def hook():
        nonlocal hook_called
        hook_called = True
        return DshSessionRef(session_id="worker-session", start_turn=0, end_turn=1)

    control = mementos.control("emanation", "main", or_create=True, commit_anchor=hook)
    ego_ref = DshSessionRef(session_id="ego-session", start_turn=2, end_turn=3)
    async with control:
        await control.ensure_branch("main")
        ref = await control.commit(
            "the ask", op="task", anchor=ego_ref, metadata={"task": "the ask"},
        )
        view = await control.resolve(f"1-{ref.seq}")

    assert hook_called is False
    assert view is not None
    assert view.ref.metadata["ref"]["session_id"] == "ego-session"
    assert view.ref.metadata["prev_turn"] == 2
    assert view.note is not None
    assert "the ask" in (view.note.message or "")


@pytest.mark.asyncio
async def test_op_without_a_note_is_refused(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control(
        "emanation", "main", or_create=True, commit_anchor=_anchor(),
    )
    async with control:
        await control.ensure_branch("main")
        with pytest.raises(ValueError):
            await control.commit("", op="replan")


@pytest.mark.asyncio
async def test_read_and_chat_use_the_injected_sources(tmp_path: Path):
    mementos = _manager(tmp_path)

    async def read(view):
        return f"raw {view.coord}"

    async def chat(view, prompt):
        return f"{prompt}@{view.coord}"

    control = mementos.control(
        "emanation", "main",
        or_create=True,
        commit_anchor=_anchor(),
        read=read,
        chat=chat,
    )
    async with control:
        await control.ensure_branch("main")
        await control.commit("note")
        assert await control.read("1-1") == "raw 1-1"
        assert await control.chat("1-1", "why") == "why@1-1"


@pytest.mark.asyncio
async def test_memento_dir_is_an_address_not_a_directory(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control(
        "emanation", "main", or_create=True, commit_anchor=_anchor(),
    )
    async with control:
        await control.ensure_branch("main")
        await control.commit("note")
        path = await control.memento_dir("1-1")
    assert Path(path).name == "cmt_1-1"
    assert not Path(path).exists()


@pytest.mark.asyncio
async def test_as_channel_exposes_the_read_surface_only_by_default(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control("emanation", "main", or_create=True)
    chan = control.as_channel()
    async with chan.bootstrap() as runtime:
        for name in ("view", "branches", "read", "history", "memento_dir"):
            assert runtime.get_command(name) is not None
        assert runtime.get_command("owners") is None
        assert runtime.get_command("commit") is None
        assert runtime.get_command("chat") is None
        assert runtime.get_command("fork") is None
        assert runtime.get_command("archive") is None
        assert runtime.get_command("document") is None


@pytest.mark.asyncio
async def test_cross_owner_channel_lists_and_reads_another_owner(tmp_path: Path):
    mementos = _manager(tmp_path)
    other = mementos.get("other", or_create=True)
    async with other:
        branch = await other.acreate_branch("main")
        await branch.acommit(message="other note")

    control = mementos.control("emanation", "main", or_create=True)
    chan = control.as_channel(cross_owner=True)
    async with chan.bootstrap() as runtime:
        owners = await runtime.execute_command("owners")
        assert "emanation" in owners
        assert "other" in owners
        text = await runtime.execute_command("view", kwargs={"owner": "other"})
    assert "other note" in text


@pytest.mark.asyncio
async def test_branch_admin_flag_mounts_the_lifecycle_writes(tmp_path: Path):
    """fork / archive 改的是"有哪些线", 不需要锚点钩子; document 改的是"一条线怎么声称自己",
    改完必须落得下那笔记录 —— 这个 control 没有钩子, 所以它不挂."""
    mementos = _manager(tmp_path)
    control = mementos.control("emanation", "main", or_create=True)
    chan = control.as_channel(branch_admin=True)
    async with chan.bootstrap() as runtime:
        assert runtime.get_command("fork") is not None
        assert runtime.get_command("archive") is not None
        assert runtime.get_command("document") is None


@pytest.mark.asyncio
async def test_document_on_the_channel_lands_the_label_and_its_record(tmp_path: Path):
    """改标签的命令必须同时可见两件事: catalog 那行变了, 线上多了一笔 describe. 少一个就是谎."""
    mementos = _manager(tmp_path)
    control = mementos.control(
        "emanation", "main", or_create=True, commit_anchor=_anchor(),
    )
    async with control:
        await control.ensure_branch("main")
        await control.commit("first")

    chan = control.as_channel(branch_admin=True)
    async with chan.bootstrap() as runtime:
        receipt = await runtime.execute_command(
            "document", kwargs={"status": "parked", "description": "waiting on the owner"},
        )
        notice = await runtime.execute_command("branches")

    assert "parked" in receipt
    assert "recorded" in receipt
    assert "[parked]" in notice
    assert "waiting on the owner" in notice
    async with control:
        commits = await control.list_commits()
    assert any("describe" in commit.title for commit in commits)


# ── the mutable half of a line's meta ─────────────────────────────────────


@pytest.mark.asyncio
async def test_document_rewrites_the_label_and_records_it_on_the_line(tmp_path: Path):
    """A label that changes silently makes the line claim a purpose it never recorded."""
    mementos = _manager(tmp_path)
    control = mementos.control(
        "emanation", "main", or_create=True, commit_anchor=_anchor(),
    )
    async with control:
        await control.ensure_branch("main")

    async with control:
        receipt = await control.document(description="where the line stands", status="parked")

    assert "where the line stands" in receipt
    assert "recorded" in receipt
    meta = await control.branch_meta()
    assert meta.description == "where the line stands"
    assert meta.status == "parked"

    async with control:
        view = await control.aview()
    assert view is not None
    # the anchor carrying op=describe is on the line now
    async with control:
        commits = await control.list_commits()
    assert any("describe" in c.title for c in commits)


@pytest.mark.asyncio
async def test_document_without_a_writable_anchor_still_changes_the_meta(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control("emanation", "main", or_create=True)
    async with control:
        await control.ensure_branch("main")

    async with control:
        receipt = await control.document(status="active")

    assert "active" in receipt
    assert "not recorded" in receipt
    meta = await control.branch_meta()
    assert meta.status == "active"
