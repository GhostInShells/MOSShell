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
    assert '<branch name="main" index="1" total="0">' in text
    assert "<commit" not in text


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
async def test_branch_admin_flag_mounts_fork_and_archive(tmp_path: Path):
    mementos = _manager(tmp_path)
    control = mementos.control("emanation", "main", or_create=True)
    chan = control.as_channel(branch_admin=True)
    async with chan.bootstrap() as runtime:
        assert runtime.get_command("fork") is not None
        assert runtime.get_command("archive") is not None
