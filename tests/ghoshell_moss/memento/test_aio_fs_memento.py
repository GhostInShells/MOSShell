"""异步 filesystem memento 契约行为测试 — 经 ``_fs_aio_memento`` 实现验证.

它持有 sync ``FsMemento``、用 ``to_thread`` 卸载, 所以这里的重点不是存储语义(已在
test_fs_memento 证过), 而是 async 面本身: 写块(``async with owner:``)、await 化、branch 包装、
以及 ``read_branch`` 的只读软约束.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from ghoshell_moss.memento.abcd import MementoReadonlyError
from ghoshell_moss.memento.aio import AioBranchReader
from ghoshell_moss.memento._fs_aio_memento import AioFsBranch, AioFsMemento
from ghoshell_moss.memento._fs_memento import FsMemento, new_local_memento

logger = logging.getLogger("test_aio_fs_memento")
logger.addHandler(logging.NullHandler())


@pytest.fixture
def sync(tmp_path: Path) -> FsMemento:
    return new_local_memento(tmp_path / "owner", owner="owner", logger=logger)


@pytest.fixture
def aio(sync: FsMemento) -> AioFsMemento:
    return AioFsMemento(sync)


@pytest.mark.asyncio
async def test_write_block_gates_writes(aio: AioFsMemento):
    with pytest.raises(MementoReadonlyError):
        await aio.create_branch("main")  # outside the block

    async with aio:
        await aio.create_branch("main")  # inside: ok

    with pytest.raises(MementoReadonlyError):
        await aio.create_branch("idea")  # block left: refused again


@pytest.mark.asyncio
async def test_create_commit_note_and_read(aio: AioFsMemento):
    async with aio:
        b = await aio.create_branch("main")
        assert isinstance(b, AioFsBranch)

        ref = await b.commit(message="title\nbody")
        await b.note(ref.id, "rewritten\ntitle")

        commits = await b.commits()
        notes = await b.notes()
        view = await b.view()

    assert [c.id for c in commits] == [ref.id]
    assert notes[ref.id].message == "rewritten\ntitle"
    assert view.commits_total == 1
    assert view.latest[-1].title == "rewritten"


@pytest.mark.asyncio
async def test_fork_returns_async_branch(aio: AioFsMemento):
    async with aio:
        parent = await aio.create_branch("main")
        await parent.commit(message="one")

        child = await parent.fork("idea")
        assert isinstance(child, AioFsBranch)
        assert child.index == 2
        fork_from = child.meta().fork_from
        assert fork_from is not None
        assert fork_from.branch_id == parent.ref.branch_id


@pytest.mark.asyncio
async def test_read_branch_is_a_read_only_handle(aio: AioFsMemento):
    async with aio:
        await aio.create_branch("main")

        handle = await aio.read_branch("main")
        assert isinstance(handle, AioBranchReader)
        assert handle.owner == "owner"
        assert await handle.commits() == []


@pytest.mark.asyncio
async def test_list_branches_async(aio: AioFsMemento):
    async with aio:
        await aio.create_branch("main")
        await aio.create_branch("idea")

        names = sorted(b.name for b in await aio.list_branches())
        assert names == ["idea", "main"]


@pytest.mark.asyncio
async def test_concurrent_commits_get_their_own_seq(aio: AioFsMemento):
    """并发 await 多次 commit: 每个拿到唯一 seq(安全), 顺序不保证(无事务)."""
    async with aio:
        b = await aio.create_branch("main")
        await asyncio.gather(*(b.commit(message=f"c{i}") for i in range(8)))

        seqs = [c.seq for c in await b.commits()]
    assert seqs == list(range(1, 9))


@pytest.mark.asyncio
async def test_ensure_memento_async(aio: AioFsMemento):
    async with aio:
        b = await aio.create_branch("main")
        await b.commit(message="anchor")

        path = await b.ensure_memento(1)
        assert path.exists()

        view = await b.get_commit(1)
        assert view.memento == path
