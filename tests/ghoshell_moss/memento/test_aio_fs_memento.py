"""异步 filesystem memento 契约行为测试 — ``FsMemento`` 同时实现 sync/async 两个契约.

重点不是存储语义 (已在 test_fs_memento 证过), 而是 async 面本身: 写块 (``async with owner:``)、
await 化、``read_branch`` 的只读软约束, 以及缓存热路径 (``acommits``/``anotes``) 不 dispatch 线程.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from ghoshell_moss.memento.abcd import MementoReadonlyError
from ghoshell_moss.memento.aio import AioBranch, AioBranchReader
from ghoshell_moss.memento._fs_memento import FsMemento, new_local_memento

logger = logging.getLogger("test_aio_fs_memento")
logger.addHandler(logging.NullHandler())


@pytest.fixture
def sync(tmp_path: Path) -> FsMemento:
    return new_local_memento(tmp_path / "owner", owner="owner", logger=logger)


@pytest.fixture
def aio(sync: FsMemento) -> FsMemento:
    # FsMemento 同时实现 Memento 与 AioMemento — 异步句柄就是同一个对象, 不再有 AioFsMemento 壳.
    return sync


@pytest.mark.asyncio
async def test_write_block_gates_writes(aio: FsMemento):
    with pytest.raises(MementoReadonlyError):
        await aio.acreate_branch("main")  # outside the block

    async with aio:
        await aio.acreate_branch("main")  # inside: ok

    with pytest.raises(MementoReadonlyError):
        await aio.acreate_branch("idea")  # block left: refused again


@pytest.mark.asyncio
async def test_create_commit_note_and_read(aio: FsMemento):
    async with aio:
        b = await aio.acreate_branch("main")
        assert isinstance(b, AioBranch)

        ref = await b.acommit(message="title\nbody")
        await b.anote(ref.id, "rewritten\ntitle")

        commits = await b.acommits()
        notes = await b.anotes()
        view = await b.aview()

    assert [c.id for c in commits] == [ref.id]
    assert notes[ref.id].message == "rewritten\ntitle"
    assert view.commits_total == 1
    assert view.latest[-1].title == "rewritten"


@pytest.mark.asyncio
async def test_fork_returns_async_branch(aio: FsMemento):
    async with aio:
        parent = await aio.acreate_branch("main")
        await parent.acommit(message="one")

        child = await parent.afork("idea")
        assert isinstance(child, AioBranch)
        assert child.index == 2
        fork_from = child.meta().fork_from
        assert fork_from is not None
        assert fork_from.branch_id == parent.ref.branch_id


@pytest.mark.asyncio
async def test_read_branch_is_a_read_only_handle(aio: FsMemento):
    async with aio:
        await aio.acreate_branch("main")

        handle = await aio.aread_branch("main")
        assert isinstance(handle, AioBranchReader)
        assert handle.owner == "owner"
        assert await handle.acommits() == []


@pytest.mark.asyncio
async def test_list_branches_async(aio: FsMemento):
    async with aio:
        await aio.acreate_branch("main")
        await aio.acreate_branch("idea")

        names = sorted(b.name for b in await aio.alist_branches())
        assert names == ["idea", "main"]


@pytest.mark.asyncio
async def test_concurrent_commits_get_their_own_seq(aio: FsMemento):
    """并发 await 多次 commit: 每个拿到唯一 seq(安全), 顺序不保证(无事务)."""
    async with aio:
        b = await aio.acreate_branch("main")
        await asyncio.gather(*(b.acommit(message=f"c{i}") for i in range(8)))

        seqs = [c.seq for c in await b.acommits()]
    assert seqs == list(range(1, 9))


@pytest.mark.asyncio
async def test_ensure_memento_async(aio: FsMemento):
    async with aio:
        b = await aio.acreate_branch("main")
        await b.acommit(message="anchor")

        path = await b.aensure_memento(1)
        assert path.exists()

        view = await b.aget_commit(1)
        assert view.memento == path
