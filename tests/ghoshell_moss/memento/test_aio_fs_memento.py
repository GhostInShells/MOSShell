"""异步 filesystem memento 契约行为测试 — ``FsMemento`` 同时实现 sync/async 两个契约.

重点不是存储语义 (已在 test_fs_memento 证过), 而是 async 面本身: 写块 (``async with owner:``)、
单 writer 队列的提交序、不可重入、混用 sync/async 的拒绝、以及缓存热路径不 dispatch 线程.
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
async def test_concurrent_commits_are_applied_in_submission_order(aio: FsMemento):
    """并发 submit 多次 commit: 唯一的 seq, 且按提交序落盘 —— 单 writer 的承诺."""
    async with aio:
        b = await aio.acreate_branch("main")
        await asyncio.gather(*(b.acommit(message=f"c{i}") for i in range(8)))

        seqs = [c.seq for c in await b.acommits()]
        messages = [(await b.aget_commit(seq)).note.message for seq in range(1, 9)]
    assert seqs == list(range(1, 9))
    assert messages == [f"c{i}" for i in range(8)]


@pytest.mark.asyncio
async def test_a_submitted_write_is_not_dropped_when_the_caller_is_cancelled(aio: FsMemento):
    """提交即事实: 调用方取消只停止等待, 已经进队的写仍然落盘."""
    async with aio:
        b = await aio.acreate_branch("main")
        pending = asyncio.create_task(b.acommit(message="accepted"))
        await asyncio.sleep(0)  # let the write reach the queue
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        # The queue is FIFO: this commit completing proves the cancelled one was applied first.
        await b.acommit(message="after")

        commits = await b.acommits()
        assert [c.seq for c in commits] == [1, 2]
        assert (await b.aget_commit(1)).note.message == "accepted"


@pytest.mark.asyncio
async def test_the_async_block_is_not_reentrant(aio: FsMemento):
    """一个 owner 一个 writer: 第二次进块是第二个 writer, 必须被拒."""
    async with aio:
        with pytest.raises(RuntimeError):
            async with aio:
                pass


@pytest.mark.asyncio
async def test_a_sync_block_cannot_be_opened_inside_the_async_block(aio: FsMemento):
    async with aio:
        with pytest.raises(RuntimeError):
            with aio:
                pass


@pytest.mark.asyncio
async def test_an_async_block_cannot_be_opened_inside_the_sync_block(aio: FsMemento):
    with aio:
        with pytest.raises(RuntimeError):
            async with aio:
                pass


@pytest.mark.asyncio
async def test_close_inside_the_block_ends_it(aio: FsMemento):
    """``close`` 收尾: 先把 writer 手里的活做完, 再放门; 之后写被拒."""
    async with aio:
        b = await aio.acreate_branch("main")
        aio.close()
        with pytest.raises(MementoReadonlyError):
            await b.acommit(message="after close")

    # the block ended, not the owner: it opens again cleanly
    async with aio:
        assert [c.seq for c in await b.acommits()] == []


@pytest.mark.asyncio
async def test_the_two_surfaces_write_through_the_same_writer(aio: FsMemento):
    """sync 方法与 async 方法是同一笔写的两种语法: 同一个 writer, 同一个顺序."""
    async with aio:
        b = await aio.acreate_branch("main")
        sync_ref = b.commit(message="sync")
        async_ref = await b.acommit(message="async")

        commits = await b.acommits()
    assert [c.seq for c in commits] == [1, 2]
    assert [sync_ref.seq, async_ref.seq] == [1, 2]


@pytest.mark.asyncio
async def test_readonly_is_false_only_while_the_block_is_held(aio: FsMemento):
    assert aio.readonly
    async with aio:
        assert not aio.readonly
    assert aio.readonly


@pytest.mark.asyncio
async def test_async_writes_work_inside_a_sync_block(aio: FsMemento):
    """sync 块里 await 一次 async 写: 写仍归那一个 writer, 不需要另开块."""
    with aio:
        b = aio.create_branch("main")
        ref = await b.acommit(message="async in a sync block")

    assert ref.seq == 1


@pytest.mark.asyncio
async def test_ensure_memento_async(aio: FsMemento):
    async with aio:
        b = await aio.acreate_branch("main")
        await b.acommit(message="anchor")

        path = await b.aensure_memento(1)
        assert path.exists()

        view = await b.aget_commit(1)
        assert view.memento == path


@pytest.mark.asyncio
async def test_document_rewrites_the_label_and_the_catalog_row_together(aio: FsMemento):
    """一条线的 label 住两个文件: ``meta.json`` 是自己的记录, ``{name}.ref.json`` 是 catalog 读的.

    只写一个, 这条线就会挂着自己不再声称的名字 —— 一次调用写两处是这里承诺的事; 创建事实
    (id / 名字 / 创建时间) 一律不动, 否则坐标系会说谎.
    """
    async with aio:
        branch = await aio.acreate_branch("main", "first label")
        before = branch.meta()

        meta = await branch.adocument(description="second label", status="parked")
        entries = await aio.alist_branch_entries()

    assert (meta.description, meta.status) == ("second label", "parked")
    assert (meta.branch_id, meta.name, meta.created) == (
        before.branch_id, before.name, before.created,
    )

    ref = next(ref for _, ref in entries if ref.name == "main")
    assert (ref.description, ref.status) == ("second label", "parked")


@pytest.mark.asyncio
async def test_document_outside_the_write_block_is_refused(aio: FsMemento):
    """和 commit 同一条闸: 拿不到写块就没有 writer, 改 meta 也不行."""
    async with aio:
        branch = await aio.acreate_branch("main", "label")

    with pytest.raises(MementoReadonlyError):
        await branch.adocument(status="parked")
