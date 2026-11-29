"""The async filesystem memento — the AioMemento / AioBranch contract in ``aio.py``.

It holds a sync :class:`FsMemento` and offloads every storage call to a worker thread via
``asyncio.to_thread``, so the event loop never blocks on file IO. Nothing here re-implements
storage: reads reuse the sync core's cache, and writes inherit its serialization — the sync
core already derives ``seq`` / ``index`` under a lock and appends atomically. The only logic
this layer adds is the async write block (``async with owner:``) and wrapping the branches the
owner hands back as async handles.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from ghoshell_moss.memento.abcd import (
    BranchAddr,
    BranchEvent,
    BranchMeta,
    BranchRef,
    BranchView,
    Child,
    CommitRef,
    CommitView,
    Confluence,
    ForkRef,
    Note,
)
from ghoshell_moss.memento.aio import AioBranch, AioBranchReader, AioMemento
from ghoshell_moss.memento._fs_memento import FsBranch, FsMemento

__all__ = ["AioFsBranch", "AioFsMemento"]


class AioFsBranch(AioBranch):
    """An async handle over a sync :class:`FsBranch`."""

    def __init__(self, sync: FsBranch):
        self._sync = sync

    # ── construction-time facts (sync) ──
    @property
    def ref(self) -> BranchRef:
        return self._sync.ref

    def address(self) -> BranchAddr:
        return self._sync.address()

    @property
    def path(self) -> Path:
        return self._sync.path

    @property
    def owner(self) -> str:
        return self._sync.owner

    @property
    def index(self) -> int:
        return self._sync.index

    def meta(self) -> BranchMeta:
        return self._sync.meta()

    # ── async reads (reuse the sync cache) ──
    async def commits(self) -> list[CommitRef]:
        return await asyncio.to_thread(self._sync.commits)

    async def notes(self) -> dict[str, Note]:
        return await asyncio.to_thread(self._sync.notes)

    async def get_commit(self, seq: int) -> CommitView | None:
        return await asyncio.to_thread(self._sync.get_commit, seq)

    async def confluences(self) -> list[Confluence]:
        return await asyncio.to_thread(self._sync.confluences)

    async def pending_children(self) -> list[Child]:
        return await asyncio.to_thread(self._sync.pending_children)

    async def view(self, *, n: int = 10, until: int | None = None, titles: int = 8) -> BranchView:
        return await asyncio.to_thread(self._sync.view, n=n, until=until, titles=titles)

    async def query_commits(
            self,
            *,
            from_date: datetime | None = None,
            until_date: datetime | None = None,
    ) -> list[CommitRef]:
        return await asyncio.to_thread(self._sync.query_commits, from_date=from_date, until_date=until_date)

    # ── async writes (inherit the sync serialization) ──
    async def commit(
            self,
            *,
            message: str = "",
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            recipients: list[BranchAddr] | None = None,
    ) -> CommitRef:
        return await asyncio.to_thread(
            self._sync.commit, message=message, metatype=metatype, metadata=metadata, recipients=recipients
        )

    async def note(
            self,
            commit_id: str,
            message: str,
            error: str = "",
            *,
            recipients: list[BranchAddr] | None = None,
    ) -> Note:
        return await asyncio.to_thread(self._sync.note, commit_id, message, error, recipients=recipients)

    async def add_child(self, child: Child) -> None:
        await asyncio.to_thread(self._sync.add_child, child)

    async def confluence(self, confluence: Confluence) -> None:
        await asyncio.to_thread(self._sync.confluence, confluence)

    async def fork(self, name: str, description: str = "", *, commit_id: str = "") -> "AioFsBranch":
        branch = await asyncio.to_thread(self._sync.fork, name, description, commit_id=commit_id)
        return AioFsBranch(branch)

    async def ensure_memento(self, seq: int) -> Path:
        return await asyncio.to_thread(self._sync.ensure_memento, seq)


class AioFsMemento(AioMemento):
    """An async handle over a sync :class:`FsMemento`."""

    def __init__(self, sync: FsMemento):
        self._sync = sync

    # ── construction-time facts (sync) ──
    @property
    def owner(self) -> str:
        return self._sync.owner

    @property
    def root(self) -> Path:
        return self._sync.root

    def close(self) -> None:
        self._sync.close()

    async def __aenter__(self) -> "AioFsMemento":
        await asyncio.to_thread(self._sync.__enter__)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await asyncio.to_thread(self._sync.__exit__, exc_type, exc, tb)

    # ── async reads ──
    async def get_branch(self, name: str, *, archived: bool = True) -> AioFsBranch | None:
        branch = await asyncio.to_thread(self._sync.get_branch, name, archived=archived)
        return AioFsBranch(branch) if branch is not None else None

    async def read_branch(self, name: str, *, archived: bool = True) -> AioBranchReader | None:
        branch = await asyncio.to_thread(self._sync.get_branch, name, archived=archived)
        return AioFsBranch(branch) if branch is not None else None

    async def list_branches(self) -> list[BranchRef]:
        return await asyncio.to_thread(self._sync.list_branches)

    async def list_branch_entries(self) -> list[tuple[int, BranchRef]]:
        return await asyncio.to_thread(self._sync.list_branch_entries)

    async def list_branch_catalog(
            self,
            *,
            offset: int = 0,
            limit: int | None = None,
    ) -> tuple[int, list[tuple[int, BranchRef, bool]]]:
        return await asyncio.to_thread(self._sync.list_branch_catalog, offset=offset, limit=limit)

    async def get_branch_by_index(self, index: int) -> AioFsBranch | None:
        branch = await asyncio.to_thread(self._sync.get_branch_by_index, index)
        return AioFsBranch(branch) if branch is not None else None

    async def children_of(self, name: str) -> list[BranchAddr]:
        return await asyncio.to_thread(self._sync.children_of, name)

    async def resolve_commit(self, coord: str) -> CommitView | None:
        return await asyncio.to_thread(self._sync.resolve_commit, coord)

    # ── async writes ──
    async def create_branch(
            self,
            name: str,
            description: str = "",
            *,
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            fork_from: ForkRef | None = None,
    ) -> AioFsBranch:
        branch = await asyncio.to_thread(
            self._sync.create_branch, name, description,
            metatype=metatype, metadata=metadata, fork_from=fork_from,
        )
        return AioFsBranch(branch)

    async def archive_branch(self, name: str) -> list[BranchAddr]:
        return await asyncio.to_thread(self._sync.archive_branch, name)

    def on_event(self, callback: Callable[[BranchEvent], None]) -> Callable[[], None]:
        return self._sync.on_event(callback)
