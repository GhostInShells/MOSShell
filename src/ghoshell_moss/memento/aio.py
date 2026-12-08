"""The async twin of :mod:`ghoshell_moss.memento.abcd`.

Same data models (imported from ``abcd``), same semantics — but every storage call is awaited
and carries an ``a`` prefix (``acommits`` / ``acreate_branch`` / …), because the prefix is the
whole difference a reader needs to see at a call site. Construction-time facts stay sync
(``ref`` / ``address`` / ``index`` / ``meta``) — they are already in memory.

Full semantics are defined once, in ``abcd``. This file only records where the async variant
differs:

- every IO call is awaited;
- write permission is the same block as in ``abcd``, and it is **not re-entrant**: one owner
  has one block holder at a time;
- a write's promises are the same on both surfaces: a returned write has taken effect, accepted
  writes take effect in acceptance order, and a caller that stops waiting does not undo its
  write.

The sync contract is for callers that cannot await (CLI, cancellation paths); this one is for
the event loop. A backend picks whichever contract it is written for — one backend may satisfy
both, as the filesystem implementation does, in which case the two type views are the same
object.

The read surface is split exactly like ``abcd``: :class:`AioBranchReader` is the read-only
twin of ``BranchReader`` (facts + reads, no writes), and :class:`AioBranch` adds the writes.
``AioMemento.read_branch`` hands back the read-only type — a soft constraint, not a distinct
object.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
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
    StagedFile,
)

__all__ = ["AioBranchReader", "AioBranch", "AioMemento"]


class AioBranchReader(ABC):
    """Async read-only twin of :class:`ghoshell_moss.memento.abcd.BranchReader`.

    The construction-time facts (``ref`` / ``address`` / ``path`` / ``owner`` / ``index`` /
    ``meta``) are already in memory and stay sync. Reads are awaited because they may go to
    storage. This is the soft-constraint surface: ``read_branch`` returns this type, so a
    caller that only reads never sees a write method.
    """

    @property
    @abstractmethod
    def ref(self) -> BranchRef:
        """Sync fact — see ``abcd.BranchReader.ref``."""

    @abstractmethod
    def address(self) -> BranchAddr:
        """Sync fact — see ``abcd.BranchReader.address``."""

    @property
    @abstractmethod
    def path(self) -> Path:
        """Sync fact — see ``abcd.BranchReader.path``."""

    @property
    @abstractmethod
    def owner(self) -> str:
        """Sync fact — see ``abcd.BranchReader.owner``."""

    @property
    @abstractmethod
    def index(self) -> int:
        """Sync fact — see ``abcd.BranchReader.index``."""

    @abstractmethod
    def meta(self) -> BranchMeta:
        """Sync fact — see ``abcd.BranchReader.meta``."""

    @abstractmethod
    async def acommits(self) -> list[CommitRef]:
        """Async read — see ``abcd.BranchReader.commits``."""

    @abstractmethod
    async def anotes(self) -> dict[str, Note]:
        """Async read — see ``abcd.BranchReader.notes``."""

    @abstractmethod
    async def aget_commit(self, seq: int) -> CommitView | None:
        """Async read — see ``abcd.BranchReader.get_commit``."""

    @abstractmethod
    async def aconfluences(self) -> list[Confluence]:
        """Async read — see ``abcd.BranchReader.confluences``."""

    @abstractmethod
    async def apending_children(self) -> list[Child]:
        """Async read — see ``abcd.BranchReader.pending_children``."""

    @abstractmethod
    async def asearch(self, pattern: str, *, limit: int = 50) -> list[CommitView]:
        """Async read — see ``abcd.BranchReader.search``."""

    @abstractmethod
    async def astaged(self) -> list[StagedFile]:
        """Async read — see ``abcd.BranchReader.staged``."""

    @abstractmethod
    async def aview(self, *, n: int = 10, until: int | None = None, titles: int = 8) -> BranchView:
        """Async read — see ``abcd.BranchReader.view``."""


class AioBranch(AioBranchReader, ABC):
    """Async twin of :class:`ghoshell_moss.memento.abcd.Branch` — the write half.

    Inherits the read surface from :class:`AioBranchReader`; the writes are awaited because
    they take the branch's write lock and the owner's write block.
    """

    @abstractmethod
    async def acommit(
            self,
            *,
            message: str = "",
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            recipients: list[BranchAddr] | None = None,
    ) -> CommitRef:
        """Async write under the branch write lock and the owner write block — see ``abcd.Branch.commit``."""

    @abstractmethod
    async def anote(
            self,
            commit_id: str,
            message: str,
            error: str = "",
            *,
            recipients: list[BranchAddr] | None = None,
    ) -> Note:
        """Async write under the owner write block — see ``abcd.Branch.note``."""

    @abstractmethod
    async def async_add_child(self, child: Child) -> None:
        """Async write under the owner write block — see ``abcd.Branch.add_child``."""

    @abstractmethod
    async def aconfluence(self, confluence: Confluence) -> None:
        """Async write under the owner write block — see ``abcd.Branch.confluence``."""

    @abstractmethod
    async def aquery_commits(
            self,
            *,
            from_date: datetime | None = None,
            until_date: datetime | None = None,
    ) -> list[CommitRef]:
        """Async read — see ``abcd.Branch.query_commits``."""

    @abstractmethod
    async def afork(self, name: str, description: str = "", *, commit_id: str = "") -> "AioBranch":
        """Async write under the branch write lock and the owner write block — see ``abcd.Branch.fork``."""

    @abstractmethod
    async def aensure_memento(self, seq: int) -> Path:
        """Async write under the owner write block — see ``abcd.Branch.ensure_memento``."""

    @abstractmethod
    async def astage(
            self,
            title: str,
            path: str | Path,
            *,
            to: str = "",
            mv: bool = True,
    ) -> StagedFile:
        """Async write under the owner write block — see ``abcd.Branch.stage``."""

    @abstractmethod
    async def adocument(
            self,
            *,
            description: str | None = None,
            status: str | None = None,
    ) -> BranchMeta:
        """Async write under the owner write block — see ``abcd.Branch.document``.

        The twin is *awaited*, not blocked on: a caller on the loop submits the write to the
        owner's one writer and awaits its future, exactly as ``acommit`` does. Nothing here may
        start a second thread to wait for the first — the write is already the writer's work.
        """


class AioMemento(ABC):
    """Async twin of :class:`ghoshell_moss.memento.abcd.Memento`.

    Write permission is the async write block: ``async with owner:`` enters the gate and every
    write is awaited while it is held. ``close`` and the construction-time facts stay sync.
    """

    @property
    @abstractmethod
    def owner(self) -> str:
        """Sync fact — see ``abcd.Memento.owner``."""

    @property
    @abstractmethod
    def root(self) -> Path:
        """Sync fact — see ``abcd.Memento.root``."""

    @property
    @abstractmethod
    def readonly(self) -> bool:
        """Sync fact — see ``abcd.Memento.readonly``."""

    @abstractmethod
    def close(self) -> None:
        """End the write block however it was entered — see ``abcd.Memento.close``.

        The async twin is ``__aexit__``; both do the same thing: let the owner's writer apply
        what it already holds, then release the block. Idempotent, and safe on every shutdown
        path (normal exit, cancellation, failed start).
        """

    @abstractmethod
    async def __aenter__(self) -> "AioMemento":
        """Enter the async write block — take the gate and start the owner's single writer.

        Not re-entrant: a nested entry, a second task, or a block already held as sync raises.
        ``write permission`` is a property of this block, so a backend must not default this to
        a no-op — a write with no gate behind it is exactly the failure this contract exists
        to prevent.
        """

    @abstractmethod
    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Leave the async write block — apply what was submitted, then release the gate."""

    @abstractmethod
    async def acreate_branch(
            self,
            name: str,
            description: str = "",
            *,
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            fork_from: ForkRef | None = None,
    ) -> AioBranch:
        """Async write under the owner write block — see ``abcd.Memento.create_branch``."""

    @abstractmethod
    async def aget_branch(self, name: str, *, archived: bool = True) -> AioBranch | None:
        """Async read — see ``abcd.Memento.get_branch``."""

    @abstractmethod
    async def aread_branch(self, name: str, *, archived: bool = True) -> AioBranchReader | None:
        """Async read — see ``abcd.Memento.read_branch``."""

    @abstractmethod
    async def alist_branches(self) -> list[BranchRef]:
        """Async read — see ``abcd.Memento.list_branches``."""

    @abstractmethod
    async def alist_branch_entries(self) -> list[tuple[int, BranchRef]]:
        """Async read — see ``abcd.Memento.list_branch_entries``."""

    @abstractmethod
    async def alist_branch_catalog(
            self,
            *,
            offset: int = 0,
            limit: int | None = None,
    ) -> tuple[int, list[tuple[int, BranchRef, bool]]]:
        """Async read — see ``abcd.Memento.list_branch_catalog``."""

    @abstractmethod
    async def aget_branch_by_index(self, index: int) -> AioBranch | None:
        """Async read — see ``abcd.Memento.get_branch_by_index``."""

    @abstractmethod
    async def achildren_of(self, name: str) -> list[BranchAddr]:
        """Async read — see ``abcd.Memento.children_of``."""

    @abstractmethod
    async def aresolve_commit(self, coord: str) -> CommitView | None:
        """Async read — see ``abcd.Memento.resolve_commit``."""

    @abstractmethod
    async def async_archive_branch(self, name: str) -> list[BranchAddr]:
        """Async write under the owner write block — see ``abcd.Memento.archive_branch``."""

    @abstractmethod
    def on_event(self, callback: Callable[[BranchEvent], None]) -> Callable[[], None]:
        """Sync in-memory subscription — see ``abcd.Memento.on_event``."""
