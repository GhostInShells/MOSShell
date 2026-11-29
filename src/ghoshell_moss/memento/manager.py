"""The manager over owners — the registry that hands out memento handles.

Deliberately decoupled from storage. The manager knows *that* an owner can be opened as a sync
(:class:`ghoshell_moss.memento.abcd.Memento`) or async
(:class:`ghoshell_moss.memento.aio.AioMemento`) handle, but not *how* an owner is persisted or
how a commit's content is read back. An owner is just a name — no declaration, no record, no
listing. Whether an owner exists is a question its storage answers; the manager only resolves
the name to a handle, and the handle's write gate is the one mutual-exclusion boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ghoshell_moss.memento.abcd import Memento
from ghoshell_moss.memento.aio import AioMemento

__all__ = ["MementoManager"]


class MementoManager(ABC):
    """Resolve an owner name to its memento handle.

    Both accessors are sync — opening a handle does not await; async lives only on the returned
    ``AioMemento``'s methods. Both resolve to the same in-memory owner, so a sync and an async
    handle never open competing gates.
    """

    @abstractmethod
    def memento(self, owner: str, *, or_create: bool = False) -> Memento:
        """The sync handle to an owner's memory.

        :raise FileNotFoundError: if the owner does not exist.
        """

    @abstractmethod
    def aio_memento(self, owner: str, *, or_create: bool = False) -> AioMemento:
        """The async handle to an owner's memory.

        :raise FileNotFoundError: if the owner does not exist.
        """
