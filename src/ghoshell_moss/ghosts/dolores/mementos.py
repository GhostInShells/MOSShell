"""Memento owners of one ghost process, addressed by name.

A ghost home holds several owners — the ego's line, a dreamer's, a field's. They share one
memento home and differ by owner name, and the name is what a coordinate is scoped to: it is
passed in, never guessed from a path segment.

The manager holds only weak references. An owner lives while a caller holds it, which keeps a
long-running process from pinning every line it ever read; a writable gate is released when
its last holder goes away, the same way the filesystem registry behaves.
"""

from __future__ import annotations

from ghoshell_container import IoCContainer, Provider
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.core.blueprint.ghost import GhostHome
from ghoshell_moss.memento import AioMemento, FsMementoManager

__all__ = [
    "DOLORES_MEMENTO_ROOT",
    "DoloresMementoManager",
    "FsDoloresMementosProvider",
]

# The memento home under a ghost home: one directory per owner name.
DOLORES_MEMENTO_ROOT = ".memento"


class DoloresMementoManager(FsMementoManager):
    """Resolve an owner name to its memento, inside one memento home."""

    def get(self, owner: str, *, or_create: bool = False) -> AioMemento:
        """Open (or return) one owner.

        :raise FileNotFoundError: if owner does not exist and not create a one.
        """
        return self.aio_memento(owner, or_create=or_create)


class FsDoloresMementosProvider(Provider[DoloresMementoManager]):
    """Provide the ghost's memento owners as an IoC singleton.

    Cheap at boot: only the manager is built. An owner is opened when something asks for it
    by name, so a ghost that never touches its trajectory pays nothing.
    """

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> DoloresMementoManager:
        ghost_home = con.force_fetch(GhostHome)
        logger = con.force_fetch(LoggerItf)
        return DoloresMementoManager(
            home=ghost_home.home() / DOLORES_MEMENTO_ROOT,
            logger=logger,
        )
