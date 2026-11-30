"""The filesystem manager over owners — the MementoManager contract in ``manager.py``.

An owner is a directory under one memento home; the manager resolves a name to the memento
tree beneath it. Resolution goes through ``new_local_memento``, whose process-global registry
hands back one ``FsMemento`` per owner root while a caller holds it. That registry is the
process's only one, on purpose: two registries would be two places to forget, and an owner
with two instances in one process is two writers on one gate.

``memento`` and ``aio_memento`` resolve to the same underlying owner, so a sync and an async
handle never open competing gates.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ghoshell_moss.memento.abcd import Memento
from ghoshell_moss.memento.aio import AioMemento
from ghoshell_moss.memento.manager import MementoManager
from ghoshell_moss.memento._fs_memento import FsMemento, new_local_memento, owner_dir_for

__all__ = ["FsMementoManager"]


class FsMementoManager(MementoManager):
    """Owners under one filesystem home, resolved through the process-wide registry."""

    def __init__(self, home: Path, *, logger: logging.Logger | None = None) -> None:
        self._home = Path(home)
        self._logger = logger or logging.getLogger(__name__)

    def _resolve(self, owner: str, or_create: bool) -> FsMemento:
        owner_dir = owner_dir_for(self._home, owner)
        if or_create and not owner_dir.is_dir():
            owner_dir.mkdir(parents=True, exist_ok=True)
        if not owner_dir.is_dir():
            raise FileNotFoundError(f"memento owner {owner!r} does not exist under {self._home}")
        # ``new_local_memento`` is the process's single registry: the same owner root always
        # resolves to the same object, so every caller shares one gate, one writer, one cache.
        return new_local_memento(owner_dir, owner=owner, logger=self._logger)

    def memento(self, owner: str, *, or_create: bool = False) -> Memento:
        return self._resolve(owner, or_create)

    def aio_memento(self, owner: str, *, or_create: bool = False) -> AioMemento:
        # ``FsMemento`` implements both contracts, so the async handle *is* the owner — no
        # wrapper. This is the same object ``memento`` returns; only the caller's type view differs.
        return self._resolve(owner, or_create)
