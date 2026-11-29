"""The filesystem manager over owners — the MementoManager contract in ``manager.py``.

An owner is a directory under one memento home; the manager resolves a name to the memento
tree beneath it. Resolution goes through ``new_local_memento``, so the process-global
``_OWNERS`` registry hands back one ``FsMemento`` per owner root while a caller holds it — the
same-process instance defense that keeps writes consistent across the manager and any direct
factory call. An owner lives while a caller holds it, so a long-lived manager does not pin every
line it ever read, and a writable gate is released when its last holder goes away. ``memento``
and ``aio_memento`` resolve to the same underlying owner, so a sync and an async handle never
open competing gates.
"""

from __future__ import annotations

import logging
import weakref
from pathlib import Path

from ghoshell_moss.memento.abcd import Memento
from ghoshell_moss.memento.aio import AioMemento
from ghoshell_moss.memento.manager import MementoManager
from ghoshell_moss.memento._fs_aio_memento import AioFsMemento
from ghoshell_moss.memento._fs_memento import FsMemento, new_local_memento, owner_dir_for

__all__ = ["FsMementoManager"]


class FsMementoManager(MementoManager):
    """Owners under one filesystem home, weakly held."""

    def __init__(self, home: Path, *, logger: logging.Logger):
        self._home = Path(home)
        self._logger = logger
        self._owners: "weakref.WeakValueDictionary[str, FsMemento]" = weakref.WeakValueDictionary()

    def _resolve(self, owner: str) -> FsMemento:
        existing = self._owners.get(owner)
        if existing is not None:
            return existing
        owner_dir = owner_dir_for(self._home, owner)
        if not owner_dir.is_dir():
            raise FileNotFoundError(f"memento owner {owner!r} does not exist under {self._home}")
        opened = new_local_memento(owner_dir, owner=owner, logger=self._logger)
        self._owners[owner] = opened
        return opened

    def memento(self, owner: str) -> Memento:
        return self._resolve(owner)

    def aio_memento(self, owner: str) -> AioMemento:
        return AioFsMemento(self._resolve(owner))
