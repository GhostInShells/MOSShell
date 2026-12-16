"""Memento owners of one ghost process, addressed by name.

A ghost home holds several owners — the ego's line, a dreamer's, a field's. They share one
memento home and differ by owner name, and the name is what a coordinate is scoped to: it is
passed in, never guessed from a path segment.

The manager holds only weak references. An owner lives while a caller holds it, which keeps a
long-running process from pinning every line it ever read; a writable gate is released when
its last holder goes away, the same way the filesystem registry behaves.
"""

from __future__ import annotations

from pathlib import Path

from ghoshell_container import IoCContainer, Provider

from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.core.blueprint.ghost import GhostHome
from ghoshell_moss.memento import AioMemento, FsMementoManager

from .control import ChatAtCommit, CommitAnchorHook, MementoControl, ReadCommit
from .view import MementoViewConfig

__all__ = [
    "DOLORES_MEMENTO_ROOT",
    "EGO_OWNER",
    "DoloresMementoManager",
    "FsDoloresMementosProvider",
]

# The memento home under a ghost home: one directory per owner name.
DOLORES_MEMENTO_ROOT = ".memento"

# The owner whose line the ego lives on. It is a name, not a path: a subprocess or a hook
# asks the registry for it instead of guessing a directory.
EGO_OWNER = "ego"


class DoloresMementoManager(FsMementoManager):
    """Resolve an owner name to its memento, inside one memento home."""

    def get(self, owner: str, *, or_create: bool = False) -> AioMemento:
        """Open (or return) one owner.

        :raise FileNotFoundError: if owner does not exist and not create a one.
        """
        return self.aio_memento(owner, or_create=or_create)

    def control(
            self,
            owner: str,
            branch: str,
            *,
            or_create: bool = False,
            config: MementoViewConfig | None = None,
            ground_dir: str | Path | None = None,
            template: str | None = None,
            boundary: str | Path | None = None,
            read: ReadCommit | None = None,
            chat: ChatAtCommit | None = None,
            commit_anchor: CommitAnchorHook | None = None,
            logger=None,
    ) -> MementoControl:
        """Open one owner and bind a control to one of its lines.

        ``or_create`` creates the owner directory, never a branch: a branch is a line with a
        name and a ground, and that decision belongs to the caller (``control.ensure_branch``).
        ``ground_dir``/``template`` are the caller's branch-ground convention; None means the
        rendered memento has no branch ground child.
        """
        memento = self.get(owner, or_create=or_create)
        return MementoControl(
            self,
            memento,
            branch,
            config=config,
            ground_dir=ground_dir,
            template=template,
            boundary=boundary,
            read=read,
            chat=chat,
            commit_anchor=commit_anchor,
            logger=logger,
        )

    def owners(self) -> list[str]:
        """Every owner directory under the memento home, sorted; hidden entries ignored."""
        if not self._home.is_dir():
            return []
        return sorted(
            path.name
            for path in self._home.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )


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
