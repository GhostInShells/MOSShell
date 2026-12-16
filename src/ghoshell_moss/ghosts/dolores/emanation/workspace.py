"""Workspace arbitration — one claim per writable path, shared by every emanation.

Parallel emanations are cheap to start and expensive to untangle: two runs handed overlapping
write roots will step on each other's files, and no prompt fixes a collision that was granted
at spawn time. The arbiter is the process-wide registry that refuses that grant up front:

- a claim is ``(holder, resolved path)``; the holder is the emanation's address
  (``work/<name>``), so a conflict names who already holds the path;
- two claims conflict when one path equals or contains the other (ancestor / descendant);
  disjoint paths never interact, and reads are not governed at all;
- ``claim(holder, path)`` acquires immediately — a conflict raises
  :class:`WorkspaceOccupiedError` ("workspace occupied by …") before any run exists;
- the returned :class:`WorkspaceClaim` is an async context manager held by the emanation
  session/loop, and releasing it (once, idempotently) frees the path.

The arbiter governs grants only; the actual filesystem fence is still the sandbox's write root.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ghoshell_container import IoCContainer, Provider

__all__ = [
    "WorkspaceArbiter",
    "WorkspaceArbiterProvider",
    "WorkspaceClaim",
    "WorkspaceOccupiedError",
]


class WorkspaceOccupiedError(RuntimeError):
    """A writable workspace overlaps a path another live claim already holds."""

    def __init__(self, path: Path, holder: str) -> None:
        self.path = path
        self.holder = holder
        super().__init__(f"workspace occupied by {holder}: {path}")


class WorkspaceClaim:
    """One held writable path — an async context manager, released once, idempotently."""

    def __init__(self, arbiter: "WorkspaceArbiter", holder: str, path: Path) -> None:
        self._arbiter = arbiter
        self._holder = holder
        self._path = path
        self._released = False

    @property
    def holder(self) -> str:
        return self._holder

    @property
    def path(self) -> Path:
        return self._path

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._arbiter._release(self._path, self._holder)

    async def __aenter__(self) -> "WorkspaceClaim":
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    def __repr__(self) -> str:
        state = "released" if self._released else "held"
        return f"WorkspaceClaim({self._holder!r}, {str(self._path)!r}, {state})"


class WorkspaceArbiter:
    """Process-wide writable-path arbitration — no two live claims may overlap."""

    def __init__(self) -> None:
        self._claims: dict[Path, str] = {}
        self._lock = threading.Lock()

    @staticmethod
    def resolve(path: str | Path) -> Path:
        """The canonical form of a claimed path — absolute, symlinks resolved."""
        text = str(path).strip()
        if not text:
            raise ValueError("workspace path must not be empty")
        return Path(text).expanduser().resolve()

    def conflicts(self, path: str | Path) -> tuple[Path, str] | None:
        """The first existing claim overlapping ``path`` — ``(claimed_path, holder)`` or None."""
        target = self.resolve(path)
        with self._lock:
            for claimed, holder in self._claims.items():
                if (
                    target == claimed
                    or target.is_relative_to(claimed)
                    or claimed.is_relative_to(target)
                ):
                    return claimed, holder
        return None

    def holder_of(self, path: str | Path) -> str | None:
        """Who holds a path (or the ancestor that contains it); None when nobody does."""
        conflict = self.conflicts(path)
        return conflict[1] if conflict is not None else None

    def claims(self) -> list[tuple[str, Path]]:
        """A snapshot of every live claim — ``(holder, path)`` pairs."""
        with self._lock:
            return [(holder, path) for path, holder in self._claims.items()]

    def claim(self, holder: str, path: str | Path) -> WorkspaceClaim:
        """Acquire ``path`` for ``holder`` now; raise if another live claim overlaps it."""
        name = (holder or "").strip()
        if not name:
            raise ValueError("workspace claim needs a holder name")
        target = self.resolve(path)
        with self._lock:
            for claimed, existing in self._claims.items():
                if (
                    target == claimed
                    or target.is_relative_to(claimed)
                    or claimed.is_relative_to(target)
                ):
                    raise WorkspaceOccupiedError(target, existing)
            self._claims[target] = name
        return WorkspaceClaim(self, name, target)

    def _release(self, path: Path, holder: str) -> None:
        with self._lock:
            if self._claims.get(path) == holder:
                del self._claims[path]

    def release_holder(self, holder: str) -> int:
        """Release every claim held by one holder (e.g. a dying module); returns how many."""
        with self._lock:
            dead = [path for path, name in self._claims.items() if name == holder]
            for path in dead:
                del self._claims[path]
        return len(dead)


class WorkspaceArbiterProvider(Provider[WorkspaceArbiter]):
    """IoC singleton — every emanation kind's module shares one arbiter."""

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> WorkspaceArbiter:
        return WorkspaceArbiter()
