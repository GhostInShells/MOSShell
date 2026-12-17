"""Workspace arbitration — one claim per writable path, shared by every emanation.

Parallel emanations are cheap to start and expensive to untangle: two runs handed overlapping
write roots will step on each other's files, and no prompt fixes a collision that was granted
at spawn time. The arbiter is the process-wide registry that refuses that grant up front:

- a claim is ``(holder, resolved path, parent)``; the holder is the emanation's address
  (``work/<name>``), so a conflict names who already holds the path;
- two claims **at the same level** conflict when one path equals or contains the other
  (ancestor / descendant); disjoint paths never interact, and reads are not governed at all;
- the level is the parent claim's holder: a root claim (``parent=None``) stands alone, and a
  child claim (``parent=<holder>``) must sit inside its parent's path and is checked only
  against its siblings — the same-level protection that lets a commune hold a directory while
  its works and sub-communes hold disjoint subdirectories inside it;
- ``claim(holder, path, parent=None)`` acquires immediately — a conflict raises
  :class:`WorkspaceOccupiedError` ("workspace occupied by …") before any run exists;
- the returned :class:`WorkspaceClaim` is an async context manager held by the emanation
  session/loop, and releasing it (once, idempotently) frees the path.

The arbiter governs grants only; the actual filesystem fence is still the sandbox's write root.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Claim:
    holder: str
    path: Path
    parent: str | None = None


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
    """Process-wide writable-path arbitration — same-level claims may not overlap."""

    def __init__(self) -> None:
        self._claims: dict[Path, _Claim] = {}
        self._lock = threading.Lock()

    @staticmethod
    def resolve(path: str | Path) -> Path:
        """The canonical form of a claimed path — absolute, symlinks resolved."""
        text = str(path).strip()
        if not text:
            raise ValueError("workspace path must not be empty")
        return Path(text).expanduser().resolve()

    @staticmethod
    def _overlaps(a: Path, b: Path) -> bool:
        return a == b or a.is_relative_to(b) or b.is_relative_to(a)

    def conflicts(self, path: str | Path) -> tuple[Path, str] | None:
        """The most specific existing claim overlapping ``path`` — ``(claimed_path, holder)``."""
        target = self.resolve(path)
        with self._lock:
            matches = [
                (claim.path, claim.holder)
                for claim in self._claims.values()
                if self._overlaps(target, claim.path)
            ]
        if not matches:
            return None
        matches.sort(key=lambda item: len(item[0].parts), reverse=True)
        return matches[0]

    def holder_of(self, path: str | Path) -> str | None:
        """Who holds a path — the most specific claim containing it; None when nobody does."""
        target = self.resolve(path)
        with self._lock:
            containing = [
                claim for claim in self._claims.values()
                if target == claim.path or target.is_relative_to(claim.path)
            ]
            if containing:
                return max(containing, key=lambda item: len(item.path.parts)).holder
            overlapping = [
                claim for claim in self._claims.values()
                if self._overlaps(target, claim.path)
            ]
        if not overlapping:
            return None
        return max(overlapping, key=lambda item: len(item.path.parts)).holder

    def claims(self) -> list[tuple[str, Path]]:
        """A snapshot of every live claim — ``(holder, path)`` pairs."""
        with self._lock:
            return [(claim.holder, claim.path) for claim in self._claims.values()]

    def claim(
            self,
            holder: str,
            path: str | Path,
            *,
            parent: str | None = None,
    ) -> WorkspaceClaim:
        """Acquire ``path`` for ``holder`` now; raise if a sibling claim overlaps it.

        ``parent`` names the enclosing claim's holder for a hierarchical grant: the new path
        must sit inside the parent's path, and the overlap check runs only against claims at
        the same level (same parent). Without a parent, the claim is at the root level and
        checked against every other root claim.
        """
        name = (holder or "").strip()
        if not name:
            raise ValueError("workspace claim needs a holder name")
        target = self.resolve(path)
        parent_name = (parent or "").strip() or None
        with self._lock:
            if parent_name is not None:
                parent_claim = next(
                    (claim for claim in self._claims.values() if claim.holder == parent_name),
                    None,
                )
                if parent_claim is None:
                    raise ValueError(f"parent claim `{parent_name}` is not held")
                if target == parent_claim.path or not target.is_relative_to(parent_claim.path):
                    raise ValueError(
                        f"workspace {target} must be strictly inside its parent claim "
                        f"{parent_name}: {parent_claim.path}"
                    )
            for existing in self._claims.values():
                if existing.parent != parent_name:
                    continue
                if self._overlaps(target, existing.path):
                    raise WorkspaceOccupiedError(target, existing.holder)
            self._claims[target] = _Claim(holder=name, path=target, parent=parent_name)
        return WorkspaceClaim(self, name, target)

    def _release(self, path: Path, holder: str) -> None:
        with self._lock:
            claim = self._claims.get(path)
            if claim is not None and claim.holder == holder:
                del self._claims[path]

    def release_holder(self, holder: str) -> int:
        """Release every claim held by one holder (e.g. a dying module); returns how many."""
        with self._lock:
            dead = [path for path, claim in self._claims.items() if claim.holder == holder]
            for path in dead:
                del self._claims[path]
        return len(dead)


class WorkspaceArbiterProvider(Provider[WorkspaceArbiter]):
    """IoC singleton — every emanation kind's module shares one arbiter."""

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> WorkspaceArbiter:
        return WorkspaceArbiter()
