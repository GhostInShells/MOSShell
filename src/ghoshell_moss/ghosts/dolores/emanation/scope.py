"""Scope identity — how an emanation names the directory it is responsible for.

A scope is a directory, and its identity is **relative to the home that contains it**: a copied
project or a moved ghost home keeps the same line, an absolute path would mint a new one per host.
Two homes exist — the project and the ghost home, which may live outside the project — so a
ghost-home scope carries a ``ghost:`` prefix and the two can never collide.

Nothing here is kind-specific: the kind supplies its own branch prefix and its own description
prefix, and gets the same address arithmetic every other kind uses.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

__all__ = [
    "branch_name",
    "home_write_guard",
    "instance_name",
    "normalize_scope",
    "scope_conflict",
    "scope_digest",
    "scope_key",
    "scope_metadata",
    "scope_root",
    "slug",
]

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_BRANCH_STEM_LIMIT = 32
_INSTANCE_STEM_LIMIT = 24


def normalize_scope(raw: str, project_home: Path) -> Path:
    """Resolve one scope path: relative to the project home, ``~`` expanded, absolute.

    Existence and boundary checks are separate, so this stays a pure path operation and can be
    tested without a filesystem.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("scope must not be empty")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = Path(project_home) / path
    return path.resolve()


def home_write_guard(
        target: Path,
        project_home: Path,
        ghost_home: Path | None = None,
) -> str | None:
    """The one boundary every writable scope must respect: a home root is never given away.

    A target equal to, or an ancestor of, the project home or the ghost home would hand a
    run's write root the whole cognitive field — refused for every emanation kind alike.
    """
    resolved = Path(target).resolve()
    homes: list[tuple[str, Path]] = [("project home", Path(project_home).resolve())]
    if ghost_home is not None:
        homes.append(("ghost home", Path(ghost_home).resolve()))
    for label, home in homes:
        if resolved == home or home.is_relative_to(resolved):
            return f"a writable scope must not be or contain the {label}: {resolved}"
    return None


def scope_root(
        target: Path,
        project_home: Path,
        ghost_home: Path | None,
) -> tuple[str, Path]:
    """Which home contains this scope — ``ghost_home`` or ``project`` — and that home.

    The ghost home may live outside the project; a scope's line identity must be relative to the
    home it belongs to, or moving the home would mint new lines. The ghost home wins when both
    contain the target (the current layout nests it inside the project).
    """
    resolved = Path(target).resolve()
    if ghost_home is not None:
        home = Path(ghost_home).resolve()
        if resolved == home or resolved.is_relative_to(home):
            return "ghost_home", home
    return "project", Path(project_home).resolve()


def scope_key(target: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """The scope's identity string — relative to its home, POSIX form.

    A worktree outside the home keeps its relative position (``../foo``) for the same reason a
    copied project keeps its keys. Ghost-home scopes carry a ``ghost:`` prefix.
    """
    kind, root = scope_root(target, project_home, ghost_home)
    resolved = Path(target).resolve()
    if resolved.is_relative_to(root):
        key = resolved.relative_to(root).as_posix()
    else:
        key = Path(os.path.relpath(resolved, root)).as_posix()
    return key if kind == "project" else f"ghost:{key}"


def scope_metadata(
        target: Path,
        project_home: Path,
        ghost_home: Path | None = None,
) -> dict[str, str]:
    """What a line is about — the creation facts stored in ``BranchMeta.metadata``.

    ``workspace`` is the absolute address the run needs; ``scope_root``/``scope_key`` are the
    portable identity, so a moved ghost home or a copied project keeps the same line.
    """
    kind, _ = scope_root(target, project_home, ghost_home)
    return {
        "workspace": str(target),
        "scope_root": kind,
        "scope_key": scope_key(target, project_home, ghost_home),
    }


def scope_digest(target: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """A short stable tag of the relative scope path — what keeps same-named scopes apart."""
    return hashlib.sha1(scope_key(target, project_home, ghost_home).encode("utf-8")).hexdigest()[:8]


def slug(name: str, limit: int) -> str:
    cleaned = _UNSAFE.sub("-", name or "").strip("-._")
    return (cleaned or "scope")[:limit]


def branch_name(
        kind: str,
        target: Path,
        project_home: Path,
        ghost_home: Path | None = None,
) -> str:
    """The directory's line name — stable across runs and across host copies.

    Readable on purpose: the ego sees ``<kind>-<basename>-<hash>`` in the branch list, with the
    scope in the branch metadata. That list is the registry of directories a kind has history in.
    """
    digest = scope_digest(target, project_home, ghost_home)
    return f"{kind}-{slug(target.name, _BRANCH_STEM_LIMIT)}-{digest}"


def instance_name(target: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """The live instance's address half — also the label the ego reads in notices."""
    digest = scope_digest(target, project_home, ghost_home)
    return f"{slug(target.name, _INSTANCE_STEM_LIMIT)}-{digest[:4]}"


def scope_conflict(a: Path, b: Path) -> bool:
    """Two scopes conflict when one contains the other — writing both would step on toes."""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)
