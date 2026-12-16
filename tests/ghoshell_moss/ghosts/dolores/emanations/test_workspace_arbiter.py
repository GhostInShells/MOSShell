"""Workspace arbitration — one writable path, one holder, overlap refused."""

from __future__ import annotations

from pathlib import Path

import pytest

from ghoshell_moss.ghosts.dolores.emanation.workspace import (
    WorkspaceArbiter,
    WorkspaceOccupiedError,
)


def test_a_claim_is_exclusive_and_released_on_exit(tmp_path: Path):
    arbiter = WorkspaceArbiter()
    workspace = tmp_path / "pkg"

    async def _run():
        async with arbiter.claim("work/a", workspace) as claim:
            assert claim.holder == "work/a"
            assert arbiter.holder_of(workspace) == "work/a"

    import asyncio

    asyncio.run(_run())
    assert arbiter.claims() == []
    assert arbiter.holder_of(workspace) is None


def test_overlapping_paths_conflict_in_both_directions(tmp_path: Path):
    arbiter = WorkspaceArbiter()
    arbiter.claim("work/a", tmp_path / "pkg")

    with pytest.raises(WorkspaceOccupiedError, match="workspace occupied by work/a"):
        arbiter.claim("work/b", tmp_path / "pkg")
    with pytest.raises(WorkspaceOccupiedError, match="workspace occupied by work/a"):
        arbiter.claim("work/b", tmp_path / "pkg" / "sub")
    with pytest.raises(WorkspaceOccupiedError, match="workspace occupied by work/a"):
        arbiter.claim("work/b", tmp_path)


def test_disjoint_paths_never_interact(tmp_path: Path):
    arbiter = WorkspaceArbiter()
    first = arbiter.claim("work/a", tmp_path / "one")
    second = arbiter.claim("work/b", tmp_path / "two")
    sibling = arbiter.claim("work/c", tmp_path / "one-extra")

    assert arbiter.holder_of(tmp_path / "one") == "work/a"
    assert arbiter.holder_of(tmp_path / "two") == "work/b"
    assert arbiter.holder_of(tmp_path / "one-extra") == "work/c"

    first.release()
    first.release()  # idempotent
    assert arbiter.holder_of(tmp_path / "one") is None
    second.release()
    sibling.release()


def test_release_holder_frees_every_path_of_a_dying_owner(tmp_path: Path):
    arbiter = WorkspaceArbiter()
    arbiter.claim("work/a", tmp_path / "one")
    arbiter.claim("work/a", tmp_path / "two")
    arbiter.claim("work/b", tmp_path / "three")

    assert arbiter.release_holder("work/a") == 2
    assert arbiter.claims() == [("work/b", Path(tmp_path / "three"))]


def test_an_empty_path_or_holder_is_refused(tmp_path: Path):
    arbiter = WorkspaceArbiter()
    with pytest.raises(ValueError):
        arbiter.claim("work/a", "")
    with pytest.raises(ValueError):
        arbiter.claim("", tmp_path)
