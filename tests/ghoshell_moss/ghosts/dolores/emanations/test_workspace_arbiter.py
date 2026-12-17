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


def test_hierarchical_claims_allow_children_and_block_siblings_only(tmp_path: Path):
    arbiter = WorkspaceArbiter()
    field = tmp_path / "field"
    field.mkdir()
    parent = arbiter.claim("commune/a", field)
    child = arbiter.claim("commune/a-work-w1", field / "w1", parent="commune/a")
    # A sibling at the same level overlaps the existing work: refused.
    with pytest.raises(WorkspaceOccupiedError, match="commune/a-work-w1"):
        arbiter.claim("commune/a-work-w2", field / "w1" / "sub", parent="commune/a")
    # A child outside its parent's path or under a missing parent is wrong, not a conflict.
    with pytest.raises(ValueError):
        arbiter.claim("commune/a-work-w3", tmp_path / "other", parent="commune/a")
    with pytest.raises(ValueError):
        arbiter.claim("commune/a-work-w4", field / "x", parent="commune/missing")
    # A child claim on the parent's own path is refused (it would overwrite the parent claim).
    with pytest.raises(ValueError):
        arbiter.claim("commune/a-work-w6", field, parent="commune/a")
    assert arbiter.holder_of(field) == "commune/a"
    # A disjoint sibling is fine; the most specific claim answers holder_of.
    sibling = arbiter.claim("commune/a-work-w5", field / "w2", parent="commune/a")
    assert arbiter.holder_of(field / "w1") == "commune/a-work-w1"
    assert arbiter.holder_of(field / "w2") == "commune/a-work-w5"
    assert arbiter.holder_of(field) == "commune/a"
    # A root-level claim still conflicts with the root parent.
    with pytest.raises(WorkspaceOccupiedError, match="commune/a"):
        arbiter.claim("work/x", field / "w1")
    child.release()
    assert arbiter.holder_of(field / "w1") == "commune/a"
    parent.release()
    assert arbiter.holder_of(field) == "commune/a-work-w5"
    sibling.release()
    assert arbiter.claims() == []
