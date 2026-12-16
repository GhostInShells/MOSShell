"""The commit anchor addition and anchor coordinates — one standard across owners."""

from __future__ import annotations

from pathlib import Path

import pytest

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionRef
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager
from ghoshell_moss.ghosts.dolores.mementos.anchor import (
    CommitAnchor,
    format_anchor,
    parse_anchor,
)


def test_the_addition_roundtrips_the_ref_under_the_fixed_key():
    ref = DshSessionRef(session_id="s1", start_turn=2, end_turn=4, end_seq=42)
    metadata = {"task": "kept"}

    CommitAnchor(ref=ref).put(metadata)

    assert set(metadata) == {"task", "ref"}
    assert metadata["ref"] == ref.model_dump(mode="json", exclude_none=True)
    anchor = CommitAnchor.of(metadata)
    assert anchor is not None
    assert anchor.ref == ref
    point = anchor.session_anchor()
    assert (point.session_id, point.turn, point.seq) == ("s1", 4, 42)


def test_a_legacy_ref_without_end_seq_falls_back_to_its_end_turn():
    legacy = {"ref": {"session_id": "s1", "start_turn": 0, "end_turn": 3}}

    anchor = CommitAnchor.of(legacy)

    assert anchor is not None
    point = anchor.session_anchor()
    assert (point.session_id, point.turn, point.seq) == ("s1", 3, None)


def test_anchor_coordinates_name_owner_and_coord():
    assert format_anchor("explorer", "9-3") == "explorer/9-3"
    assert parse_anchor("explorer/9-3") == ("explorer", "9-3")
    assert parse_anchor("9-3") == (None, "9-3")
    for bad in ("", "a/b/c", "/1-1", "ego/"):
        with pytest.raises(ValueError):
            parse_anchor(bad)


@pytest.mark.asyncio
async def test_anchor_coordinates_resolve_across_owners(tmp_path: Path):
    mementos = DoloresMementoManager(tmp_path / ".memento")
    control = mementos.control("explorer", "main", or_create=True)
    async with control:
        await control.ensure_branch("main")
        async with mementos.control("ego", "main", or_create=True) as ego_control:
            await ego_control.ensure_branch("main")
            await ego_control.commit(
                "the ego's anchor",
                anchor=DshSessionRef(session_id="e1", start_turn=0, end_turn=1, end_seq=7),
            )
        await control.commit(
            "the explorer's anchor",
            anchor=DshSessionRef(session_id="x1", start_turn=0, end_turn=1, end_seq=8),
        )

        cross = await control.resolve_anchor("ego/1-1")
        own = await control.resolve_anchor("1-1")
        missing = await control.resolve_anchor("ego/9-9")

    assert cross is not None
    assert cross.coord == "1-1"
    assert own is not None
    assert own.coord == "1-1"
    assert missing is None
