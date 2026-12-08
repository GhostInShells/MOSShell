"""Staging and search — the drawers of a line.

Two promises are tested here:

- `stage` hands a file to the branch immediately; the next commit moves it into that commit's
  memento directory and appends the link to `MEMENTO.md` — and the link is written only after
  the file lands.
- `search` runs a regular expression over the trajectory's own notes (title + body), newest
  first; a bad pattern is refused, not silently treated as no match.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

import pytest

from ghoshell_moss.memento._fs_memento import FsMemento, new_local_memento

logger = logging.getLogger("test_stage_search")
logger.addHandler(logging.NullHandler())


@pytest.fixture
def memento(tmp_path: Path) -> Iterator[FsMemento]:
    owner = new_local_memento(tmp_path / "owner", owner="owner", logger=logger)
    with owner:
        yield owner


def test_stage_moves_the_file_into_the_next_commit(memento: FsMemento, tmp_path: Path):
    branch = memento.create_branch("main")
    source = tmp_path / "plan.md"
    source.write_text("hello", encoding="utf-8")

    row = branch.stage("plan", source)

    assert row.title == "plan"
    assert not source.exists()  # mv is the default
    assert [item.filename for item in branch.staged()] == ["plan.md"]

    ref = branch.commit(message="first")
    view = branch.get_commit(ref.seq)
    assert view is not None and view.memento is not None
    commit_dir = view.memento.parent
    assert (commit_dir / "plan.md").read_text(encoding="utf-8") == "hello"
    assert "- [plan](plan.md)" in view.memento.read_text(encoding="utf-8")
    assert branch.staged() == []


def test_stage_copy_leaves_the_source(memento: FsMemento, tmp_path: Path):
    branch = memento.create_branch("main")
    source = tmp_path / "note.md"
    source.write_text("keep me", encoding="utf-8")

    branch.stage("note", source, mv=False)

    assert source.read_text(encoding="utf-8") == "keep me"
    assert [item.filename for item in branch.staged()] == ["note.md"]


def test_stage_destination_cannot_escape_the_commit(memento: FsMemento, tmp_path: Path):
    branch = memento.create_branch("main")
    source = tmp_path / "x.md"
    source.write_text("x", encoding="utf-8")

    with pytest.raises(ValueError):
        branch.stage("x", source, to="../escape.md")


def test_stage_refuses_a_missing_source(memento: FsMemento, tmp_path: Path):
    branch = memento.create_branch("main")
    with pytest.raises(FileNotFoundError):
        branch.stage("x", tmp_path / "absent.md")


def test_search_matches_title_and_body_newest_first(memento: FsMemento):
    branch = memento.create_branch("main")
    branch.commit(message="alpha title\nbody mentions staging")
    branch.commit(message="beta title\nnothing here")

    hits = branch.search("staging")
    assert [hit.seq for hit in hits] == [1]
    assert "alpha title" in hits[0].message

    both = branch.search("title")
    assert [hit.seq for hit in both] == [2, 1]


def test_search_respects_the_limit(memento: FsMemento):
    branch = memento.create_branch("main")
    for index in range(3):
        branch.commit(message=f"hit {index}")
    assert len(branch.search("hit", limit=2)) == 2


def test_search_refuses_a_bad_regex(memento: FsMemento):
    branch = memento.create_branch("main")
    with pytest.raises(ValueError):
        branch.search("(")
