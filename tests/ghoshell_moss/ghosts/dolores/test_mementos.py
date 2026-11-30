"""Dolores memento owner registry — names resolve under one home, owners are weakly held."""

from pathlib import Path

import pytest

from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager
from ghoshell_moss.memento import MementoReadonlyError


def test_get_creates_an_owner_only_when_asked(tmp_path: Path):
    mementos = DoloresMementoManager(tmp_path / ".memento")

    with pytest.raises(FileNotFoundError):
        mementos.get("ego")

    owner = mementos.get("ego", or_create=True)
    assert owner.owner == "ego"
    assert owner.root == tmp_path / ".memento" / "ego"


def test_the_same_owner_comes_back_while_it_is_held(tmp_path: Path):
    mementos = DoloresMementoManager(tmp_path / ".memento")

    first = mementos.memento("ego", or_create=True)
    assert mementos.memento("ego") is first


@pytest.mark.asyncio
async def test_get_upgrades_an_open_owner_to_writable(tmp_path: Path):
    mementos = DoloresMementoManager(tmp_path / ".memento")
    reader = mementos.get("ego", or_create=True)

    with pytest.raises(MementoReadonlyError):
        await reader.acreate_branch("main")

    writer = mementos.get("ego")
    async with writer:
        await writer.acreate_branch("main")
        assert writer.owner == "ego"
