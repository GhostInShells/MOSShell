"""MessageBoxGroup — the ghost/emanation address convention and its two channel shapes.

The message plane is tested in its own package; here the promise is narrower: one group fixes
the addresses, the ghost's channel manages rooms, and an emanation's channel is a member
surface without room management. The channels are pull-only; nothing here needs a live shell.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ghoshell_moss.caps import MessageBoxGroup
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore


def _bus(tmp_path: Path) -> LocalMessageBus:
    return LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"),
        default_account="ghost/moss",
    )


def test_the_address_convention_is_one_place():
    assert MessageBoxGroup.ghost_address("moss") == "ghost/moss"
    assert MessageBoxGroup.emanation_address("explorer", "memento") == "emanation/explorer/memento"


@pytest.mark.asyncio
async def test_the_ghost_channel_owns_rooms_and_the_emanation_channel_does_not(tmp_path: Path):
    bus = _bus(tmp_path)
    try:
        group = MessageBoxGroup.for_default(bus)

        ghost = group.ghost_channel()
        member = group.emanation_channel("explorer", "memento")

        assert ghost.name() == "messagebox"
        assert member.name() == "messagebox"
        assert group.box().address == "ghost/moss"
        assert group.box(MessageBoxGroup.emanation_address("explorer", "memento")).address == (
            "emanation/explorer/memento"
        )

        ghost_commands = set(ghost.build.own_commands())
        member_commands = set(member.build.own_commands())
        assert ghost_commands == {
            "views", "read", "send", "mark_read", "set_notice", "members",
            "room", "add", "remove",
        }
        assert member_commands == {
            "views", "read", "send", "mark_read", "set_notice", "members",
        }

        instruction = await ghost.build.get_instruction()
        assert "ghost/moss" in instruction
        member_instruction = await member.build.get_instruction()
        assert "emanation/explorer/memento" in member_instruction
    finally:
        bus.close()
