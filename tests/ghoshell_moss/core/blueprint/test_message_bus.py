"""The address / room grammar — the identity rules of the message plane."""

from __future__ import annotations

import pytest

from ghoshell_moss.core.blueprint.message_bus import (
    Message,
    View,
    make_room_address,
    parse_room_address,
    validate_address,
    validate_role,
)


class TestAddress:
    @pytest.mark.parametrize(
        "value",
        [
            "ghost/moss",
            "emanation/worker-1",
            "agent/dsh/session-123",
            "human/thirdgerb",
            "node/screen/host-1",
            "worker-1",
        ],
    )
    def test_accepts_conventional_and_bare_addresses(self, value):
        assert validate_address(value) == value

    @pytest.mark.parametrize(
        "value",
        ["", "/x", "x/", "x//y", "x:y", "x/ y"],
    )
    def test_rejects_empty_segments_and_colons(self, value):
        with pytest.raises(ValueError):
            validate_address(value)

    def test_trims_outer_whitespace(self):
        assert validate_address("  ghost/moss  ") == "ghost/moss"


class TestRoomAddress:
    def test_round_trip(self):
        address = make_room_address("ghost/moss", "general")
        assert address == "ghost/moss:general"
        assert parse_room_address(address) == ("ghost/moss", "general")

    @pytest.mark.parametrize(
        "value",
        ["ghost/moss", "ghost/moss:General", "ghost/moss:a:b", "ghost/moss:"],
    )
    def test_requires_one_colon_and_a_slug_name(self, value):
        with pytest.raises(ValueError):
            parse_room_address(value)

    def test_room_name_is_not_derived_from_the_owner(self):
        # The owner's name may contain '/', the room name may not.
        with pytest.raises(ValueError):
            make_room_address("ghost/moss", "a/b")


class TestModels:
    def test_message_defaults_to_everyone(self):
        message = Message(room="ghost/moss:general", sender="ghost/moss", body="hi")
        assert message.audience == ()
        assert message.tags == ()
        assert message.seq == 0

    def test_message_canonicalises_the_room(self):
        message = Message(
            room=" ghost/moss:general ",
            sender=" ghost/moss ",
            body="hi",
        )
        assert message.room == "ghost/moss:general"
        assert message.sender == "ghost/moss"

    def test_view_rejects_unknown_notice_level(self):
        with pytest.raises(ValueError):
            View(account="ghost/moss", room="ghost/moss:general", notice_level="loud")

    @pytest.mark.parametrize("role", ["seat-3", "host", "reviewer", "phase:night"])
    def test_roles_are_tags_not_addresses(self, role):
        assert validate_role(role) == role
