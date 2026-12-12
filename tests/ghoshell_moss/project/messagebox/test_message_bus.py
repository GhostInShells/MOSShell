"""LocalMessageBus — account handles, rooms, views and visibility."""

from __future__ import annotations

import pytest

from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

OWNER = "ghost/moss"
WORKER = "emanation/worker-1"
OTHER = "agent/dsh/session-1"


@pytest.fixture
def bus(tmp_path):
    store = SqliteMessageStore(tmp_path / "messagebox.db")
    instance = LocalMessageBus(store, default_account=OWNER)
    try:
        yield instance
    finally:
        instance.close()


class TestAccount:
    def test_default_account_comes_from_the_bus(self, bus):
        assert bus.account().address == OWNER

    def test_default_account_is_required(self, tmp_path):
        store = SqliteMessageStore(tmp_path / "messagebox.db")
        instance = LocalMessageBus(store)
        try:
            with pytest.raises(RuntimeError):
                instance.account()
        finally:
            instance.close()

    def test_accounts_are_get_or_create(self, bus):
        first = bus.account(WORKER)
        second = bus.account(WORKER)
        assert first.address == second.address
        assert first.description == ""


class TestRooms:
    def test_opening_a_room_creates_it_under_the_account(self, bus):
        room = bus.account().room("general")
        assert room.address == "ghost/moss:general"
        assert room.owner == OWNER
        assert room.name == "general"

    def test_room_at_requires_an_existing_room(self, bus):
        with pytest.raises(ValueError):
            bus.account().room_at("ghost/moss:nope")


class TestPosting:
    def test_owner_sends_and_member_reads(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        room.send("hello")

        worker = bus.account(WORKER)
        assert [m.body for m in worker.read(room.address)] == ["hello"]
        view = worker.view(room.address)
        assert view.cursor == 1
        assert view.unread == 0

    def test_audience_limits_members_but_not_the_owner(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        room.add(OTHER, roles=("audience",))

        worker = bus.account(WORKER)
        worker.send(room.address, "night action", audience=("seat-3",))

        other = bus.account(OTHER)
        assert other.read(room.address) == []
        assert [m.body for m in owner.read(room.address)] == ["night action"]

    def test_read_only_member_cannot_send(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(OTHER, roles=("audience",), can_send=False)
        other = bus.account(OTHER)
        with pytest.raises(PermissionError):
            other.send(room.address, "nope")

    def test_non_member_cannot_send(self, bus):
        owner = bus.account()
        room = owner.room("general")
        other = bus.account(OTHER)
        with pytest.raises(PermissionError):
            other.send(room.address, "nope")

    def test_management_is_owner_only(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER)
        worker = bus.account(WORKER)
        with pytest.raises(PermissionError):
            worker.room_at(room.address).add(OTHER)


class TestReadState:
    def test_read_advances_by_the_number_of_messages(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        room.send("one")
        room.send("two")

        worker = bus.account(WORKER)
        assert worker.view(room.address).unread == 2
        first = worker.read(room.address, limit=1)
        assert [m.body for m in first] == ["one"]
        view = worker.view(room.address)
        assert (view.cursor, view.unread) == (1, 1)

    def test_mark_read_clears_unread(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        room.send("one")
        room.send("two")

        worker = bus.account(WORKER)
        view = worker.mark_read(room.address)
        assert view.unread == 0
        assert view.cursor == 2


class TestUpdateCallbacks:
    def test_fires_for_a_visible_message(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("peer",))
        worker = bus.account(WORKER)
        received = []
        worker.on_update(received.append)

        room.send("hello")

        assert [m.body for m in received] == ["hello"]

    def test_does_not_wake_the_sender(self, bus):
        owner = bus.account()
        received = []
        owner.on_update(received.append)

        owner.room("general").send("hello")

        assert received == []

    def test_respects_audience_roles(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        room.add(OTHER, roles=("audience",))
        worker = bus.account(WORKER)
        other = bus.account(OTHER)
        worker_seen, other_seen = [], []
        worker.on_update(worker_seen.append)
        other.on_update(other_seen.append)

        room.send("night action", audience=("seat-3",))

        assert [m.body for m in worker_seen] == ["night action"]
        assert other_seen == []

    def test_unsubscribe_stops_callbacks(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER)
        worker = bus.account(WORKER)
        received = []
        unsubscribe = worker.on_update(received.append)

        unsubscribe()
        room.send("hello")

        assert received == []
