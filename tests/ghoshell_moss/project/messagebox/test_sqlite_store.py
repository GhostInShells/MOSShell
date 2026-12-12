"""SqliteMessageStore — the durable face of the message plane."""

from __future__ import annotations

import threading

import pytest

from ghoshell_moss.core.blueprint.message_bus import Message
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

OWNER = "ghost/moss"
ROOM = "ghost/moss:general"
MEMBER = "emanation/worker-1"
OTHER = "agent/dsh/session-1"


@pytest.fixture
def store(tmp_path):
    instance = SqliteMessageStore(tmp_path / "messagebox.db")
    try:
        yield instance
    finally:
        instance.close()


def _message(body: str, *, sender: str = OWNER, audience=(), msg_id: str | None = None) -> Message:
    kwargs = {
        "room": ROOM,
        "sender": sender,
        "body": body,
        "audience": tuple(audience),
    }
    if msg_id is not None:
        kwargs["msg_id"] = msg_id
    return Message(**kwargs)


class TestAccounts:
    def test_ensure_account_is_idempotent(self, store):
        first = store.ensure_account(OWNER, "the ghost")
        second = store.ensure_account(OWNER)
        assert second.created_at == first.created_at
        assert second.description == "the ghost"

    def test_get_account_returns_none_for_unknown(self, store):
        assert store.get_account("ghost/nobody") is None


class TestRooms:
    def test_owner_gets_an_owner_view(self, store):
        room = store.ensure_room(OWNER, "general")
        assert room.address == ROOM
        view = store.get_view(OWNER, ROOM)
        assert view.roles == ("owner",)
        assert view.notice_level == "state"
        assert view.can_send is True

    def test_ensure_room_is_idempotent(self, store):
        first = store.ensure_room(OWNER, "general")
        second = store.ensure_room(OWNER, "general")
        assert second.address == first.address
        assert len(store.room_views(ROOM)) == 1


class TestViews:
    def test_add_view_preserves_the_cursor(self, store):
        store.ensure_room(OWNER, "general")
        store.add_view(MEMBER, ROOM, roles=("seat-3",))
        stored = store.append(_message("one"))
        store.advance(MEMBER, ROOM, stored.seq, read=1)
        updated = store.add_view(MEMBER, ROOM, roles=("seat-4",))
        assert updated.cursor == stored.seq
        assert updated.roles == ("seat-4",)

    def test_remove_view_hides_the_room(self, store):
        store.ensure_room(OWNER, "general")
        store.add_view(MEMBER, ROOM)
        store.remove_view(MEMBER, ROOM)
        with pytest.raises(PermissionError):
            store.fetch(MEMBER, ROOM, 0, 10)


class TestMessages:
    def test_assigns_contiguous_sequence(self, store):
        store.ensure_room(OWNER, "general")
        first = store.append(_message("one"))
        second = store.append(_message("two"))
        assert (first.seq, second.seq) == (1, 2)

    def test_is_idempotent_on_msg_id(self, store):
        store.ensure_room(OWNER, "general")
        message = _message("one", msg_id="fixed-id")
        first = store.append(message)
        second = store.append(message)
        assert first.seq == second.seq
        assert len(store.fetch(OWNER, ROOM, 0, 10)) == 1

    def test_public_message_is_visible_to_every_view(self, store):
        store.ensure_room(OWNER, "general")
        store.add_view(MEMBER, ROOM, roles=("seat-3",))
        store.add_view(OTHER, ROOM, roles=("audience",))
        store.append(_message("hello"))
        assert [m.body for m in store.fetch(MEMBER, ROOM, 0, 10)] == ["hello"]
        assert [m.body for m in store.fetch(OTHER, ROOM, 0, 10)] == ["hello"]

    def test_audience_limits_the_view_but_not_the_owner(self, store):
        store.ensure_room(OWNER, "general")
        store.add_view(MEMBER, ROOM, roles=("seat-3",))
        store.add_view(OTHER, ROOM, roles=("audience",))
        store.append(_message("night action", audience=("seat-3",)))
        assert [m.body for m in store.fetch(MEMBER, ROOM, 0, 10)] == ["night action"]
        assert store.fetch(OTHER, ROOM, 0, 10) == []
        assert [m.body for m in store.fetch(OWNER, ROOM, 0, 10)] == ["night action"]

    def test_fetch_requires_a_view(self, store):
        store.ensure_room(OWNER, "general")
        with pytest.raises(PermissionError):
            store.fetch(OTHER, ROOM, 0, 10)


class TestReadState:
    def test_total_and_unread_are_incremental(self, store):
        store.ensure_room(OWNER, "general")
        store.add_view(MEMBER, ROOM, roles=("seat-3",))
        first = store.append(_message("one"))
        store.append(_message("two"))
        view = store.get_view(MEMBER, ROOM)
        assert (view.total, view.unread) == (2, 2)
        # The sender does not get unread for their own message.
        owner_view = store.get_view(OWNER, ROOM)
        assert (owner_view.total, owner_view.unread) == (2, 0)

        advanced = store.advance(MEMBER, ROOM, first.seq, read=1)
        assert advanced.cursor == first.seq
        assert advanced.unread == 1

        read = store.mark_read(MEMBER, ROOM)
        assert read.unread == 0
        assert read.cursor == 2

    def test_audience_message_does_not_bump_an_unrelated_view(self, store):
        store.ensure_room(OWNER, "general")
        store.add_view(MEMBER, ROOM, roles=("seat-3",))
        store.add_view(OTHER, ROOM, roles=("audience",))
        store.append(_message("night action", audience=("seat-3",)))
        assert store.get_view(MEMBER, ROOM).total == 1
        assert store.get_view(OTHER, ROOM).total == 0


class TestDurability:
    def test_messages_and_views_survive_a_new_instance(self, tmp_path):
        path = tmp_path / "messagebox.db"
        first = SqliteMessageStore(path)
        first.ensure_room(OWNER, "general")
        first.add_view(MEMBER, ROOM, roles=("seat-3",))
        stored = first.append(_message("one"))
        first.advance(MEMBER, ROOM, stored.seq, read=1)
        first.close()

        second = SqliteMessageStore(path)
        try:
            assert [m.body for m in second.fetch(MEMBER, ROOM, 0, 10)] == ["one"]
            assert second.get_view(MEMBER, ROOM).cursor == stored.seq
        finally:
            second.close()

    def test_two_instances_append_without_collision(self, tmp_path):
        path = tmp_path / "messagebox.db"
        first = SqliteMessageStore(path)
        second = SqliteMessageStore(path)
        try:
            first.ensure_room(OWNER, "general")
            barrier = threading.Barrier(2)

            def writer(store: SqliteMessageStore, prefix: str):
                barrier.wait()
                for index in range(10):
                    store.append(_message(f"{prefix}-{index}"))

            threads = [
                threading.Thread(target=writer, args=(first, "a")),
                threading.Thread(target=writer, args=(second, "b")),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            messages = first.fetch(OWNER, ROOM, 0, 100)
            assert len(messages) == 20
            assert len({m.seq for m in messages}) == 20
        finally:
            first.close()
            second.close()
