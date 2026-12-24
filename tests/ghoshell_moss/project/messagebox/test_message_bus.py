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

    def test_send_accepts_a_moss_message_and_encodes_it_as_jsonl(self, bus):
        from ghoshell_moss.core.blueprint.message_bus import MOSS_MESSAGE_TYPE, decode_moss_messages
        from ghoshell_moss.message import Message as MossMessage

        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER)
        rich = MossMessage.new(tag="hive").with_content("hello rich")
        sent = owner.send(room.address, rich)
        assert sent.message_type == MOSS_MESSAGE_TYPE

        worker = bus.account(WORKER)
        messages = worker.read(room.address)
        assert messages[0].message_type == MOSS_MESSAGE_TYPE
        decoded = decode_moss_messages(messages[0].body)
        assert len(decoded) == 1
        assert "hello rich" in decoded[0].to_content_string()
        # Room.send takes the same body shape.
        room.send([rich, MossMessage.new().with_content("second")])
        assert len(worker.read(room.address)) == 1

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

    def test_reading_own_messages_does_not_consume_other_senders_unread(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        worker = bus.account(WORKER)
        worker.room_at(room.address).send("mine")
        room.send("one")
        room.send("two")

        assert worker.view(room.address).unread == 2
        page = worker.read(room.address, limit=2)
        assert [m.body for m in page] == ["mine", "one"]
        view = worker.view(room.address)
        assert (view.cursor, view.unread) == (2, 1)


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


class TestInbox:
    def test_account_creation_creates_a_read_only_inbox(self, bus):
        owner = bus.account()
        view = owner.view(f"{OWNER}:inbox")
        assert view is not None
        assert view.can_send is False

    def test_a_bare_address_is_the_inbox_and_a_sender_view_is_created(self, bus):
        owner = bus.account()
        worker = bus.account(WORKER)
        sent = worker.send(OWNER, "hello")
        assert sent.room == f"{OWNER}:inbox"
        assert worker.view(f"{OWNER}:inbox") is not None
        assert [m.body for m in owner.read(OWNER)] == ["hello"]

    def test_the_owner_cannot_send_to_its_own_inbox(self, bus):
        owner = bus.account()
        with pytest.raises(PermissionError):
            owner.send(OWNER, "to myself")

    def test_the_owner_replies_to_the_sender_inbox(self, bus):
        owner = bus.account()
        worker = bus.account(WORKER)
        worker.send(OWNER, "question")
        owner.read(OWNER)
        owner.send(WORKER, "answer")
        assert [m.body for m in worker.read(WORKER)] == ["answer"]


class TestManagement:
    def test_alias_and_mentions(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("peer",), alias="worker")
        room.send("hi", mentions=("worker",))

        worker = bus.account(WORKER)
        assert worker.read(room.address)[0].mentions == ("worker",)
        assert worker.view(room.address).alias == "worker"
        with pytest.raises(ValueError):
            room.send("hi", mentions=("nobody",))

    def test_announcement_update_posts_a_system_message(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("peer",))
        room.set_announcement("night two begins")

        assert room.announcement == "night two begins"
        worker = bus.account(WORKER)
        message = worker.read(room.address)[-1]
        assert message.body == "night two begins"
        assert message.message_type == "system/announcement"

    def test_description_is_owner_written(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.set_description("strategy talk")
        assert room.description == "strategy talk"

        worker = bus.account(WORKER)
        with pytest.raises(PermissionError):
            worker.room_at(room.address).set_description("nope")

    def test_the_owners_own_view_cannot_be_removed(self, bus):
        owner = bus.account()
        room = owner.room("general")
        with pytest.raises(PermissionError):
            room.remove(OWNER)

    def test_read_offset_backfills_without_moving_the_cursor(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("peer",))
        room.send("one")
        room.send("two")

        worker = bus.account(WORKER)
        assert [m.body for m in worker.read(room.address, offset=0)] == ["one", "two"]
        assert worker.view(room.address).cursor == 0
        assert [m.body for m in worker.read(room.address)] == ["one", "two"]
        assert worker.view(room.address).cursor == 2


class TestViewProjection:
    def test_priority_defaults_to_background_and_can_be_set(self, bus):
        owner = bus.account()
        room = owner.room("general")
        assert owner.view(room.address).priority == "background"

        view = owner.set_priority(room.address, "notice")
        assert view.priority == "notice"
        assert view.notice_level == "hint"

    def test_set_notice_preserves_priority(self, bus):
        owner = bus.account()
        room = owner.room("general")
        owner.set_priority(room.address, "info")

        view = owner.set_notice(room.address, "archive")
        assert view.notice_level == "archive"
        assert view.priority == "info"

    def test_room_add_carries_priority_and_keeps_it_when_omitted(self, bus):
        owner = bus.account()
        room = owner.room("general")
        assert room.add(WORKER, priority="warning").priority == "warning"
        assert room.add(WORKER, roles=("peer",)).priority == "warning"

class TestPerceiveAndMentions:
    def test_mentions_are_always_counted_but_unread_follows_perceive(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",), alias="worker")
        worker = bus.account(WORKER)

        room.send("general chatter")
        view = worker.view(room.address)
        assert (view.unread, view.mentioned, view.total) == (1, 0, 1)

        room.send("hey", mentions=("worker",))
        view = worker.view(room.address)
        assert (view.unread, view.mentioned, view.total) == (2, 1, 2)

        worker.set_perceive(room.address, "mention")
        view = worker.view(room.address)
        assert (view.unread, view.mentioned) == (1, 1)

        room.send("more chatter")
        view = worker.view(room.address)
        assert (view.unread, view.mentioned, view.total) == (1, 1, 3)

        worker.read(room.address)
        view = worker.view(room.address)
        assert (view.unread, view.mentioned) == (0, 0)

    def test_switching_perceive_recomputes_unread_from_the_cursor(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",), alias="worker")
        room.send("chatter")
        worker = bus.account(WORKER)
        assert worker.view(room.address).unread == 1

        worker.set_perceive(room.address, "mention")
        assert worker.view(room.address).unread == 0

        worker.set_perceive(room.address, "all")
        assert worker.view(room.address).unread == 1

    def test_mention_perceive_requires_an_alias(self, bus):
        owner = bus.account()
        room = owner.room("general")
        with pytest.raises(ValueError):
            room.add(WORKER, roles=("seat-3",), perceive="mention")

    def test_system_announcement_does_not_raise_unread(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        worker = bus.account(WORKER)

        room.set_announcement("night two begins")

        view = worker.view(room.address)
        assert (view.unread, view.mentioned, view.total) == (0, 0, 1)


class TestWait:
    @pytest.mark.asyncio
    async def test_wait_returns_existing_unread_without_advancing_the_cursor(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        worker = bus.account(WORKER)

        room.send("hello")
        got = await worker.wait(room.address, timeout=1.0)

        assert got is not None and got.body == "hello"
        assert worker.view(room.address).unread == 1  # wait does not consume
        assert [m.body for m in worker.read(room.address)] == ["hello"]

    @pytest.mark.asyncio
    async def test_wait_wakes_on_a_new_message_from_another_thread(self, bus):
        import threading
        import time

        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        worker = bus.account(WORKER)

        def _later():
            time.sleep(0.05)
            room.send("from other thread")

        threading.Thread(target=_later, daemon=True).start()
        got = await worker.wait(room.address, timeout=2.0)

        assert got is not None and got.body == "from other thread"

    @pytest.mark.asyncio
    async def test_wait_times_out_with_none(self, bus):
        owner = bus.account()
        room = owner.room("general")
        room.add(WORKER, roles=("seat-3",))
        worker = bus.account(WORKER)

        assert await worker.wait(room.address, timeout=0.05) is None

    @pytest.mark.asyncio
    async def test_wait_without_view_raises_permission_error(self, bus):
        owner = bus.account()
        room = owner.room("general")
        worker = bus.account(WORKER)

        with pytest.raises(PermissionError):
            await worker.wait(room.address, timeout=0.05)

    @pytest.mark.asyncio
    async def test_wait_empty_room_means_own_inbox(self, bus):
        owner = bus.account()
        other = bus.account(WORKER)
        other.send(owner.address, "to your inbox")

        got = await owner.wait(timeout=1.0)

        assert got is not None and got.body == "to your inbox"

