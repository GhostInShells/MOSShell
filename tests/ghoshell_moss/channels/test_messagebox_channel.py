"""The message box channel — one account's read face, notices, and gated admin."""

from __future__ import annotations

import pytest

from ghoshell_moss.channels.messagebox_channel import (
    _notice_name,
    _render_named_notices,
    new_messagebox_channel,
)
from ghoshell_moss.core.blueprint.message_bus import View
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

OWNER = "ghost/moss"
PEER = "emanation/worker-1"
ROOM = "ghost/moss:general"


def _text(observe) -> str:
    """The text of a read/wait Observe result — one string per message, joined."""
    return "\n".join(message.to_content_string() for message in observe.messages)


@pytest.fixture
def bus(tmp_path):
    store = SqliteMessageStore(tmp_path / "messagebox.db")
    instance = LocalMessageBus(store, default_account=OWNER)
    try:
        yield instance
    finally:
        instance.close()


@pytest.mark.asyncio
async def test_the_channel_uid_is_the_account_address(bus):
    owner = bus.account()
    assert new_messagebox_channel(OWNER, box=owner).id() == OWNER
    assert new_messagebox_channel(box=owner).id() == OWNER


@pytest.mark.asyncio
async def test_the_command_face_is_the_read_face_and_the_admin_is_gated(bus):
    owner = bus.account()
    owner.room("general")
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        names = set(runtime.own_commands().keys())
        assert {
            "rooms", "read", "send", "mark_read", "notice", "archive", "unarchive",
            "perceive", "priority", "members",
        } <= names
        assert "views" not in names
        assert "set_notice" not in names

        # The management object channel is declared but closed until mounted.
        catalog = runtime.self_meta().named_notices["gated_children"]
        assert "admin (closed)" in catalog
        assert "admin" not in runtime.virtual_sub_channels()
        assert "mount_child" in names


@pytest.mark.asyncio
async def test_rooms_read_send_mark_read_and_members(bus):
    owner = bus.account()
    room = owner.room("general")
    room.add(PEER, roles=("peer",), alias="worker")
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        rooms = await runtime.execute_command("rooms")
        assert ROOM in rooms

        sent = await runtime.execute_command(
            "send", kwargs={"room": ROOM, "text__": "hello"}
        )
        assert "sent" in sent

        read = await runtime.execute_command("read", kwargs={"room": ROOM})
        assert "hello" in _text(read)

        members = await runtime.execute_command("members", kwargs={"room": ROOM})
        assert "worker" in members and PEER in members

        marked = await runtime.execute_command("mark_read", kwargs={"room": ROOM})
        assert "marked" in marked


@pytest.mark.asyncio
async def test_archive_and_unarchive_switch_the_notice_level(bus):
    owner = bus.account()
    owner.room("general")
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        archived = await runtime.execute_command("archive", kwargs={"room": ROOM})
        assert "archive" in archived
        assert owner.view(ROOM).notice_level == "archive"

        unarchived = await runtime.execute_command("unarchive", kwargs={"room": ROOM})
        assert "hint" in unarchived
        assert owner.view(ROOM).notice_level == "hint"


@pytest.mark.asyncio
async def test_notice_and_perceive_commands_move_both_axes(bus):
    owner = bus.account()
    room = owner.room("general")
    room.add(OWNER, roles=("owner",), alias="moss")
    room.add(PEER, roles=("peer",), alias="worker")
    room.send("noise")
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        silenced = await runtime.execute_command(
            "notice", kwargs={"room": ROOM, "level": "silent"}
        )
        assert "silent" in silenced
        assert owner.view(ROOM).notice_level == "silent"

        perceived = await runtime.execute_command(
            "perceive", kwargs={"room": ROOM, "mode": "mention"}
        )
        assert "perceive: mention" in perceived
        assert owner.view(ROOM).perceive == "mention"
        assert owner.view(ROOM).unread == 0

        refused = await runtime.execute_command(
            "perceive", kwargs={"room": ROOM, "mode": "bogus"}
        )
        assert refused.startswith("error:")


@pytest.mark.asyncio
async def test_priority_command_sets_the_room_projection_priority(bus):
    owner = bus.account()
    owner.room("general")
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        result = await runtime.execute_command(
            "priority", kwargs={"room": ROOM, "level": "notice"}
        )
        assert "priority: notice" in result
        assert owner.view(ROOM).priority == "notice"


@pytest.mark.asyncio
async def test_read_offset_backfills_and_room_detail_reads_the_room(bus):
    owner = bus.account()
    room = owner.room("general")
    room.set_description("the table")
    room.add(PEER, roles=("peer",), alias="worker")
    room.send("one")
    room.send("two")
    room.set_announcement("night two")
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        back = await runtime.execute_command(
            "read", kwargs={"room": ROOM, "offset": 0, "limit": 1}
        )
        assert "one" in _text(back) and "two" not in _text(back)
        assert owner.view(ROOM).cursor == 0

        detail = await runtime.execute_command(
            "read", kwargs={"room": ROOM, "room_detail": True}
        )
        assert "the table" in _text(detail)
        assert "night two" in _text(detail)
        assert "worker" in _text(detail)


@pytest.mark.asyncio
async def test_the_gated_admin_object_channel_manages_the_account(bus):
    owner = bus.account()
    owner.room("general")
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        mounted = await runtime.mount_child("admin")
        assert "mounted" in mounted
        admin = runtime.virtual_sub_channels()["admin"]
        async with admin.bootstrap() as admin_runtime:
            code = (
                "async def call(self):\n"
                "    room = self.room('managed')\n"
                "    room.add('emanation/worker-1', roles=('peer',), alias='worker')\n"
                "    room.set_description('made from admin')\n"
                "    return 'done'\n"
            )
            result = await admin_runtime.execute_command("call", kwargs={"text__": code})
        assert result == "done"

    assert owner.view("ghost/moss:managed") is not None
    assert owner.room_at("ghost/moss:managed").description == "made from admin"
    assert owner.view("ghost/moss:managed").notice_level == "hint"


@pytest.mark.asyncio
async def test_read_receipt_reports_the_post_read_state(bus):
    """The receipt itself carries the updated view — unread cleared / remaining, last stamp."""
    owner = bus.account()
    room = owner.room("general")
    room.add(PEER, roles=("peer",), alias="worker")
    peer = bus.account(PEER)
    peer.send(ROOM, "one")
    peer.send(ROOM, "two")
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        partial = await runtime.execute_command(
            "read", kwargs={"room": ROOM, "limit": 1}
        )
        assert "one" in _text(partial)
        assert "two" not in _text(partial)
        assert "unread 1/2" in _text(partial)
        assert "last " in _text(partial)

        rest = await runtime.execute_command("read", kwargs={"room": ROOM})
        assert "two" in _text(rest)
        assert "unread 0/2" in _text(rest)

        empty = await runtime.execute_command("read", kwargs={"room": ROOM})
        assert "nothing unread" in _text(empty)
        assert "unread 0/2" in _text(empty)


@pytest.mark.asyncio
async def test_read_decodes_moss_message_jsonl_into_moss_messages(bus):
    from ghoshell_moss.core.blueprint.message_bus import (
        MOSS_MESSAGE_TYPE,
        encode_moss_messages,
    )
    from ghoshell_moss.message import Message as MossMessage

    owner = bus.account()
    room = owner.room("general")
    room.send(
        encode_moss_messages([
            MossMessage.new(tag="events").with_content("<events>"),
            MossMessage.new(tag="command").with_content("hello"),
        ]),
        message_type=MOSS_MESSAGE_TYPE,
    )
    chan = new_messagebox_channel(OWNER, box=owner)

    async with chan.bootstrap() as runtime:
        result = await runtime.execute_command("read", kwargs={"room": ROOM})
        texts = [message.to_content_string() for message in result.messages]

    assert any(MOSS_MESSAGE_TYPE in text for text in texts)  # the header line
    assert "hello" in "\n".join(texts)
    assert len(result.messages) >= 3  # summary + header + the two decoded messages


class _CountingBox:
    """A MessageBox proxy that counts ``views()`` — the store read the notice cache must spare."""

    def __init__(self, inner):
        self._inner = inner
        self.view_reads = 0

    def __getattr__(self, item):
        return getattr(self._inner, item)

    def views(self):
        self.view_reads += 1
        return self._inner.views()


@pytest.mark.asyncio
async def test_the_notice_snapshot_is_refreshed_on_its_own_rhythm(bus):
    owner = bus.account()
    room = owner.room("general")
    room.add(PEER, roles=("peer",), alias="worker")
    counted = _CountingBox(owner)
    chan = new_messagebox_channel(OWNER, box=counted, notice_ttl=60.0)

    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        assert counted.view_reads == 1
        assert runtime.self_meta().named_notices["unread"] == "none"

        # A meta refresh with nothing changed reads the snapshot, not the store.
        await runtime.refresh_metas()
        assert counted.view_reads == 1

        # A message from another account invalidates the snapshot through the box update callback.
        bus.account(PEER).send(ROOM, "hello")
        await runtime.refresh_metas()
        assert counted.view_reads == 2
        assert "[ghost/moss:general]" in runtime.self_meta().named_notices["unread"]

        # The channel's own write invalidates too — the sender is not woken by its own message.
        sent = await runtime.execute_command("send", kwargs={"room": ROOM, "text__": "hi"})
        assert "sent" in sent
        await runtime.refresh_metas()
        assert counted.view_reads == 3


def _view(
    account: str,
    room: str,
    *,
    unread: int = 0,
    total: int = 3,
    level: str = "hint",
    mentioned: int = 0,
    last_at: float = 0.0,
) -> View:
    return View(
        account=account,
        room=room,
        unread=unread,
        total=total,
        notice_level=level,
        mentioned=mentioned,
        last_at=last_at,
    )


def test_two_tier_named_notices():
    views = [
        _view("ghost/moss", "ghost/moss:open", unread=2, last_at=100.0),
        _view("ghost/moss", "ghost/moss:read", unread=0),
        _view("ghost/moss", "ghost/moss:quiet", unread=5, level="archive", last_at=200.0),
    ]

    named = _render_named_notices(views, now=112.0)
    assert named["rooms"] == "3 rooms · 1 unread · 1 archived"
    assert "[ghost/moss:open] · 2 unread · 12s" in named["unread"]
    assert "quiet" not in named["unread"]

    # The hint index pairs each *unread* hint room with a short key; read rooms do not
    # take a named key, and archived rooms never do.
    assert named[_notice_name("ghost/moss:open")] == "ghost/moss:open"
    assert _notice_name("ghost/moss:read") not in named
    assert _notice_name("ghost/moss:quiet") not in named


def test_silent_tier_lists_mentions_without_a_named_key():
    views = [
        _view("ghost/moss", "ghost/moss:hint", unread=1, last_at=100.0),
        _view(
            "ghost/moss",
            "ghost/moss:quiet",
            unread=2,
            level="silent",
            mentioned=2,
            last_at=110.0,
        ),
    ]

    named = _render_named_notices(views, now=120.0)

    assert "1 silent" in named["rooms"]
    assert "[ghost/moss:quiet] · 2 unread · mentions 2 · silent · 10s" in named["unread"]
    assert _notice_name("ghost/moss:quiet") not in named
    assert named[_notice_name("ghost/moss:hint")] == "ghost/moss:hint"
