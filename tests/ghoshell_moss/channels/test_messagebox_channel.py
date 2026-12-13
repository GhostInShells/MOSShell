"""The message box channel — pull surface and management variants."""

from __future__ import annotations

import pytest

from ghoshell_moss.channels.messagebox_channel import (
    _render_named_notices,
    _render_notice,
    new_messagebox_channel,
)
from ghoshell_moss.core.blueprint.message_bus import View
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

OWNER = "ghost/moss"
PEER = "emanation/worker-1"
ROOM = "ghost/moss:general"


@pytest.fixture
def bus(tmp_path):
    store = SqliteMessageStore(tmp_path / "messagebox.db")
    instance = LocalMessageBus(store, default_account=OWNER)
    try:
        yield instance
    finally:
        instance.close()


@pytest.mark.asyncio
async def test_the_channel_is_the_same_read_send_face_for_the_owner(bus):
    owner = bus.account()
    room = owner.room("general")
    room.add(PEER, roles=("peer",))
    chan = new_messagebox_channel(box=owner)

    async with chan.bootstrap() as runtime:
        # Group editing is the code API; the channel has no manager commands.
        assert runtime.get_command("room") is None
        assert runtime.get_command("add") is None
        assert runtime.get_command("remove") is None

        views = await runtime.execute_command("views")
        assert ROOM in views

        sent = await runtime.execute_command(
            "send", kwargs={"room": ROOM, "text__": "hello"}
        )
        assert "sent" in sent

        read = await runtime.execute_command("read", kwargs={"room": ROOM})
        assert "hello" in read

        members = await runtime.execute_command("members", kwargs={"room": ROOM})
        assert PEER in members


@pytest.mark.asyncio
async def test_the_channel_has_no_group_commands_for_a_member(bus):
    owner = bus.account()
    room = owner.room("general")
    room.add(PEER, roles=("peer",))
    room.send("hello")

    peer = bus.account(PEER)
    chan = new_messagebox_channel(box=peer, name="worker_inbox")
    async with chan.bootstrap() as runtime:
        assert runtime.get_command("room") is None
        assert runtime.get_command("add") is None
        assert runtime.get_command("remove") is None

        read = await runtime.execute_command("read", kwargs={"room": ROOM})
        assert "hello" in read

        sent = await runtime.execute_command(
            "send", kwargs={"room": ROOM, "text__": "hi"}
        )
        assert "sent" in sent


def _view(
    account: str,
    room: str,
    *,
    roles: tuple[str, ...] = (),
    unread: int = 0,
    total: int = 3,
    level: str = "hint",
) -> View:
    return View(
        account=account,
        room=room,
        roles=roles,
        unread=unread,
        total=total,
        notice_level=level,
    )


def test_three_tier_notice_rendering():
    views = [
        _view("ghost/moss", "ghost/moss:state-room", level="state"),
        _view("ghost/moss", "ghost/moss:hint-room", unread=2, level="hint"),
        _view("ghost/moss", "ghost/moss:silent-room", unread=5, level="silent"),
    ]

    notice = _render_notice("ghost/moss", views)
    assert "7 unread" in notice
    assert "hint-room" in notice
    assert "state-room" not in notice  # tier 1 lives in named notices
    assert "silent-room" not in notice  # tier 3 only contributes to the count

    named = _render_named_notices(views)
    assert named["ghost.moss-state-room"].startswith("0/3")
    assert named["ghost.moss-hint-room"] is None
    assert named["ghost.moss-silent-room"] is None


@pytest.mark.asyncio
async def test_notice_level_can_be_set_on_add_by_code_and_changed_by_the_channel(bus):
    owner = bus.account()
    owner.room("general")

    # Adding a member is the code API; changing your own notice is the channel's read face.
    view = owner.room_at(ROOM).add(PEER, roles=("peer",), notice_level="state")
    assert view.notice_level == "state"

    chan = new_messagebox_channel(box=owner)
    async with chan.bootstrap() as runtime:
        changed = await runtime.execute_command(
            "set_notice", kwargs={"room": ROOM, "level": "silent"}
        )
        assert "silent" in changed
        assert owner.view(ROOM).notice_level == "silent"
