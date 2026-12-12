"""The message box channel — pull surface and management variants."""

from __future__ import annotations

import pytest

from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel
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
async def test_owner_channel_has_management_and_pull(bus):
    owner = bus.account()
    room = owner.room("general")
    room.add(PEER, roles=("peer",))
    chan = new_messagebox_channel(owner, manage=True)

    async with chan.bootstrap() as runtime:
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

        created = await runtime.execute_command("room", kwargs={"name": "second"})
        assert "ghost/moss:second" in created

        added = await runtime.execute_command(
            "add",
            kwargs={"room": ROOM, "account": "human/tester", "roles": "audience"},
        )
        assert "human/tester" in added

        removed = await runtime.execute_command(
            "remove", kwargs={"room": ROOM, "account": "human/tester"}
        )
        assert "removed" in removed


@pytest.mark.asyncio
async def test_member_channel_is_pull_only(bus):
    owner = bus.account()
    room = owner.room("general")
    room.add(PEER, roles=("peer",))
    room.send("hello")

    peer = bus.account(PEER)
    chan = new_messagebox_channel(peer, manage=False, name="worker_inbox")
    async with chan.bootstrap() as runtime:
        assert runtime.get_command("room") is None

        read = await runtime.execute_command("read", kwargs={"room": ROOM})
        assert "hello" in read

        sent = await runtime.execute_command(
            "send", kwargs={"room": ROOM, "text__": "hi"}
        )
        assert "sent" in sent
