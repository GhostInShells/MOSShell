"""Topic loopback: a stored message wakes an idle waiter through the callback."""

from __future__ import annotations

import asyncio

import pytest

from ghoshell_moss.core.topic.queue_based import QueueBasedTopicService
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore
from ghoshell_moss.project.messagebox.topic import TopicBridge

OWNER = "ghost/moss"
PEER = "emanation/worker-1"
ROOM = "ghost/moss:general"
TOPIC = "messagebox/test"


@pytest.mark.asyncio
async def test_topic_loopback_wakes_an_idle_waiter(tmp_path):
    service = QueueBasedTopicService(sender="hub")
    await service.start()
    store = SqliteMessageStore(tmp_path / "messagebox.db")
    owner_bus = LocalMessageBus(store, default_account=OWNER)
    peer_bus = LocalMessageBus(store, default_account=PEER)
    owner_bridge = TopicBridge(service, TOPIC, store, owner_bus.dispatch)
    peer_bridge = TopicBridge(service, TOPIC, store, peer_bus.dispatch)
    owner_bus.attach_publisher(owner_bridge.publish)
    peer_bus.attach_publisher(peer_bridge.publish)
    try:
        owner = owner_bus.account()
        room = owner.room("general")
        room.add(PEER, roles=("peer",))

        await owner_bridge.__aenter__()
        await peer_bridge.__aenter__()

        wake = asyncio.Event()
        received = []

        def _on_update(message):
            received.append(message)
            # The bridge dispatches from its consume task, on this loop.
            wake.set()

        peer = peer_bus.account()
        unsubscribe = peer.on_update(_on_update)
        try:
            room.send("hello")

            # The idle wait: no polling, only the callback's wake-up.
            await asyncio.wait_for(wake.wait(), timeout=2.0)

            assert [m.body for m in received] == ["hello"]
            assert [m.body for m in peer.read(room.address)] == ["hello"]
        finally:
            unsubscribe()
    finally:
        await peer_bridge.__aexit__(None, None, None)
        await owner_bridge.__aexit__(None, None, None)
        owner_bus.close()
        peer_bus.close()
        await service.close()


@pytest.mark.asyncio
async def test_topic_carries_a_messages_mentions(tmp_path):
    """Two separate stores: the wire itself has to carry mentions."""
    service = QueueBasedTopicService(sender="hub")
    await service.start()
    owner_store = SqliteMessageStore(tmp_path / "owner.db")
    peer_store = SqliteMessageStore(tmp_path / "peer.db")
    owner_bus = LocalMessageBus(owner_store, default_account=OWNER)
    peer_bus = LocalMessageBus(peer_store, default_account=PEER)
    owner_bridge = TopicBridge(service, TOPIC, owner_store, owner_bus.dispatch)
    peer_bridge = TopicBridge(service, TOPIC, peer_store, peer_bus.dispatch)
    owner_bus.attach_publisher(owner_bridge.publish)
    peer_bus.attach_publisher(peer_bridge.publish)
    try:
        owner = owner_bus.account()
        room = owner.room("general")
        room.add(PEER, roles=("peer",), alias="worker")
        # The peer process holds its own copy of the room.
        peer_store.ensure_account(PEER)
        peer_store.ensure_room(OWNER, "general")
        peer_store.add_view(PEER, ROOM, roles=("peer",), alias="worker")

        await owner_bridge.__aenter__()
        await peer_bridge.__aenter__()

        wake = asyncio.Event()
        received = []

        def _on_update(message):
            received.append(message)
            wake.set()

        peer = peer_bus.account()
        unsubscribe = peer.on_update(_on_update)
        try:
            room.send("ping", mentions=("worker",))
            await asyncio.wait_for(wake.wait(), timeout=2.0)
            assert received[0].mentions == ("worker",)
        finally:
            unsubscribe()
    finally:
        await peer_bridge.__aexit__(None, None, None)
        await owner_bridge.__aexit__(None, None, None)
        owner_bus.close()
        peer_bus.close()
        await service.close()
