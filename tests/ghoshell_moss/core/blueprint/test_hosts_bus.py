"""Hosts bus — addressing, keyspace, wire format, and the NetworkHosts verbs."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from ghoshell_moss.core.blueprint.host import (
    HOST_ADDRESS_SEPARATOR,
    HostMessage,
    HostsKeyspace,
    HostTarget,
    NetworkHosts,
    decode_host_message,
)
from ghoshell_moss.core.blueprint.project import NetworkMetadata


# ── addressing ──


def test_host_target_round_trip():
    target = HostTarget.parse("proj-1|moss")
    assert target.project_id == "proj-1"
    assert target.host_name == "moss"
    assert str(target) == f"proj-1{HOST_ADDRESS_SEPARATOR}moss"


@pytest.mark.parametrize("bad", ["", "moss", "a|b|c", "|moss", "proj|"])
def test_host_target_rejects_malformed(bad):
    with pytest.raises(ValueError):
        HostTarget.parse(bad)


def test_keyspace_layout():
    keys = HostsKeyspace()
    target = HostTarget("proj", "moss")
    assert keys.alive_key(target) == "MOSS/hosts/proj/moss/alive"
    assert keys.inbox_key(target) == "MOSS/hosts/proj/moss/inbox"
    assert keys.target_from_key(keys.alive_key(target)) == target
    assert keys.target_from_key(keys.inbox_key(target)) == target
    assert keys.target_from_key("MOSS/hosts/proj/moss") is None


# ── wire format ──


def test_jsonl_message_round_trip():
    sender = HostTarget("a", "one")
    receiver = HostTarget("b", "two")
    sent = HostMessage(text="hello", sender=sender, receiver=receiver, ts=123.0)
    decoded = decode_host_message(sent.to_payload(), protocol="jsonl", receiver=receiver)
    assert decoded.text == "hello"
    assert decoded.sender == sender
    assert decoded.receiver == receiver
    assert decoded.ts == 123.0
    assert decoded.protocol == "jsonl"


def test_jsonl_decode_rejects_garbage():
    with pytest.raises(ValueError):
        decode_host_message(b"not json", protocol="jsonl")
    with pytest.raises(ValueError):
        decode_host_message(b'{"from": "a|b"}', protocol="jsonl")
    with pytest.raises(ValueError):
        decode_host_message(b"hi", protocol="carrier-pigeon")


def test_text_protocol_carries_raw_text():
    receiver = HostTarget("b", "two")
    decoded = decode_host_message("raw hello".encode("utf-8"), protocol="text", receiver=receiver)
    assert decoded.text == "raw hello"
    assert decoded.sender is None
    assert decoded.receiver == receiver


# ── NetworkHosts verbs against a fake zenoh session ──


class _FakeLiveliness:
    def __init__(self):
        self.tokens: list[str] = []
        self.keys: list[str] = []

    def declare_token(self, key):
        self.tokens.append(key)
        return SimpleNamespace(undeclare=lambda: self.tokens.remove(key))

    def get(self, wildcard):
        return [
            SimpleNamespace(ok=True, result=SimpleNamespace(key_expr=key))
            for key in self.keys
        ]


class _FakeSession:
    def __init__(self):
        self._liveliness = _FakeLiveliness()
        self.published: list[tuple[str, bytes]] = []
        self.subscribers: list[tuple[str, object]] = []
        self.closed = False

    def liveliness(self):
        return self._liveliness

    def put(self, key, payload, **kwargs):
        self.published.append((key, payload))

    def declare_subscriber(self, key, callback):
        self.subscribers.append((key, callback))
        return SimpleNamespace(undeclare=lambda: None)

    def close(self):
        self.closed = True


def _fake_env():
    return SimpleNamespace(
        project_id="proj", moss_meta=SimpleNamespace(name="moss"),
    )


def _fake_hosts(session):
    return NetworkHosts(
        env=_fake_env(),
        network=NetworkMetadata(name="local", driver="zenoh", scope="proj"),
        session=session,
    )


@pytest.mark.asyncio
async def test_send_publishes_jsonl_to_target_inbox():
    session = _FakeSession()
    hosts = _fake_hosts(session)
    hosts._started = True
    await hosts.send("other|peer", "hello")
    assert len(session.published) == 1
    key, payload = session.published[0]
    assert key == "MOSS/hosts/other/peer/inbox"
    data = json.loads(payload)
    assert data["from"] == "proj|moss"
    assert data["to"] == "other|peer"
    assert data["text"] == "hello"


@pytest.mark.asyncio
async def test_list_reads_liveness_tokens():
    session = _FakeSession()
    session.liveliness().keys = [
        "MOSS/hosts/proj/moss/alive",
        "MOSS/hosts/other/peer/alive",
    ]
    hosts = _fake_hosts(session)
    hosts._started = True
    targets = await hosts.list()
    assert targets == [
        HostTarget("other", "peer"),
        HostTarget("proj", "moss"),
    ]


@pytest.mark.asyncio
async def test_subscribe_receives_delivered_message():
    session = _FakeSession()
    hosts = _fake_hosts(session)
    hosts._started = True
    subscription = hosts.subscribe()
    assert session.subscribers[0][0] == "MOSS/hosts/proj/moss/inbox"
    _, callback = session.subscribers[0]

    sender = HostTarget("other", "peer")
    payload = HostMessage(
        text="ping", sender=sender, receiver=hosts.target, ts=1.0,
    ).to_payload()

    class _Sample:
        key_expr = "MOSS/hosts/proj/moss/inbox"
        payload = SimpleNamespace(to_bytes=lambda: payload)

    callback(_Sample())
    message = await asyncio.wait_for(subscription.__anext__(), timeout=1.0)
    assert message.text == "ping"
    assert message.sender == sender
    await subscription.close()


@pytest.mark.asyncio
async def test_start_declares_liveness_and_close_undeclares(monkeypatch):
    session = _FakeSession()
    import ghoshell_moss.matrix.networks.zenoh_network as zenoh_network

    monkeypatch.setattr(
        zenoh_network, "create_zenoh_session_from_metadata",
        lambda *args, **kwargs: session,
    )
    hosts = _fake_hosts(session)
    hosts._session = None
    await hosts.start()
    assert session.liveliness().tokens == ["MOSS/hosts/proj/moss/alive"]
    await hosts.close()
    assert session.liveliness().tokens == []
    assert session.closed is True
