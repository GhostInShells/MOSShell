"""Mesh proxy groups — in-memory named sets of the cell network's accepted proxies."""

import logging

import pytest

from ghoshell_moss.matrix.networks.zenoh_mesh import ZenohCellNetwork


class _FakeProxy:
    def __init__(self, name: str) -> None:
        self._name = name

    def name(self) -> str:
        return self._name


class _FakeHub:
    def __init__(self, names: dict[str, str]) -> None:
        self._names = names
        self.dropped: list[str] = []

    def proxy(self, address: str) -> _FakeProxy:
        return _FakeProxy(self._names[address])

    def drop_proxy(self, address: str) -> bool:
        self.dropped.append(address)
        return True


class _FakeCell:
    def __init__(self, address: str) -> None:
        self.address = address
        self.providing = {"channel"}

    def is_local(self, env) -> bool:
        return True


def _network(hub: _FakeHub) -> ZenohCellNetwork:
    return ZenohCellNetwork(
        session=None,
        logger=logging.getLogger("test.proxy-groups"),
        keyspace=None,
        scope="test",
        hub=hub,
        env=None,
    )


async def _accept(network: ZenohCellNetwork, address: str) -> None:
    """Put a fake cell in the view and take the production accept path to build its proxy."""
    network._cache[address] = _FakeCell(address)
    await network.accept(address)


@pytest.mark.asyncio
async def test_channel_proxies_filters_by_group():
    a, b = "node/push/aaa", "node/push/bbb"
    net = _network(_FakeHub({a: "push_a", b: "push_b"}))
    await _accept(net, a)
    await _accept(net, b)

    net.add_to_proxy_group("g", "push_a")

    assert set(net.channel_proxies(group="g")) == {a}
    # A grouped proxy is claimed by the group and leaves the default (unclaimed) read.
    assert set(net.channel_proxies()) == {b}
    assert net.channel_proxies(group="missing") == {}

    net.remove_from_proxy_group("g", "push_a")
    assert set(net.channel_proxies(group="g")) == set()
    assert set(net.channel_proxies()) == {a, b}


@pytest.mark.asyncio
async def test_membership_survives_an_offline_proxy_and_drop_is_idempotent():
    a = "node/push/aaa"
    net = _network(_FakeHub({a: "push_a"}))

    # record membership before the proxy is accepted: convention over configuration
    net.create_proxy_group("g")
    net.add_to_proxy_group("g", "push_a", "push_a")
    assert net.channel_proxies(group="g") == {}

    await _accept(net, a)
    assert set(net.channel_proxies(group="g")) == {a}

    await net.reject(a)
    assert net.channel_proxies(group="g") == {}

    await _accept(net, a)
    assert set(net.channel_proxies(group="g")) == {a}

    net.drop_proxy_group("g")
    assert net.channel_proxies(group="g") == {}
    net.drop_proxy_group("g")  # idempotent


@pytest.mark.asyncio
async def test_remove_from_proxy_group_takes_names_out_idempotently():
    a, b = "node/push/aaa", "node/push/bbb"
    net = _network(_FakeHub({a: "push_a", b: "push_b"}))
    await _accept(net, a)
    await _accept(net, b)

    net.add_to_proxy_group("g", "push_a", "push_b")
    net.remove_from_proxy_group("g", "push_a", "push_a")

    assert set(net.channel_proxies(group="g")) == {b}
    # Unknown group / unknown name is a no-op — a missing group reads empty anyway.
    net.remove_from_proxy_group("missing", "push_a")
    net.remove_from_proxy_group("g", "not_a_member")
    assert set(net.channel_proxies(group="g")) == {b}
