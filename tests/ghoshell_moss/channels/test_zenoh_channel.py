"""The zenoh connector — string pub/query/live over the host session.

The tests pin the connector's contract: `pub`/`query`/`live` are strings; the instruction
carries the address + manifest + liveness convention; the builder resolves `zenoh.Session`
lazily from the IoC and returns None when there is no session (or no zenoh); the channel
uid is the session hash; blocking zenoh calls run off the event loop.
"""

from __future__ import annotations

import sys
import time

import pytest

zenoh = pytest.importorskip("zenoh")

from ghoshell_container import Container

from ghoshell_moss.channels.zenoh_channel import build_zenoh_channel, new_zenoh_channel


class FakeZBytes:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def to_bytes(self) -> bytes:
        return self._data


class FakeSample:
    def __init__(self, payload: FakeZBytes) -> None:
        self.payload = payload


class FakeReply:
    def __init__(self, *, ok: FakeSample | None = None, err: str | None = None) -> None:
        self.ok = ok
        self.err = err


class FakeHandler:
    """A zenoh Handler-like reply iterator: truthy even when empty, like the real one."""

    def __init__(self, items: list[object]) -> None:
        self._items = list(items)

    def __iter__(self):
        return iter(self._items)

    def __bool__(self) -> bool:
        return True


class FakeLiveliness:
    def __init__(self, owner: "FakeSession") -> None:
        self._owner = owner

    def get(self, key: str, *, timeout: float | None = None):
        self._owner.liveness_gets.append((key, timeout))
        if self._owner.delay:
            time.sleep(self._owner.delay)
        return FakeHandler(self._owner.liveness_tokens)


class FakeSession:
    def __init__(self) -> None:
        self.puts: list[tuple[str, object]] = []
        self.queries: list[tuple[str, object, float | None]] = []
        self.liveness_gets: list[tuple[str, float | None]] = []
        self.replies: list[FakeReply] = []
        self.liveness_tokens: list[object] = []
        self.delay: float = 0.0
        self._liveliness = FakeLiveliness(self)

    def put(self, key: str, payload: object, **kwargs) -> None:
        if self.delay:
            time.sleep(self.delay)
        self.puts.append((key, payload))

    def get(self, selector: str, *, payload: object = None, timeout: float | None = None, **kwargs):
        if self.delay:
            time.sleep(self.delay)
        self.queries.append((selector, payload, timeout))
        return list(self.replies)

    def liveliness(self) -> FakeLiveliness:
        return self._liveliness


def _container(session) -> Container:
    container = Container(name="test-zenoh")
    container.set(zenoh.Session, session)
    return container


def _channel(session):
    return build_zenoh_channel()(_container(session))


@pytest.mark.asyncio
async def test_the_channel_exposes_pub_query_live_and_the_convention():
    chan = _channel(FakeSession())
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()

    assert {command.name for command in meta.commands} == {"pub", "query", "live"}
    for command in meta.commands:
        assert "timeout" in command.interface
    text = meta.instruction
    assert "address" in text
    assert "manifest" in text
    assert "/manifest" in text
    assert "liveness" in text
    assert "live" in text
    assert "query" in text


@pytest.mark.asyncio
async def test_the_channel_uid_is_the_session_hash():
    session = FakeSession()
    chan = _channel(session)
    assert chan.id() == str(hash(session))


def test_the_builder_returns_none_without_a_session():
    factory = build_zenoh_channel()
    assert factory(Container(name="no-session")) is None


def test_the_builder_returns_none_on_import_error(monkeypatch):
    session = FakeSession()
    monkeypatch.setitem(sys.modules, "zenoh", None)
    assert build_zenoh_channel()(_container(session)) is None


@pytest.mark.asyncio
async def test_pub_puts_the_string_and_returns_the_receipt():
    session = FakeSession()
    async with _channel(session).bootstrap() as runtime:
        result = await runtime.execute_command(
            "pub", kwargs={"key": "svc/a", "text__": "hello"}
        )
    assert result == "published svc/a"
    assert session.puts == [("svc/a", "hello")]


@pytest.mark.asyncio
async def test_query_returns_reply_texts_and_error_lines():
    session = FakeSession()
    session.replies = [
        FakeReply(ok=FakeSample(FakeZBytes(b"one"))),
        FakeReply(ok=FakeSample(FakeZBytes(b"two"))),
        FakeReply(err="boom"),
    ]
    async with _channel(session).bootstrap() as runtime:
        result = await runtime.execute_command(
            "query", kwargs={"key": "svc/a/manifest", "text__": "ask"}
        )
    assert result == "one\ntwo\nerror: boom"
    assert session.queries == [("svc/a/manifest", "ask", None)]


@pytest.mark.asyncio
async def test_query_passes_the_timeout_to_zenoh():
    session = FakeSession()
    async with _channel(session).bootstrap() as runtime:
        await runtime.execute_command(
            "query", kwargs={"key": "svc/a/manifest", "timeout": 1.5}
        )
    assert session.queries == [("svc/a/manifest", "", 1.5)]


@pytest.mark.asyncio
async def test_live_reports_the_liveliness_tokens():
    session = FakeSession()
    session.liveness_tokens = [object()]
    async with _channel(session).bootstrap() as runtime:
        alive = await runtime.execute_command("live", kwargs={"key": "svc/a"})
        session.liveness_tokens = []
        dead = await runtime.execute_command("live", kwargs={"key": "svc/a"})
    assert alive is True
    assert dead is False
    assert [key for key, _ in session.liveness_gets] == ["svc/a", "svc/a"]


@pytest.mark.asyncio
async def test_commands_honor_the_timeout():
    session = FakeSession()
    session.delay = 0.05
    async with _channel(session).bootstrap() as runtime:
        timed_out_query = await runtime.execute_command(
            "query", kwargs={"key": "svc/a", "timeout": 0.01}
        )
        timed_out_pub = await runtime.execute_command(
            "pub", kwargs={"key": "svc/a", "text__": "x", "timeout": 0.01}
        )
        timed_out_live = await runtime.execute_command(
            "live", kwargs={"key": "svc/a", "timeout": 0.01}
        )
    assert "TimeoutError" in timed_out_query
    assert "TimeoutError" in timed_out_pub
    assert timed_out_live is False


@pytest.mark.asyncio
async def test_new_zenoh_channel_can_be_built_directly():
    session = FakeSession()
    chan = new_zenoh_channel(session)
    async with chan.bootstrap() as runtime:
        result = await runtime.execute_command(
            "pub", kwargs={"key": "svc/b", "text__": "direct"}
        )
    assert result == "published svc/b"
    assert session.puts == [("svc/b", "direct")]
