"""MessageBoxNucleus unit tests — knock-style pull reminder for one account.

Coverage:
- observe: hint+ unread builds a default-mode impulse with only room/unread per message
  (no prose body, no hint), archive/zero-unread ignored, priority from the view projection
- suppress drops the pending impulse, and the same unread state does not knock again;
  a new message changes the fingerprint and knocks
- attended clears the impulse, blocks a second knock for the same unread state, and
  starts the account-global numb window; a changed state knocks again once it ends
- lifecycle: on_update wakes the loop, the scan fires one impulse, dispose on exit
- meta: self-description + factory resolves the default message-box account
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from ghoshell_container import Container

from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.core.blueprint.message_bus import MessageBus, View
from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.mindflow.messagebox_nucleus import (
    MESSAGEBOX_TAG,
    NAME,
    MessageBoxNucleus,
    MessageBoxNucleusMeta,
)
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

OWNER = "ghost/moss"
PEER = "agent/peer"
ROOM = "ghost/moss:general"


def _view(
    room: str = ROOM,
    *,
    unread: int = 1,
    total: int | None = None,
    notice_level: str = "hint",
    priority: str = "background",
    last_at: float = 1.0,
) -> View:
    return View(
        account=OWNER,
        room=room,
        roles=("owner",),
        can_send=True,
        cursor=0,
        total=unread if total is None else total,
        unread=unread,
        notice_level=notice_level,
        priority=priority,
        last_at=last_at,
    )


class _FakeBox:
    def __init__(self, views: list[View] | None = None):
        self.address = OWNER
        self._views = list(views or [])
        self.listeners = []
        self.disposed = False

    def views(self) -> list[View]:
        return list(self._views)

    def set_views(self, views: list[View]) -> None:
        self._views = list(views)

    def on_update(self, callback):
        self.listeners.append(callback)

        def dispose() -> None:
            self.disposed = True
            if callback in self.listeners:
                self.listeners.remove(callback)

        return dispose

    def emit(self) -> None:
        for callback in list(self.listeners):
            callback(object())


def _collect(**kwargs) -> tuple[MessageBoxNucleus, list]:
    box = _FakeBox()
    nuc = MessageBoxNucleus(box, **kwargs)
    fired: list = []
    nuc.with_bus(lambda signal: None, fired.append)
    return nuc, fired


async def _wait_until(predicate, *, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met before timeout")


# ============================================================
# observe — what the knock says
# ============================================================

def test_observe_builds_background_pull_reminder():
    box = _FakeBox([_view(unread=2)])
    nuc = MessageBoxNucleus(box)
    fired: list = []
    nuc.with_bus(lambda signal: None, fired.append)

    impulse = nuc.observe(box.views())

    assert impulse is not None
    assert fired == [impulse]
    assert impulse.source == NAME
    assert impulse.priority == Priority.BACKGROUND
    assert impulse.mode == ""
    assert impulse.logos == ""
    assert impulse.thinking_effort == ""
    # Pull-awareness only: one messagebox container per room, address as `room`,
    # no prose body and no repeated hint.
    assert len(impulse.messages) == 1
    message = impulse.messages[0]
    assert message.meta.tag == MESSAGEBOX_TAG
    assert message.meta.attributes["room"] == ROOM
    assert message.meta.attributes["unread"] == "2"
    assert message.contents == []
    assert impulse.hint == ""
    assert ROOM in impulse.description and "2 unread" in impulse.description
    assert nuc.status() == "1 hint room(s), 2 unread"


def test_observe_ignores_archived_and_read_rooms():
    box = _FakeBox([
        _view("ghost/moss:archived-room", unread=3, notice_level="archive"),
        _view("ghost/moss:read-room", unread=0),
    ])
    nuc = MessageBoxNucleus(box)
    fired: list = []
    nuc.with_bus(lambda signal: None, fired.append)

    assert nuc.observe(box.views()) is None
    assert fired == []
    assert nuc.status() == ""
    assert nuc.peek() is None


def test_impulse_priority_comes_from_the_view_projection():
    box = _FakeBox([
        _view("ghost/moss:inbox", unread=1, last_at=10.0),
        _view("ghost/moss:alert", unread=2, last_at=5.0, priority="notice"),
    ])
    nuc = MessageBoxNucleus(box)
    fired: list = []
    nuc.with_bus(lambda signal: None, fired.append)

    impulse = nuc.observe(box.views())

    assert impulse is not None
    assert impulse.priority == Priority.NOTICE
    assert len(fired) == 1


def test_observe_collapses_multiple_rooms_into_one_impulse():
    box = _FakeBox([
        _view("ghost/moss:inbox", unread=1, last_at=10.0),
        _view("ghost/moss:team", unread=4, last_at=5.0),
    ])
    nuc = MessageBoxNucleus(box)
    nuc.with_bus(lambda signal: None, lambda impulse: None)

    impulse = nuc.observe(box.views())

    assert impulse is not None
    assert "5 unread" in impulse.description
    assert "2 room(s)" in impulse.description
    # newest room first — in the description and in the messages
    assert impulse.description.index("inbox") < impulse.description.index("team")
    assert [m.meta.attributes["room"] for m in impulse.messages] == [
        "ghost/moss:inbox", "ghost/moss:team",
    ]
    assert [m.meta.attributes["unread"] for m in impulse.messages] == ["1", "4"]


# ============================================================
# arbitration — knock semantics
# ============================================================

def test_suppress_drops_cache_and_same_state_does_not_knock_again():
    box = _FakeBox([_view(unread=1)])
    nuc, fired = _collect()

    first = nuc.observe(box.views())
    assert first is not None and len(fired) == 1

    nuc.suppress(first, first)
    assert nuc.peek() is None

    # The lost knock is not repeated by later scans for the same unread state.
    assert nuc.observe(box.views()) is None
    assert len(fired) == 1

    # A new message changes the fingerprint: knock again.
    box.set_views([_view(unread=2)])
    second = nuc.observe(box.views())
    assert second is not None
    assert second is not first
    assert len(fired) == 2


def test_attended_clears_and_same_state_does_not_knock_again():
    box = _FakeBox([_view(unread=1)])
    nuc, fired = _collect(numb_seconds=0)

    first = nuc.observe(box.views())
    assert first is not None
    nuc.attended(first)
    assert nuc.peek() is None

    # Same unread state: no second knock.
    assert nuc.observe(box.views()) is None
    assert len(fired) == 1

    # A new message changes the fingerprint: knock again.
    box.set_views([_view(unread=2)])
    second = nuc.observe(box.views())
    assert second is not None and len(fired) == 2


def test_attended_starts_the_account_global_numb_window(monkeypatch):
    import ghoshell_moss.core.mindflow.messagebox_nucleus as nucleus_module

    clock = [1000.0]
    monkeypatch.setattr(nucleus_module.time, "monotonic", lambda: clock[0])
    box = _FakeBox([_view(unread=1)])
    nuc, fired = _collect(numb_seconds=60.0)

    first = nuc.observe(box.views())
    assert first is not None
    nuc.attended(first)

    # A new message changes the state, but the account is numb: no knock.
    box.set_views([_view(unread=2)])
    assert nuc.observe(box.views()) is None
    assert len(fired) == 1

    # After the window: one knock summarizing the accumulated unread.
    clock[0] += 61.0
    second = nuc.observe(box.views())
    assert second is not None and len(fired) == 2
    assert "2 unread" in second.description


def test_numb_ends_early_when_the_unread_is_cleared(monkeypatch):
    import ghoshell_moss.core.mindflow.messagebox_nucleus as nucleus_module

    clock = [1000.0]
    monkeypatch.setattr(nucleus_module.time, "monotonic", lambda: clock[0])
    box = _FakeBox([_view(unread=1)])
    nuc, fired = _collect(numb_seconds=60.0)

    first = nuc.observe(box.views())
    assert first is not None
    nuc.attended(first)

    # The box is read (no hint unread): the cycle closes and the numb window ends.
    box.set_views([_view(unread=0, total=1)])
    assert nuc.observe(box.views()) is None
    box.set_views([_view(unread=1, total=2)])
    second = nuc.observe(box.views())
    assert second is not None and len(fired) == 2


def test_observed_state_does_not_replace_a_pending_impulse():
    box = _FakeBox([_view(unread=1)])
    nuc, fired = _collect()

    first = nuc.observe(box.views())
    box.set_views([_view(unread=2)])
    assert nuc.observe(box.views()) is None
    assert nuc.peek() is first
    assert len(fired) == 1


def test_clear_resets_state():
    box = _FakeBox([_view(unread=1)])
    nuc, fired = _collect()

    first = nuc.observe(box.views())
    nuc.attended(first)
    nuc.clear()
    assert nuc.peek() is None
    assert nuc.status() == ""

    again = nuc.observe(box.views())
    assert again is not None and len(fired) == 2


# ============================================================
# lifecycle with a real local bus
# ============================================================

@pytest.mark.asyncio
async def test_on_update_wakes_the_nucleus_and_it_fires_one_knock(tmp_path):
    store = SqliteMessageStore(tmp_path / "messagebox.db")
    bus = LocalMessageBus(store, default_account=OWNER)
    try:
        owner = bus.account(OWNER)
        owner.room("general").add(PEER, roles=("peer",))
        nuc = MessageBoxNucleus(owner, poll_interval=30.0)
        fired: list = []
        nuc.with_bus(lambda signal: None, fired.append)

        async with nuc:
            assert nuc.is_running()
            await asyncio.sleep(0.05)
            assert fired == []

            bus.account(PEER).send(ROOM, "hello")
            await _wait_until(lambda: len(fired) == 1)

            impulse = fired[0]
            assert impulse.priority == Priority.BACKGROUND
            assert ROOM in impulse.description
            assert "hello" not in impulse.description

            nuc.attended(impulse)
            assert nuc.peek() is None

        assert not nuc.is_running()
        assert nuc.peek() is None
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_boot_scans_existing_unread(tmp_path):
    store = SqliteMessageStore(tmp_path / "messagebox.db")
    bus = LocalMessageBus(store, default_account=OWNER)
    try:
        owner = bus.account(OWNER)
        owner.room("general").add(PEER, roles=("peer",))
        bus.account(PEER).send(ROOM, "already waiting")
        nuc = MessageBoxNucleus(owner, poll_interval=30.0)
        fired: list = []
        nuc.with_bus(lambda signal: None, fired.append)

        async with nuc:
            await _wait_until(lambda: len(fired) == 1)
            assert "1 unread" in fired[0].description
    finally:
        bus.close()


# ============================================================
# meta — openbox discovery
# ============================================================

def test_meta_name_and_description():
    meta = MessageBoxNucleusMeta()
    assert meta.name() == NAME
    assert "messagebox" in meta.description()
    assert list(meta.signals()) == []


def test_meta_factory_resolves_default_ghost_account(tmp_path):
    store = SqliteMessageStore(tmp_path / "messagebox.db")
    bus = LocalMessageBus(store, default_account=OWNER)
    try:
        container = Container()
        container.set(LoggerItf, logging.getLogger(__name__))
        container.set(MessageBus, bus)
        nuc = MessageBoxNucleusMeta().factory(container)
        assert isinstance(nuc, MessageBoxNucleus)
        assert nuc.identity == OWNER
    finally:
        bus.close()


def test_openbox_exports_messagebox_nucleus():
    from ghoshell_moss.matrix.openbox import nuclei

    assert "messagebox_nucleus" in nuclei.__all__
    assert isinstance(nuclei.messagebox_nucleus, MessageBoxNucleusMeta)
