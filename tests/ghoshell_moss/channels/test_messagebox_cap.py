"""The MessageBoxScript CAP — the manual, the two lifecycles, and the subclass contract.

The CAP must be usable without a channel context, so the tests drive it with an explicit bus
(the local path) and a fake Matrix (the process path). The manual is the CAP's product: it has
to name the two containers, the lifecycle, the account conventions and the notice tiers.
"""

from __future__ import annotations

import pytest

from ghoshell_moss.caps import MessageBoxScript
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore


class Smoke(MessageBoxScript):
    """A tiny script: a room, one seat, one message, the host's read."""

    def __init__(self, room: str = "smoke", seat: str = "emanation/explorer/seat"):
        super().__init__(room=room, seat=seat)
        self.room = room
        self.seat = seat

    async def run(self, matrix, box):
        room = box.room(self.room)
        room.add(self.seat, roles=["seat"])
        box.send(room.address, "hello", audience=["seat"])
        return box.read(room.address, limit=5)


def _bus(tmp_path):
    return LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss",
    )


def test_the_manual_names_the_two_containers_and_the_tiers():
    doc = MessageBoxScript.__doc__ or ""
    assert "run_in_matrix" in doc
    assert "run_in_project" in doc
    assert "Project provider" in doc
    assert "sqlite" in doc
    assert "state" in doc and "hint" in doc and "silent" in doc
    assert "audience" in doc
    assert "run(self, matrix, box)" in doc or "run(self, matrix, box)" in doc.replace(" ", "")


def test_the_address_convention_is_on_the_cap():
    assert MessageBoxScript.ghost_address("moss") == "ghost/moss"
    assert MessageBoxScript.emanation_address("explorer", "memento") == (
        "emanation/explorer/memento"
    )


@pytest.mark.asyncio
async def test_run_in_project_uses_a_given_bus_and_leaves_it_open(tmp_path):
    bus = _bus(tmp_path)
    try:
        result = await Smoke.run_in_project(bus=bus, room="table")

        assert result and "hello" in result[0].body
        # The caller owns the bus it supplied; the script must not close it.
        assert bus.account("ghost/moss").views()
    finally:
        bus.close()


class _FakeMatrix:
    def __init__(self, box, *, running: bool):
        self._box = box
        self._running = running
        self.entered = 0
        self.closed = 0
        self.identity: str | None = None

    def is_running(self) -> bool:
        return self._running

    def message_box(self, identity=None):
        self.identity = identity
        return self._box

    async def __aenter__(self):
        self.entered += 1
        self._running = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.closed += 1
        self._running = False


@pytest.mark.asyncio
async def test_run_in_matrix_uses_a_running_host_without_closing_it(tmp_path):
    bus = _bus(tmp_path)
    try:
        matrix = _FakeMatrix(bus.account(), running=True)
        result = await Smoke.run_in_matrix(matrix=matrix, room="table")

        assert result and "hello" in result[0].body
        assert matrix.entered == 0
        assert matrix.closed == 0
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_run_in_matrix_owns_the_lifecycle_when_nothing_is_running(tmp_path):
    bus = _bus(tmp_path)
    try:
        matrix = _FakeMatrix(bus.account(), running=False)
        result = await Smoke.run_in_matrix(matrix=matrix, identity="ghost/moss", room="table")

        assert result and "hello" in result[0].body
        assert matrix.identity == "ghost/moss"
        assert matrix.entered == 1
        assert matrix.closed == 1
    finally:
        bus.close()


def test_account_resolves_from_a_bus_you_already_hold(tmp_path):
    bus = _bus(tmp_path)
    try:
        box = MessageBoxScript.account(bus, "ghost/moss")
        assert box.address == "ghost/moss"
    finally:
        bus.close()
