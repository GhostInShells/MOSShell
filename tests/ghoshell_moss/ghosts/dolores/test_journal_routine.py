"""JournalRoutine — the default routine: a notify reminder for open journal days."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore
from ghoshell_moss.ghosts.dolores.journal.contract import JournalConfig
from ghoshell_moss.ghosts.dolores.mindset import routine as routine_module
from ghoshell_moss.ghosts.dolores.mindset.routine import (
    DEFAULT_ROUTINE_SPECS,
    Routine,
    RoutinesConfig,
    RoutinesManager,
    build_routines_channel,
)
from ghoshell_moss.ghosts.dolores.mindset.routines.journal import JournalRoutine


class _FakeJournal:
    def __init__(self, statuses: dict[date, str | None], today: date, *, backfill_days: int = 3):
        self.statuses = dict(statuses)
        self._today = today
        self.config = JournalConfig(backfill_days=backfill_days)

    def today(self) -> date:
        return self._today

    async def status(self, at: date | None = None):
        day = at or self._today
        return SimpleNamespace(at=day, today=self.statuses.get(day), budgets=[], problems=[])


class _Matrix:
    def __init__(self) -> None:
        self.signals = []

    def send_signal_to_ghost(self, signal) -> None:
        self.signals.append(signal)


class _IoC:
    def __init__(self, journal, matrix) -> None:
        self._journal = journal
        self._matrix = matrix

    def force_fetch(self, contract):
        from ghoshell_moss.ghosts.dolores.journal.contract import DoloresJournal

        if contract is DoloresJournal:
            return self._journal
        if contract is Matrix:
            return self._matrix
        raise KeyError(contract)


class _Lifecycle:
    pass


TODAY = date(2026, 12, 16)


def _routine(**kwargs) -> JournalRoutine:
    kwargs.setdefault("interval", 60.0)
    kwargs.setdefault("cooldown", 1800.0)
    return JournalRoutine(**kwargs)


def _messages(signal) -> list:
    return list(signal.messages)


@pytest.mark.asyncio
async def test_initial_scan_reports_open_and_unestablished_days_in_the_backfill_window():
    journal = _FakeJournal(
        {TODAY: None, date(2026, 12, 15): "pending", date(2026, 12, 14): "closed",
         date(2026, 12, 13): "writing"},
        TODAY,
        backfill_days=2,
    )
    matrix = _Matrix()
    routine = _routine()

    await routine.mount(_IoC(journal, matrix), _Lifecycle())

    assert len(matrix.signals) == 1
    signal = matrix.signals[0]
    assert signal.name == "notify"
    assert signal.priority.name == "INFO"
    assert "journal reminder" in signal.description
    messages = _messages(signal)
    assert [m.meta.attributes["day"] for m in messages] == ["2026-12-15", "2026-12-16"]
    assert [m.meta.attributes["status"] for m in messages] == ["pending", "unestablished"]
    assert "2026-12-15" in messages[0].to_content_string()
    assert "pending" in messages[0].to_content_string()
    assert "write" in messages[0].to_content_string().lower()
    assert routine.notice() == "2026-12-15 pending, 2026-12-16 unestablished"
    assert "journal" in routine.description().lower()

    await routine.unmount()


@pytest.mark.asyncio
async def test_no_misses_means_no_signal_and_no_notice():
    journal = _FakeJournal(
        {TODAY: "closed", date(2026, 12, 15): "closed"}, TODAY, backfill_days=2,
    )
    matrix = _Matrix()
    routine = _routine()

    await routine.mount(_IoC(journal, matrix), _Lifecycle())

    assert matrix.signals == []
    assert routine.notice() is None
    await routine.unmount()


@pytest.mark.asyncio
async def test_today_is_being_lived_and_not_a_miss():
    for status in ("pending", "writing", "closed"):
        journal = _FakeJournal({TODAY: status}, TODAY, backfill_days=3)
        matrix = _Matrix()
        routine = _routine()

        await routine.mount(_IoC(journal, matrix), _Lifecycle())
        assert matrix.signals == []
        assert routine.notice() is None
        await routine.unmount()


@pytest.mark.asyncio
async def test_state_change_re_reminds_immediately_while_cooldown_blocks_unchanged_state():
    yesterday = TODAY - timedelta(days=1)
    journal = _FakeJournal({yesterday: "pending", TODAY: "closed"}, TODAY, backfill_days=1)
    matrix = _Matrix()
    routine = _routine(interval=0.01, cooldown=60.0)

    await routine.mount(_IoC(journal, matrix), _Lifecycle())
    assert len(matrix.signals) == 1

    # Same state during cooldown: no new signal.
    await asyncio.sleep(0.08)
    assert len(matrix.signals) == 1

    # The open past day closes — notice clears, no signal.
    journal.statuses[yesterday] = "closed"
    await asyncio.sleep(0.06)
    assert len(matrix.signals) == 1
    assert routine.notice() is None

    # A new miss is a state change: it rings immediately, inside the old cooldown.
    journal.statuses[yesterday] = "writing"
    for _ in range(100):
        if len(matrix.signals) >= 2:
            break
        await asyncio.sleep(0.01)
    assert len(matrix.signals) == 2
    assert routine.notice() == f"{yesterday.isoformat()} writing"

    await routine.unmount()


@pytest.mark.asyncio
async def test_unchanged_miss_re_reminds_after_the_cooldown():
    yesterday = TODAY - timedelta(days=1)
    journal = _FakeJournal({yesterday: "pending", TODAY: "closed"}, TODAY, backfill_days=1)
    matrix = _Matrix()
    routine = _routine(interval=0.01, cooldown=0.05)

    await routine.mount(_IoC(journal, matrix), _Lifecycle())
    for _ in range(200):
        if len(matrix.signals) >= 2:
            break
        await asyncio.sleep(0.01)

    assert len(matrix.signals) >= 2
    await routine.unmount()


@pytest.mark.asyncio
async def test_unmount_cancels_the_loop_and_clears_the_notice():
    yesterday = TODAY - timedelta(days=1)
    journal = _FakeJournal({yesterday: "pending", TODAY: "closed"}, TODAY, backfill_days=1)
    matrix = _Matrix()
    routine = _routine(interval=0.01, cooldown=0.0)

    await routine.mount(_IoC(journal, matrix), _Lifecycle())
    assert routine.notice() == f"{yesterday.isoformat()} pending"
    await routine.unmount()
    assert routine.notice() is None

    before = len(matrix.signals)
    journal.statuses[yesterday] = "closed"
    journal.statuses[yesterday] = "pending"
    await asyncio.sleep(0.05)
    assert len(matrix.signals) == before


def test_default_config_mounts_the_journal_routine_by_package_path():
    assert "ghoshell_moss.ghosts.dolores.mindset.routines.journal:JournalRoutine" in (
        DEFAULT_ROUTINE_SPECS
    )
    assert RoutinesConfig().defaults == list(DEFAULT_ROUTINE_SPECS)


class _FakeConfigStore:
    def __init__(self, config: RoutinesConfig) -> None:
        self._config = config
        self.reads = 0

    def get_or_create(self, conf_type):
        self.reads += 1
        return self._config


class _ConfigIoC:
    def __init__(self, store) -> None:
        self._store = store

    def get(self, contract):
        if contract is DoloresConfigStore:
            return self._store
        return None

    def force_fetch(self, contract):
        raise KeyError(contract)


@pytest.mark.asyncio
async def test_channel_startup_mounts_configured_defaults_once(monkeypatch):
    events: list[str] = []

    class Demo(Routine):
        async def mount(self, ioc, lifecycle) -> None:
            events.append("mount")

        async def unmount(self) -> None:
            events.append("unmount")

    monkeypatch.setattr(routine_module, "load_routine_class", lambda spec: Demo)
    store = _FakeConfigStore(RoutinesConfig(defaults=["fake:Demo()"]))
    ioc = _ConfigIoC(store)
    manager = RoutinesManager(ioc, object())  # type: ignore[arg-type]
    channel = build_routines_channel(manager)

    async with channel.bootstrap() as runtime:
        await runtime.refresh_metas()
        assert events == ["mount"]
        assert "Demo" in manager.routines

    # A second explicit call is idempotent: defaults mount once.
    receipt = await manager.start_defaults()
    assert receipt == ""
    assert events == ["mount"]
    await manager.close()
    assert events == ["mount", "unmount"]
