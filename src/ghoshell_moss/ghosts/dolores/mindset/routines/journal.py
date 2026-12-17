"""JournalRoutine — the default routine: remind the ghost when a journal day is still open.

A scheduler-shaped Routine: on mount it does one scan immediately, then scans every
``interval`` seconds. A **miss** is an open day inside the journal's backfill window
(``JournalConfig.backfill_days``): a past day whose document is still ``pending`` /
``writing``, or today when no day document exists yet. Today's own open day is being
lived — it is not a miss until tomorrow; otherwise the routine would push the ghost to
close the day at its first minute. Closed days and days with no document in the past are
not misses.

When the miss signature changes, or the cooldown has elapsed since the last reminder, one
``notify`` signal is sent through the matrix — not a knock, not a messagebox message. Each
message carries the day and status and one short action sentence. ``notice()`` exposes the
current state as the routine's named notice (e.g. ``2026-12-16 pending``) — it is warm
state only and never replaces the signal (a notice produces no moment).

Mounted by default when ``ghost.routines`` starts, via ``RoutinesConfig.defaults``. The
default spec uses the package path
``ghoshell_moss.ghosts.dolores.mindset.routines.journal:JournalRoutine``; the home's
``DOLORES/routines/openbox.py`` re-exports it as a human-facing alias.

Parameters are Routine-contract literal kwargs::

    JournalRoutine(interval=60.0, cooldown=1800.0, priority="info")
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.mindflow.notify_nucleus import new_notify_signal
from ghoshell_moss.ghosts.dolores.journal.contract import JournalConfig
from ghoshell_moss.ghosts.dolores.mindset.routine import Routine
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_container import IoCContainer

    from ghoshell_moss.core.blueprint.matrix import Matrix
    from ghoshell_moss.ghosts.dolores.journal.contract import DoloresJournal
    from ghoshell_moss.ghosts.dolores.mindset.ego_lifecycle import EgoLifecycle

__all__ = ["JournalRoutine"]

_logger = logging.getLogger("moss.routine.journal")


class _Miss(NamedTuple):
    day: date
    status: str


def _priority_of(value: str) -> Priority:
    try:
        return Priority[value.strip().upper()]
    except KeyError:
        allowed = ", ".join(p.name.lower() for p in Priority)
        raise ValueError(f"priority must be one of: {allowed}") from None


def _journal_config(ioc: Any, journal: DoloresJournal) -> JournalConfig:
    """The journal's config — from the ghost's config store when bound, else the journal's own."""
    from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

    getter = getattr(ioc, "get", None)
    store = getter(DoloresConfigStore) if callable(getter) else None
    if store is not None:
        try:
            return store.get_or_create(JournalConfig())
        except Exception:
            _logger.exception("journal routine: could not read JournalConfig from the config store")
    config = getattr(journal, "config", None)
    if isinstance(config, JournalConfig):
        return config
    return JournalConfig()


class JournalRoutine(Routine):
    """Remind the ghost when a journal day in the backfill window is still open."""

    def __init__(
            self,
            *,
            interval: float = 60.0,
            cooldown: float = 1800.0,
            priority: str = "info",
    ) -> None:
        self._interval = max(0.01, float(interval))
        self._cooldown = max(0.0, float(cooldown))
        self._priority = _priority_of(priority)
        self._journal: DoloresJournal | None = None
        self._matrix: Matrix | None = None
        self._config: JournalConfig = JournalConfig()
        self._task: asyncio.Task[None] | None = None
        self._misses: list[_Miss] = []
        self._last_signature: tuple[tuple[str, str], ...] = ()
        self._last_sent_at: float | None = None

    # ── contract ──────────────────────────────────────────────────────────

    async def mount(self, ioc: IoCContainer, lifecycle: EgoLifecycle) -> None:
        from ghoshell_moss.core.blueprint.matrix import Matrix
        from ghoshell_moss.ghosts.dolores.journal.contract import DoloresJournal

        self._journal = ioc.force_fetch(DoloresJournal)
        self._matrix = ioc.force_fetch(Matrix)
        self._config = _journal_config(ioc, self._journal)
        self._misses = []
        self._last_signature = ()
        self._last_sent_at = None
        # 启动即查一次: the opening state and its first reminder are part of mounting.
        await self._scan()
        self._task = asyncio.create_task(self._run(), name="routine:journal")

    async def unmount(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._journal = None
        self._matrix = None
        self._misses = []
        self._last_signature = ()
        self._last_sent_at = None

    def notice(self) -> str | None:
        if not self._misses:
            return None
        return ", ".join(f"{miss.day.isoformat()} {miss.status}" for miss in self._misses)

    def description(self) -> str:
        return "journal reminder — open days in the backfill window"

    # ── the loop ──────────────────────────────────────────────────────────

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            try:
                await self._scan()
            except asyncio.CancelledError:
                raise
            except Exception:
                _logger.exception("journal routine: periodic scan failed")

    async def _scan(self) -> None:
        journal, matrix = self._journal, self._matrix
        if journal is None or matrix is None:
            return
        misses = await self._find_misses(journal)
        self._misses = misses
        if not misses:
            self._last_signature = ()
            return
        signature = tuple((miss.day.isoformat(), miss.status) for miss in misses)
        now = time.monotonic()
        changed = signature != self._last_signature
        cooled = self._last_sent_at is None or (now - self._last_sent_at) >= self._cooldown
        if not (changed or cooled):
            return
        if changed:
            self._last_signature = signature
        self._last_sent_at = now
        matrix.send_signal_to_ghost(self._signal(misses))

    async def _find_misses(self, journal: DoloresJournal) -> list[_Miss]:
        today = journal.today()
        backfill = max(0, int(getattr(self._config, "backfill_days", 0) or 0))
        misses: list[_Miss] = []
        # Oldest first: the window covers today and the `backfill_days` days before it.
        for delta in range(backfill, -1, -1):
            day = today - timedelta(days=delta)
            try:
                status = await journal.status(day)
            except Exception:
                _logger.exception("journal routine: cannot read journal status for %s", day)
                continue
            value = getattr(status, "today", None)
            if value is None:
                if delta == 0:
                    misses.append(_Miss(day, "unestablished"))
                continue
            if delta == 0:
                # Today's open day is being lived, not missed; it only becomes a miss once the
                # day is over (and still open inside the backfill window).
                continue
            if value != "closed":
                misses.append(_Miss(day, str(value)))
        return misses

    def _signal(self, misses: list[_Miss]):
        messages = [self._message(miss) for miss in misses]
        summary = ", ".join(f"{m.day.isoformat()} {m.status}" for m in misses)
        return new_notify_signal(
            *messages,
            priority=self._priority,
            description=f"journal reminder: {len(misses)} open day(s) — {summary}",
            hint="A journal day in the backfill window is still open — write and close it.",
        )

    @staticmethod
    def _message(miss: _Miss) -> Message:
        if miss.status == "unestablished":
            action = "Open today's journal document and write it; close the day when done."
        else:
            action = "Write and close this journal day before it leaves the backfill window."
        return Message.new(
            tag="journal_reminder",
            attributes={"day": miss.day.isoformat(), "status": miss.status},
        ).with_content(
            f"Journal day {miss.day.isoformat()} is {miss.status}. {action}"
        )
