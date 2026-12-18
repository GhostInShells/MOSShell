"""FeaturesRoutine — the default routine: warm stats for the ghost's features and due regressions.

On mount it starts a background scan (never blocking startup) and keeps refreshing a
one-line warm notice: workstreams by status, the active stage, and any regression set
whose ``next_due`` has arrived. When a regression set becomes due, one ``notify`` signal is
sent through the matrix (signature de-duplication + cooldown, same shape as
``JournalRoutine``). The routine only reads; updating ``next_due`` / ``last_run`` is the
job of whoever records the regression run (the run itself goes to memento, not to files).

Parameters are Routine-contract literal kwargs::

    FeaturesRoutine(interval=60.0, cooldown=1800.0, priority="info", features_dir="")
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.codex.features import (
    list_features,
    list_regressions,
    list_stages,
)
from ghoshell_moss.core.mindflow.notify_nucleus import new_notify_signal
from ghoshell_moss.ghosts.dolores.mindset.routine import Routine
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_container import IoCContainer

    from ghoshell_moss.core.blueprint.matrix import Matrix
    from ghoshell_moss.ghosts.dolores.mindset.ego_lifecycle import EgoLifecycle

__all__ = ["FeaturesRoutine"]

_logger = logging.getLogger("moss.routine.features")


class _Due(NamedTuple):
    scope: str
    due: date


def _priority_of(value: str) -> Priority:
    try:
        return Priority[value.strip().upper()]
    except KeyError:
        allowed = ", ".join(p.name.lower() for p in Priority)
        raise ValueError(f"priority must be one of: {allowed}") from None


def _as_date(value) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return date.fromisoformat(value.strip()[:10])
        except ValueError:
            return None
    return None


class FeaturesRoutine(Routine):
    """Warm features stats + a reminder when a regression set's ``next_due`` arrives."""

    def __init__(
            self,
            *,
            interval: float = 60.0,
            cooldown: float = 1800.0,
            priority: str = "info",
            features_dir: str = "",
    ) -> None:
        self._interval = max(0.01, float(interval))
        self._cooldown = max(0.0, float(cooldown))
        self._priority = _priority_of(priority)
        self._features_dir_override = features_dir.strip()
        self._features_dir: Path | None = None
        self._matrix: Matrix | None = None
        self._task: asyncio.Task[None] | None = None
        self._notice: str | None = None
        self._due: list[_Due] = []
        self._last_signature: tuple[tuple[str, str], ...] = ()
        self._last_sent_at: float | None = None

    # ── contract ──────────────────────────────────────────────────────────

    async def mount(self, ioc: IoCContainer, lifecycle: EgoLifecycle) -> None:
        from ghoshell_moss.core.blueprint.matrix import Matrix
        from ghoshell_moss.ghosts.dolores.context import DoloresContext

        self._matrix = ioc.force_fetch(Matrix)
        if self._features_dir_override:
            self._features_dir = Path(self._features_dir_override).expanduser()
        else:
            context = ioc.force_fetch(DoloresContext)
            self._features_dir = Path(context.ghost_home).expanduser() / ".features"
        self._notice = None
        self._due = []
        self._last_signature = ()
        self._last_sent_at = None
        # Startup must not wait on the disk: the first scan runs in the background task.
        self._task = asyncio.create_task(self._run(), name="routine:features")

    async def unmount(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._matrix = None
        self._features_dir = None
        self._notice = None
        self._due = []
        self._last_signature = ()
        self._last_sent_at = None

    def notice(self) -> str | None:
        return self._notice

    def description(self) -> str:
        return "features stats — workstreams, active stage, and due regression sets"

    # ── the loop ──────────────────────────────────────────────────────────

    async def _run(self) -> None:
        while True:
            try:
                await self._scan()
            except asyncio.CancelledError:
                raise
            except Exception:
                _logger.exception("features routine: scan failed")
            await asyncio.sleep(self._interval)

    async def _scan(self) -> None:
        matrix, features_dir = self._matrix, self._features_dir
        if matrix is None or features_dir is None:
            return
        if not features_dir.is_dir():
            self._notice = None
            self._due = []
            self._last_signature = ()
            return
        snapshot = await asyncio.to_thread(self._read, features_dir)
        if snapshot is None:
            return
        notice, errors, due = snapshot
        self._notice = notice + (f" · !{errors} parse error(s)" if errors else "")
        self._due = due
        if not due:
            self._last_signature = ()
            return
        signature = tuple((item.scope, item.due.isoformat()) for item in due)
        now = time.monotonic()
        changed = signature != self._last_signature
        cooled = self._last_sent_at is None or (now - self._last_sent_at) >= self._cooldown
        if not (changed or cooled):
            return
        if changed:
            self._last_signature = signature
        self._last_sent_at = now
        matrix.send_signal_to_ghost(self._signal(due))

    @staticmethod
    def _read(features_dir: Path) -> tuple[str, int, list[_Due]] | None:
        """Read the features tree (blocking, runs in a thread) → notice, parse errors, due."""
        try:
            workstreams, errors = list_features(features_dir, all_months=True)
            stages = list_stages(features_dir)
            regressions = list_regressions(features_dir)
        except Exception:
            _logger.exception("features routine: cannot read %s", features_dir)
            return None
        counts: dict[str, int] = {}
        for item in workstreams:
            status = str(item.get("status") or "?")
            counts[status] = counts.get(status, 0) + 1
        status_part = " ".join(f"{n} {status}" for status, n in sorted(counts.items())) or "none"
        active = next(
            (stage for stage in stages if str(stage.get("status", "")).lower() == "active"),
            None,
        )
        stage_name = active.get("_stage_dir") if active is not None else None
        stage_part = stage_name or "none"
        today = date.today()
        due: list[_Due] = []
        upcoming: list[str] = []
        for item in regressions:
            if str(item.get("status", "")).lower() != "active":
                continue
            scope = item.get("_regression_dir") or str(item.get("scope") or "?")
            due_date = _as_date(item.get("next_due"))
            if due_date is None:
                continue
            if due_date <= today:
                due.append(_Due(scope=scope, due=due_date))
            else:
                upcoming.append(f"{scope} {due_date.isoformat()}")
        if due:
            regression_part = "regression due: " + ", ".join(
                f"{item.scope} ({item.due.isoformat()})" for item in due
            )
        elif upcoming:
            regression_part = "regression next: " + ", ".join(upcoming)
        else:
            regression_part = "regressions: none due"
        notice = f"workstreams: {status_part} · stage: {stage_part} · {regression_part}"
        return notice, len(errors), due

    def _signal(self, due: list[_Due]):
        messages = [self._message(item) for item in due]
        summary = ", ".join(f"{item.scope} ({item.due.isoformat()})" for item in due)
        return new_notify_signal(
            *messages,
            priority=self._priority,
            description=f"features reminder: {len(due)} regression set(s) due — {summary}",
            hint=(
                "A regression set is due — run it with a fresh zero-context emanation, "
                "record the run in memento, and update last_run / next_due."
            ),
        )

    @staticmethod
    def _message(item: _Due) -> Message:
        return Message.new(
            tag="regression_due",
            attributes={"scope": item.scope, "next_due": item.due.isoformat()},
        ).with_content(
            f"Regression set `{item.scope}` is due since {item.due.isoformat()}. "
            "Run it with a fresh zero-context emanation, record the result in memento, "
            "and update last_run / next_due in its REGRESSION.md."
        )
