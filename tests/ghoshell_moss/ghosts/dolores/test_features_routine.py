"""FeaturesRoutine — the default routine: features stats notice + due regression reminder."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.mindset.routine import (
    DEFAULT_ROUTINE_SPECS,
)
from ghoshell_moss.ghosts.dolores.mindset.routines.features import FeaturesRoutine


class _Matrix:
    def __init__(self) -> None:
        self.signals = []

    def send_signal_to_ghost(self, signal) -> None:
        self.signals.append(signal)


class _IoC:
    def __init__(self, home: Path, matrix: _Matrix) -> None:
        self._home = home
        self._matrix = matrix

    def force_fetch(self, contract):
        if contract is Matrix:
            return self._matrix
        if contract is DoloresContext:
            return SimpleNamespace(ghost_home=str(self._home))
        raise KeyError(contract)


class _Lifecycle:
    pass


def _features(home: Path) -> Path:
    fd = home / ".features"
    (fd / "workstreams" / "2026" / "12" / "demo").mkdir(parents=True)
    (fd / "workstreams" / "2026" / "12" / "demo" / "FEATURE.md").write_text(
        "---\ntitle: demo\nstatus: accepting\nupdated: " + date.today().isoformat() + "\n---\n\nbody\n",
        encoding="utf-8",
    )
    (fd / "stages" / "2026-12-demo").mkdir(parents=True)
    (fd / "stages" / "2026-12-demo" / "STAGE.md").write_text(
        "---\nstatus: active\nperiod: 2026-12 ~ 2026-12\n---\n\nstage\n", encoding="utf-8",
    )
    (fd / "regressions" / "existence").mkdir(parents=True)
    return fd


def _regression(fd: Path, *, status: str, next_due: date) -> Path:
    path = fd / "regressions" / "existence" / "REGRESSION.md"
    path.write_text(
        "---\n"
        "title: existence\n"
        "version: 1\n"
        f"status: {status}\n"
        f"next_due: {next_due.isoformat()}\n"
        "scope: existence\n"
        "---\n\nbody\n",
        encoding="utf-8",
    )
    return path


async def _wait_until(predicate, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met in time")


@pytest.mark.asyncio
async def test_notice_reports_workstreams_stage_and_next_regression_without_signal(
        tmp_path: Path,
):
    fd = _features(tmp_path)
    _regression(fd, status="active", next_due=date.today() + timedelta(days=7))
    matrix = _Matrix()
    routine = FeaturesRoutine(interval=60.0)

    await routine.mount(_IoC(tmp_path, matrix), _Lifecycle())
    await _wait_until(lambda: routine.notice() is not None)

    notice = routine.notice()
    assert "1 accepting" in notice
    assert "stage: 2026-12-demo" in notice
    assert "regression next: existence" in notice
    assert matrix.signals == []
    assert "features" in routine.description().lower()

    await routine.unmount()
    assert routine.notice() is None


@pytest.mark.asyncio
async def test_due_regression_notifies_once_then_again_when_due_changes(tmp_path: Path):
    fd = _features(tmp_path)
    today = date.today()
    path = _regression(fd, status="active", next_due=today)
    matrix = _Matrix()
    routine = FeaturesRoutine(interval=0.05, cooldown=100.0)

    await routine.mount(_IoC(tmp_path, matrix), _Lifecycle())
    await _wait_until(lambda: len(matrix.signals) >= 1)

    signal = matrix.signals[0]
    assert signal.name == "notify"
    assert "regression due" in routine.notice()
    messages = list(signal.messages)
    assert messages[0].meta.attributes["scope"] == "existence"
    assert messages[0].meta.attributes["next_due"] == today.isoformat()
    assert "regression" in signal.description.lower()

    # Same due state → cooldown/signature blocks a second reminder.
    await asyncio.sleep(0.2)
    assert len(matrix.signals) == 1

    # A new due date is a new signature → one fresh reminder.
    _regression(fd, status="active", next_due=today - timedelta(days=1))
    await _wait_until(lambda: len(matrix.signals) >= 2)
    assert len(matrix.signals) == 2

    await routine.unmount()


@pytest.mark.asyncio
async def test_missing_features_dir_is_silent(tmp_path: Path):
    matrix = _Matrix()
    routine = FeaturesRoutine(interval=0.05)

    await routine.mount(_IoC(tmp_path, matrix), _Lifecycle())
    await asyncio.sleep(0.15)

    assert routine.notice() is None
    assert matrix.signals == []
    await routine.unmount()


def test_features_routine_is_a_default_routine():
    assert (
        "ghoshell_moss.ghosts.dolores.mindset.routines.features:FeaturesRoutine"
        in DEFAULT_ROUTINE_SPECS
    )
