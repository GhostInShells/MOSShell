"""MindflowLog — the internal append-only jsonl record of signals and impulses."""

from __future__ import annotations

import asyncio
import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_moss.core.mindflow import BaseMindflow, MindflowLog
from ghoshell_moss.core.blueprint.mindflow import Priority, Signal


def _today() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d")


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_log_appends_signals_and_impulses_to_dated_files(tmp_path: Path):
    log = MindflowLog(tmp_path)
    log.start()
    try:
        log.signal(SimpleNamespace(
            id="s1", name="input", role="user", priority=Priority.INFO, strength=100,
            complete=True, issuer="", trace_id="t1", description="hello", messages=[],
            __state__="pending",
        ))
        log.impulse(SimpleNamespace(
            id="i1", source="input", role="user", priority=Priority.INFO, complete=True,
            mode="", description="hello", messages=[],
        ))
    finally:
        log.close()

    signals = _lines(tmp_path / f"{_today()}_signals.jsonl")
    impulses = _lines(tmp_path / f"{_today()}_impulses.jsonl")
    assert len(signals) == 1 and "at" in signals[0]
    assert signals[0]["id"] == "s1" and signals[0]["name"] == "input"
    assert signals[0]["description"] == "hello" and signals[0]["state"] == "pending"
    assert len(impulses) == 1
    assert impulses[0]["id"] == "i1" and impulses[0]["source"] == "input"


def test_start_prunes_files_beyond_the_retention_window(tmp_path: Path):
    today = datetime.date.today()
    old = tmp_path / f"{(today - datetime.timedelta(days=10)).isoformat()}_signals.jsonl"
    fresh = tmp_path / f"{(today - datetime.timedelta(days=2)).isoformat()}_signals.jsonl"
    other = tmp_path / "notes.jsonl"
    for p in (old, fresh, other):
        p.write_text("{}\n", encoding="utf-8")

    log = MindflowLog(tmp_path, retention_days=5)
    log.start()
    log.close()

    assert not old.exists(), "files older than the retention window are pruned at start"
    assert fresh.exists()
    assert other.exists(), "unrelated files are left alone"


@pytest.mark.asyncio
async def test_mindflow_writes_signals_and_impulses_when_given_a_log(tmp_path: Path):
    from ghoshell_moss.core.blueprint.mindflow import Impulse

    log = MindflowLog(tmp_path)
    mindflow = BaseMindflow(log=log)
    async with mindflow:
        mindflow.add_signal(Signal.new(name="test.signal", description="hello"))
        mindflow.add_impulse(Impulse(description="one impulse"))
        await asyncio.sleep(0.1)

    signals = _lines(tmp_path / f"{_today()}_signals.jsonl")
    impulses = _lines(tmp_path / f"{_today()}_impulses.jsonl")
    assert any(r["name"] == "test.signal" for r in signals)
    assert any(r["description"] == "one impulse" for r in impulses)
