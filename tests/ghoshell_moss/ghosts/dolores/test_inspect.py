"""ghost:inspect — one-shot self-inspection text from live runtime objects."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ghoshell_moss.core.blueprint.ghost_events import GhostContext
from ghoshell_moss.ghosts.dolores._runtime import Dolores


class _Env:
    pid = 73325

    def dump_runtime_scope(self):
        return {
            "MOSS_WORKSPACE": "/ws/.moss",
            "MOSS_PROJECT_DIR": "/ws",
            "MOSS_MODE_NAME": "default",
            "MOSS_GHOST_NAME": "moss",
            "MOSS_NETWORK": "local",
            "MOSS_NETWORK_SCOPE": "scope-1",
            "MOSS_PROJECT_ID": "proj-1",
        }


class _Ego:
    _ego_session_id = "ego-1"
    _state = SimpleNamespace(turn=7)
    _growth = 93_000
    _pending_compact = False
    _compact_hard = False
    _idle_pings = 2
    _last_compact_coord = "1-1211"
    _last_compact_kind = "manual"
    _session_commits = 1
    _session_compactions = 2

    def context_snapshot(self):
        return GhostContext(
            content="ctx", window=800_000, used=365_000, percent=45.6,
            cache_read=312_000, cache_write=12_000, output=2_100,
            compact_at=800_000, soon=False,
        )

    def _compact_warn_tokens(self):
        return 450_000

    def _compact_threshold(self):
        return 800_000


class _Memento:
    active_branch = "main"
    config = SimpleNamespace(warn_tokens=150_000, force_tokens=250_000)

    async def branch_stats(self):
        return 1213, "1-1213"


class _Launcher:
    def __init__(self):
        self._follow_sessions = {"ego-1": object()}

    async def list_sessions(self):
        summary = SimpleNamespace(
            sessionId="ego-1", running=True, cwd="/ws",
            projections=SimpleNamespace(values={
                "tokenUsage": {
                    "uncachedInputTokens": 614_217,
                    "outputTokens": 385_890,
                    "cacheReadTokens": 177_548_928,
                    "cacheWriteTokens": 0,
                }
            }),
        )
        other = SimpleNamespace(
            sessionId="agent-2", running=False, cwd="/ws",
            projections=SimpleNamespace(values={}),
        )
        return [summary, other]


@pytest.mark.asyncio
async def test_inspect_reports_environment_ego_and_dsh_kernel():
    fake = SimpleNamespace(
        _matrix=SimpleNamespace(env=_Env()),
        _ego=_Ego(),
        _memento_manager=_Memento(),
        dsh_launcher=_Launcher(),
    )
    text = await Dolores._inspect_text(fake)
    lines = text.splitlines()
    assert lines[0] == "== Environment Configuration =="
    assert "MOSS_GHOST_NAME moss" in text
    assert "SELF_PID     73325" in text
    assert "== Ego / Context ==" in text
    assert "session ego-1 · turn 7 · branch main" in text
    assert "memento commits 1213 (tip 1-1213)" in text
    assert "session commits 1 · compactions 2" in text
    assert "context 365k / 800k (46%)" in text
    assert "pending_compact no" in text
    assert "last compact 1-1211 (manual)" in text
    assert "== DSH Kernel ==" in text
    assert "sessions 2 known · 1 running" in text
    assert "this connection follows 1 session(s)" in text
    assert "ego session tokens 178.5M" in text
    assert "cache hit 99.7%" in text
