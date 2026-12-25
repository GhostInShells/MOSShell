"""Emanation session ledger + Ω archive titles."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from ghoshell_moss.ghosts.dolores.constants import NIRMANAKAYA_SESSION_SYMBOL
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationInfo
from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule
from ghoshell_moss.ghosts.dolores.emanation.session import DshEmanationSession
from ghoshell_moss.ghosts.dolores.emanation.sessions import EmanationSessionLedger, omega_title


class _Ctx:
    ghost_home = None


def test_omega_title_replaces_delta_and_appends_minute():
    title = f"{NIRMANAKAYA_SESSION_SYMBOL} commune/dolores-kernel"
    out = omega_title(title)
    assert out.startswith("Ω commune/dolores-kernel · ")
    assert omega_title(out) == out  # idempotent
    custom = omega_title("下棋助手")
    assert custom.startswith("Ω 下棋助手 · ")


def test_ledger_records_open_and_pending_until_archived(tmp_path):
    ledger = EmanationSessionLedger(tmp_path / "commune" / "sessions")
    ledger.record_open(session_id="s1", kind="commune", name="dolores-kernel",
                       title="Δ commune/dolores-kernel", cwd="/ws")
    ledger.record_open(session_id="s2", kind="commune", name="other",
                       title="Δ commune/other")
    assert [r["session_id"] for r in ledger.pending()] == ["s1", "s2"]
    ledger.mark_closed("s1")
    assert [r["session_id"] for r in ledger.pending()] == ["s1", "s2"]
    ledger.mark_archived("s1", omega="Ω commune/dolores-kernel · 26-12-25 21:30")
    pending = ledger.pending()
    assert [r["session_id"] for r in pending] == ["s2"]
    data = __import__("json").loads((tmp_path / "commune" / "sessions" / "s1.json").read_text())
    assert data["archived_at"] and data["omega_title"].startswith("Ω ")


class _Conn:
    def __init__(self, archived=()):
        self.renamed = []
        self.archived = []
        self.archived_ids = set(archived)

    async def archived_session_ids(self):
        return set(self.archived_ids)

    async def rename_session(self, sid, title):
        self.renamed.append((sid, title))

    async def archive_session(self, sid, *, stop=True):
        self.archived.append((sid, stop))
        self.archived_ids.add(sid)

    async def call(self, route, payload):
        self.archived.append((route, payload))
        return {}


@pytest.mark.asyncio
async def test_module_reconcile_renames_to_omega_and_archives_leftovers(tmp_path):
    ledger = EmanationSessionLedger(tmp_path / "sessions")
    ledger.record_open(session_id="left-1", kind="commune", name="dolores-kernel",
                       title="Δ commune/dolores-kernel")
    ledger.record_open(session_id="gone-2", kind="commune", name="old",
                       title="Δ commune/old")
    conn = _Conn(archived={"gone-2"})
    fake = SimpleNamespace(
        _session_ledger=ledger,
        _connection=conn,
        _meta=SimpleNamespace(kind=lambda: "commune"),
        _logger=logging.getLogger("test"),
    )
    reaped = await AbsEmanationModule._reconcile_sessions(fake)
    assert reaped == 1
    assert conn.renamed and conn.renamed[0][0] == "left-1"
    assert conn.renamed[0][1].startswith("Ω commune/dolores-kernel · ")
    assert ("left-1", True) in conn.archived
    assert ledger.pending() == []


@pytest.mark.asyncio
async def test_session_archive_renames_to_omega_and_updates_ledger(tmp_path):
    ledger = EmanationSessionLedger(tmp_path / "sessions")
    ledger.record_open(session_id="s1", kind="probe", name="alpha",
                       title="Δ probe/alpha")
    conn = _Conn()
    session = DshEmanationSession(
        conn,
        info=EmanationInfo(kind="probe", name="alpha"),
        ctx=SimpleNamespace(project_home=tmp_path, ghost_home=tmp_path),
        session_ledger=ledger,
    )
    session._session_id = "s1"
    session._token = "tok"
    session._pump = None
    await session.archive()
    assert conn.renamed == [("s1", omega_title(f"{NIRMANAKAYA_SESSION_SYMBOL} probe/alpha"))]
    assert any(isinstance(item[0], str) and item[0].endswith("/archive") for item in conn.archived)
    assert ledger.pending() == []
