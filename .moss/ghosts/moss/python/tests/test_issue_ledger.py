"""The issue ledger keeps open / acknowledged / closed and posts receipts."""

from __future__ import annotations

from pathlib import Path

from DOLORES.message_box_scripts.issue_ledger import (
    IssueLedger,
    IssueLedgerCore,
    STATE_ACKNOWLEDGED,
    STATE_CLOSED,
    STATE_OPEN,
)

from ghoshell_moss.core.blueprint.message_bus import inbox_address
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore


def test_core_opens_and_moves_an_issue(tmp_path: Path) -> None:
    core = IssueLedgerCore(tmp_path / "ledger.json")

    receipt = core.apply(sender="ghost/moss", body="svg_works lacks a #stage note", seq=1)
    assert receipt is not None and "[issue #1] open" in receipt
    issue = core.issues()[0]
    assert issue["state"] == STATE_OPEN and issue["reporter"] == "ghost/moss"

    receipt = core.apply(sender="ghost/moss", body="ack #1", seq=2)
    assert receipt is not None and "acknowledged" in receipt
    assert core.issues()[0]["state"] == STATE_ACKNOWLEDGED

    receipt = core.apply(sender="ghost/moss", body="close #1", seq=3)
    assert receipt is not None and "closed" in receipt
    assert core.issues()[0]["state"] == STATE_CLOSED

    receipt = core.apply(sender="ghost/moss", body="reopen #1", seq=4)
    assert receipt is not None and "reopened" in receipt
    assert core.issues()[0]["state"] == STATE_OPEN

    # the ledger survives a reload
    assert IssueLedgerCore(tmp_path / "ledger.json").issues()[0]["state"] == STATE_OPEN


def test_core_ignores_own_messages_and_unknown_issues(tmp_path: Path) -> None:
    core = IssueLedgerCore(tmp_path / "ledger.json")
    assert core.apply(sender="agent/issues/moss", body="receipt") is None
    assert core.apply(sender="ghost/moss", body="") is None
    receipt = core.apply(sender="ghost/moss", body="close #9", seq=1)
    assert receipt is not None and "not found" in receipt
    assert core.issues() == []


def test_ledger_drains_the_inbox_and_posts_receipts(tmp_path: Path) -> None:
    bus = LocalMessageBus(SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss")
    ghost = bus.account("ghost/moss")
    issue_box = bus.account("agent/issues/moss")
    ledger = IssueLedger(ledger_path=tmp_path / "ledger.json")
    inbox = inbox_address(issue_box.address)
    ledger_room = ledger._prepare_rooms(issue_box, inbox, ghost="ghost/moss")

    ghost.send("agent/issues/moss", "摩擦点：svg_works 的 instruction 没说根节点是 #stage")
    core = IssueLedgerCore(tmp_path / "ledger.json")
    assert ledger.drain(issue_box, core, inbox, ledger_room) == 1
    assert core.issues()[0]["state"] == STATE_OPEN
    received = ghost.read(ledger_room, limit=10)
    assert "[issue #1] open" in received[-1].body

    ghost.send("agent/issues/moss", "close #1")
    assert ledger.drain(issue_box, core, inbox, ledger_room) == 1
    assert core.issues()[0]["state"] == STATE_CLOSED
    assert "closed" in ghost.read(ledger_room, limit=10)[-1].body

    # the ghost was added to the inbox so it can read what was reported
    assert ghost.view("agent/issues/moss") is not None
