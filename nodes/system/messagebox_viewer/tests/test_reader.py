import hashlib
from pathlib import Path

from fakes import make_db
from ghoshell_messagebox_viewer.reader import ReadOnlyMessageBox, preview


def _sample_db(path: Path) -> None:
    make_db(path, {
        "accounts": [
            {"address": "ghost/moss", "description": "the ghost"},
            {"address": "emanation/work/design", "description": "a work"},
        ],
        "rooms": [
            {"address": "ghost/moss:inbox", "description": "moss inbox"},
            {"address": "ghost/moss:task-x", "description": "task room", "announcement": "hello"},
        ],
        "views": [
            {"account": "ghost/moss", "room": "ghost/moss:inbox", "roles": []},
            {"account": "emanation/work/design", "room": "ghost/moss:task-x", "roles": ["worker"], "alias": "design"},
            {"account": "ghost/moss", "room": "ghost/moss:task-x", "roles": []},
        ],
        "messages": [
            {"msg_id": "m1", "room": "ghost/moss:task-x", "sender": "ghost/moss", "body": "first message " * 20, "created_at": 100.0},
            {"msg_id": "m2", "room": "ghost/moss:task-x", "sender": "emanation/work/design", "body": "design reply", "created_at": 200.0, "audience": ["worker"], "mentions": ["moss"]},
            {"msg_id": "m3", "room": "ghost/moss:inbox", "sender": "ghost/moss", "body": "inbox note", "created_at": 300.0},
        ],
    })


def test_preview_collapses_whitespace_and_truncates():
    assert preview("a   b\n c") == "a b c"
    long = "x" * 200
    assert preview(long).endswith("…") and len(preview(long)) == 121


def test_missing_db_is_empty_not_error(tmp_path):
    reader = ReadOnlyMessageBox(tmp_path / "nope.db")
    snap = reader.snapshot()
    assert snap["exists"] is False
    assert snap["accounts"] == [] and snap["rooms"] == [] and snap["recent"] == []
    assert reader.room_detail("ghost/moss:inbox")["messages"] == []
    assert reader.history("ghost/moss:inbox")["messages"] == []


def test_snapshot_reads_accounts_rooms_views_messages(tmp_path):
    db = tmp_path / "messagebox.db"
    _sample_db(db)
    reader = ReadOnlyMessageBox(db)
    snap = reader.snapshot()
    assert snap["exists"] is True
    assert {a["address"] for a in snap["accounts"]} == {"ghost/moss", "emanation/work/design"}
    assert {r["address"] for r in snap["rooms"]} == {"ghost/moss:inbox", "ghost/moss:task-x"}
    assert snap["counts"] == {"accounts": 2, "rooms": 2, "views": 3, "messages": 3}
    assert snap["max_seq"] == 3
    assert [e["seq"] for e in snap["recent"]] == [1, 2, 3]
    assert snap["recent"][1]["body_preview"] == "design reply"


def test_room_detail_members_and_history_paging(tmp_path):
    db = tmp_path / "messagebox.db"
    _sample_db(db)
    reader = ReadOnlyMessageBox(db)
    detail = reader.room_detail("ghost/moss:task-x", limit=1)
    assert detail["info"]["announcement"] == "hello"
    assert detail["total"] == 2
    assert len(detail["messages"]) == 1 and detail["messages"][0]["seq"] == 2
    assert detail["messages"][0]["body"] == "design reply"
    assert detail["messages"][0]["audience"] == ["worker"]
    assert detail["messages"][0]["mentions"] == ["moss"]
    assert {m["account"] for m in detail["members"]} == {"ghost/moss", "emanation/work/design"}

    older = reader.history("ghost/moss:task-x", before_seq=2, limit=10)
    assert [m["seq"] for m in older["messages"]] == [1]


def test_account_detail_marks_owned_rooms(tmp_path):
    db = tmp_path / "messagebox.db"
    _sample_db(db)
    reader = ReadOnlyMessageBox(db)
    detail = reader.account_detail("ghost/moss")
    owned = {v["room"] for v in detail["views"] if v["owned"]}
    assert owned == {"ghost/moss:inbox", "ghost/moss:task-x"}
    assert all("room_info" in v for v in detail["views"])


def test_messages_after_is_oldest_first(tmp_path):
    db = tmp_path / "messagebox.db"
    _sample_db(db)
    reader = ReadOnlyMessageBox(db)
    assert [m["seq"] for m in reader.messages_after(0)] == [1, 2, 3]
    assert [m["seq"] for m in reader.messages_after(1)] == [2, 3]


def test_reader_is_read_only_and_does_not_touch_the_file(tmp_path):
    db = tmp_path / "messagebox.db"
    _sample_db(db)
    before = hashlib.sha1(db.read_bytes()).hexdigest()
    stats_before = db.stat().st_size
    reader = ReadOnlyMessageBox(db)
    for _ in range(3):
        reader.snapshot()
        reader.room_detail("ghost/moss:task-x")
        reader.history("ghost/moss:task-x")
        reader.account_detail("ghost/moss")
        reader.messages_after(0)
    after = hashlib.sha1(db.read_bytes()).hexdigest()
    assert after == before
    assert db.stat().st_size == stats_before
    # An absent db is never created by a read.
    missing = tmp_path / "missing.db"
    ReadOnlyMessageBox(missing).snapshot()
    assert not missing.exists()
