import time

from ghoshell_messagebox_viewer.graph import GraphModel, account_kind, pulse_frame


def _snap():
    return {
        "exists": True,
        "path": "/tmp/messagebox.db",
        "accounts": [{"address": "ghost/moss", "description": "the ghost"}],
        "rooms": [{"address": "ghost/moss:inbox", "owner": "ghost/moss", "name": "inbox"}],
        "views": [{"account": "ghost/moss", "room": "ghost/moss:inbox", "roles": [], "alias": "", "total": 1, "unread": 0, "last_at": 0.0}],
        "recent": [{"msg_id": "m1", "seq": 1, "room": "ghost/moss:inbox", "sender": "ghost/moss", "body": "hi", "created_at": 10.0}],
        "max_seq": 1,
        "counts": {"accounts": 1, "rooms": 1, "views": 1, "messages": 1},
    }


def test_account_kind_classifies_addresses():
    assert account_kind("ghost/moss") == "ghost"
    assert account_kind("emanation/work/design") == "emanation"
    assert account_kind("work/design") == "work"
    assert account_kind("assistant/assistant") == "assistant"
    assert account_kind("something/else") == "other"


def test_pulse_frame_keeps_preview_not_full_body():
    frame = pulse_frame({"msg_id": "m", "seq": 4, "room": "r:1", "sender": "s", "body": "x" * 500})
    assert frame["body_preview"].endswith("…")
    assert len(frame["body_preview"]) == 121
    assert "body" not in frame


def test_load_snapshot_seeds_graph_and_events():
    g = GraphModel()
    g.load_snapshot(_snap())
    assert set(g.accounts) == {"ghost/moss"}
    assert g.accounts["ghost/moss"]["kind"] == "ghost"
    assert g.rooms["ghost/moss:inbox"]["kind"] == "inbox"
    assert g.message_count == 1 and g.max_seq == 1
    state = g.state(animation=True)
    assert state["counts"] == {"accounts": 1, "rooms": 1, "views": 1, "messages": 1}
    assert state["animation"] is True
    assert len(state["events"]) == 1


def test_ingest_event_grows_accounts_and_rooms_and_marks_active():
    g = GraphModel()
    g.load_snapshot(_snap())
    before = time.time()
    g.ingest_event({
        "msg_id": "m2", "seq": 2, "room": "ghost/moss:task-x",
        "sender": "emanation/work/design", "body": "hello task", "created_at": before,
    })
    assert "emanation/work/design" in g.accounts
    assert g.accounts["emanation/work/design"]["kind"] == "emanation"
    assert "ghost/moss:task-x" in g.rooms
    assert g.rooms["ghost/moss:task-x"]["owner"] == "ghost/moss"
    assert g.rooms["ghost/moss:task-x"]["kind"] == "room"
    assert g.is_active("ghost/moss:task-x", now=before) is True
    assert g.max_seq == 2 and g.message_count == 2
    assert g.state()["rooms"][1]["active"] is True


def test_event_ring_is_bounded():
    g = GraphModel(max_events=3)
    for i in range(6):
        g.ingest_event({"msg_id": f"m{i}", "seq": i + 1, "room": "r:1", "sender": "s", "body": "b"})
    assert [e["seq"] for e in g.events] == [4, 5, 6]


def test_recent_lines_read_like_a_ticker():
    g = GraphModel()
    g.load_snapshot(_snap())
    g.ingest_event({"msg_id": "m2", "seq": 2, "room": "ghost/moss:task-x", "sender": "emanation/work/design", "body": "hello"})
    lines = list(g.recent_lines())
    assert why_newest_last(lines)
    assert "emanation/work/design → ghost/moss:task-x: hello" in lines[-1]


def why_newest_last(lines):
    return len(lines) >= 2 and "hello" in lines[-1]
