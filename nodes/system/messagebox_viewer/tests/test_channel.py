import pytest

from fakes import FakeSurface, make_db
from ghoshell_messagebox_viewer.channel import build_messagebox_viewer_channel
from ghoshell_messagebox_viewer.graph import GraphModel
from ghoshell_messagebox_viewer.reader import ReadOnlyMessageBox


def _sample(tmp_path):
    db = tmp_path / "messagebox.db"
    make_db(db, {
        "accounts": [{"address": "ghost/moss", "description": "ghost"}, {"address": "emanation/work/design"}],
        "rooms": [
            {"address": "ghost/moss:inbox", "description": "inbox"},
            {"address": "ghost/moss:task-x", "description": "task room", "announcement": "hello"},
        ],
        "views": [
            {"account": "ghost/moss", "room": "ghost/moss:inbox"},
            {"account": "emanation/work/design", "room": "ghost/moss:task-x", "roles": ["worker"], "alias": "design"},
        ],
        "messages": [
            {"msg_id": "m1", "room": "ghost/moss:task-x", "sender": "ghost/moss", "body": "first", "created_at": 10.0},
        ],
    })
    return db


def _channel(tmp_path):
    db = _sample(tmp_path)
    surf = FakeSurface()
    graph = GraphModel()
    chan = build_messagebox_viewer_channel(
        ReadOnlyMessageBox(db), surface=surf, graph=graph, namespace="moss"
    )
    return chan, surf, graph


@pytest.mark.asyncio
async def test_channel_exposes_only_observation_verbs(tmp_path):
    chan, _, _ = _channel(tmp_path)
    async with chan.bootstrap() as runtime:
        assert runtime.get_command("show") is not None
        assert runtime.get_command("animation") is not None
        # read-only: no mutating verb is exposed here
        for forbidden in ("send", "write", "create", "set_status", "mark_read"):
            assert runtime.get_command(forbidden) is None


def test_notice_and_named_notices(tmp_path):
    chan, _, _ = _channel(tmp_path)
    notice = chan.viewer_notice()
    assert "accounts: 2" in notice and "rooms: 2" in notice
    assert "topic messagebox/moss" in notice
    assert "animation: on" in notice
    names = chan.viewer_named_notices()
    assert names["url"] == "http://127.0.0.1:0"
    assert names["animation"] == "on"
    assert "selected" not in names


@pytest.mark.asyncio
async def test_show_points_the_surface_and_updates_selected_notice(tmp_path):
    chan, surf, _ = _channel(tmp_path)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("show", kwargs={"room": "ghost/moss:task-x"})
        assert "showing room" in out
        room_frames = [f for f in surf.frames if f.get("type") == "room"]
        assert room_frames and room_frames[-1]["room"] == "ghost/moss:task-x"
        assert room_frames[-1]["messages"][0]["body"] == "first"
    assert "room: ghost/moss:task-x" in chan.viewer_named_notices()["selected"]


@pytest.mark.asyncio
async def test_animation_verb_toggles_and_broadcasts(tmp_path):
    chan, surf, _ = _channel(tmp_path)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("animation", kwargs={"on": False})
        assert "off" in out
        assert any(f.get("type") == "animation" and f["on"] is False for f in surf.frames)
        assert chan.viewer_named_notices()["animation"] == "off"


@pytest.mark.asyncio
async def test_human_actions_are_passive_and_update_notices(tmp_path):
    chan, surf, _ = _channel(tmp_path)
    await surf.on_action({"type": "user.action", "action": "select_room", "room": "ghost/moss:task-x"})
    assert any(f.get("type") == "room" for f in surf.frames)
    assert "room: ghost/moss:task-x" in chan.viewer_named_notices()["selected"]

    await surf.on_action({"type": "user.action", "action": "select_account", "account": "ghost/moss"})
    assert any(f.get("type") == "account" for f in surf.frames)
    assert "account: ghost/moss" in chan.viewer_named_notices()["selected"]

    await surf.on_action({"type": "user.action", "action": "load_history",
                          "room": "ghost/moss:task-x", "before_seq": 1, "limit": 10})
    assert any(f.get("type") == "history" for f in surf.frames)

    await surf.on_action({"type": "user.action", "action": "toggle_animation", "on": False})
    assert chan.viewer_named_notices()["animation"] == "off"


@pytest.mark.asyncio
async def test_ingest_event_broadcasts_and_feeds_activity_notice(tmp_path):
    chan, surf, _ = _channel(tmp_path)
    await chan.ingest_event({
        "msg_id": "m2", "seq": 2, "room": "ghost/moss:task-x",
        "sender": "emanation/work/design", "body": "reply text", "created_at": 20.0,
    })
    ev = [f for f in surf.frames if f.get("type") == "event"][-1]["event"]
    assert ev["sender"] == "emanation/work/design"
    assert ev["body_preview"] == "reply text"
    activity = chan.viewer_named_notices()["activity"]
    assert "emanation/work/design → ghost/moss:task-x" in activity
