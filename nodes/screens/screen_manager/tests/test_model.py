import pytest


from ghoshell_screen_manager.model import (
    WATCH_ARENA,
    Awaiting,
    ScreenModel,
    compute_layout,
    grid_template,
)

def test_grid_layout_sizes():
    assert (compute_layout(1, "grid", "lr").cols, compute_layout(1, "grid", "lr").rows) == (1, 1)
    assert (compute_layout(2, "grid", "lr").cols, compute_layout(2, "grid", "lr").rows) == (2, 1)
    assert (compute_layout(2, "grid", "tb").cols, compute_layout(2, "grid", "tb").rows) == (1, 2)
    assert (compute_layout(3, "grid", "lr").cols, compute_layout(3, "grid", "lr").rows) == (3, 1)
    assert (compute_layout(4, "grid", "lr").cols, compute_layout(4, "grid", "lr").rows) == (2, 2)
    assert (compute_layout(6, "grid", "lr").cols, compute_layout(6, "grid", "lr").rows) == (3, 2)


def test_grid_cells_are_1x1_and_ordered():
    layout = compute_layout(6, "grid", "lr")
    assert [(c.r, c.c) for c in layout.cells] == [
        (1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3),
    ]


def test_stack_master_spans_the_strip():
    lr = compute_layout(3, "stack", "lr")
    assert (lr.cols, lr.rows) == (2, 2)
    assert (lr.cells[0].r, lr.cells[0].c, lr.cells[0].rs, lr.cells[0].cs) == (1, 1, 2, 1)
    assert (lr.cells[1].r, lr.cells[1].c) == (1, 2)
    assert (lr.cells[2].r, lr.cells[2].c) == (2, 2)

    tb = compute_layout(3, "stack", "tb")
    assert (tb.cols, tb.rows) == (2, 2)
    assert (tb.cells[0].r, tb.cells[0].c, tb.cells[0].rs, tb.cells[0].cs) == (1, 1, 1, 2)


def test_grid_template_master_axis_is_2_to_1():
    assert grid_template(compute_layout(3, "stack", "lr")) == ("2fr 1fr", "repeat(2, 1fr)")
    assert grid_template(compute_layout(3, "stack", "tb")) == ("repeat(2, 1fr)", "2fr 1fr")
    assert grid_template(compute_layout(4, "grid", "lr")) == ("repeat(2, 1fr)", "repeat(2, 1fr)")


def test_stack_rejects_a_single_item():
    with pytest.raises(ValueError):
        compute_layout(1, "stack", "lr")


def test_bad_family_and_dir_rejected():
    with pytest.raises(ValueError):
        compute_layout(3, "circle", "lr")
    with pytest.raises(ValueError):
        compute_layout(3, "grid", "up")


# -- pool / desktop / grouping -----------------------------------------


def test_open_lands_on_the_desktop_by_default():
    m = ScreenModel()
    item = m.open("http://a")
    assert m.desktop_items() == [item.id]
    assert m.group_of(item.id) == ""
    assert m.groups() == []


def test_open_into_a_group_creates_it():
    m = ScreenModel()
    item = m.open("http://a", group="code")
    assert m.group_items("code") == [item.id]
    assert m.desktop_items() == []


def test_open_assigns_a_monotonic_handle():
    m = ScreenModel()
    a = m.open("http://a")
    b = m.open("http://b")
    assert a.id != b.id
    # A destroyed handle never recycles onto a later item.
    m.destroy(a.id)
    c = m.open("http://c")
    assert c.id != a.id
    assert c.id != b.id


def test_arrange_pulls_items_off_the_desktop():
    m = ScreenModel()
    a = m.open("http://a").id
    b = m.open("http://b").id
    c = m.open("http://c").id
    m.arrange("code", [a, b], family="grid", dir="lr")
    assert m.group_items("code") == [a, b]
    assert m.desktop_items() == [c]
    assert m.arena() == "code"


def test_arrange_moves_an_item_out_of_another_group():
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    b = m.open("http://b", group="code").id
    m.arrange("media", [b], family="grid", dir="lr")
    assert m.group_items("code") == [a]
    assert m.group_items("media") == [b]
    assert m.group_of(b) == "media"


def test_arranging_away_the_last_item_deletes_the_group():
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    b = m.open("http://b", group="media").id
    m.arrange("media", [a, b], family="grid", dir="lr")
    assert "code" not in m.groups()


def test_arrange_rejects_unknown_and_duplicate_ids():
    m = ScreenModel()
    a = m.open("http://a").id
    with pytest.raises(ValueError):
        m.arrange("code", [a, "ghost"], family="grid", dir="lr")
    with pytest.raises(ValueError):
        m.arrange("code", [a, a], family="grid", dir="lr")


def test_dismiss_sends_an_item_back_to_the_desktop():
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    b = m.open("http://b", group="code").id
    m.dismiss(a)
    assert m.group_items("code") == [b]
    assert m.desktop_items() == [a]


def test_dismiss_last_item_deletes_the_group():
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    m.activate("code")
    m.dismiss(a)
    assert m.groups() == []
    assert m.arena() == ""  # fell back to the desktop


def test_destroy_removes_an_item_entirely():
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    m.destroy(a)
    assert m.items() == []
    assert m.groups() == []


def test_float_all_empties_the_active_group():
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    b = m.open("http://b", group="code").id
    m.activate("code")
    freed = m.float_all()
    assert sorted(freed) == [a, b]
    assert m.desktop_items() == [a, b]
    assert m.groups() == []
    assert m.arena() == ""


# -- layout is per-group -------------------------------------------------


def test_layout_is_per_group():
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    b = m.open("http://b", group="code").id
    c = m.open("http://c", group="media").id
    d = m.open("http://d", group="media").id

    m.activate("code")
    m.arrange("code", [a, b], family="stack", dir="tb")
    assert (m.family(), m.dir()) == ("stack", "tb")

    m.activate("media")
    assert (m.family(), m.dir()) == ("grid", "lr")
    m.arrange("media", [c, d], family="grid", dir="tb")
    assert (m.family(), m.dir()) == ("grid", "tb")

    m.activate("code")
    assert (m.family(), m.dir()) == ("stack", "tb")


def test_focus_is_a_view_and_picking_a_place_ends_it():
    """Focus is about *looking*, and choosing a place cancels it.

    The old per-group fullscreen failed both halves of this: a desktop item (no
    group) could not be shown at all, and clicking home while focused left you
    staring at the same item.
    """
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    b = m.open("http://b").id            # 未入组：只在桌面上

    m.set_focus(b, by="human")
    assert m.focus() == b                # 桌面的 item 一样能整屏
    assert m.view_by() == "human"        # 来源属于状态，不靠可能丢的消息

    m.activate("code", by="human")
    assert m.focus() is None             # 选一个新地方 = 撤销覆盖
    assert a in m.group_items("code")    # 而分组没有被这件事碰到


def test_group_layout_is_forgotten_with_its_group():
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    m.arrange("code", [a], family="grid", dir="tb")
    m.destroy(a)
    assert m.groups() == []
    b = m.open("http://b", group="code").id
    assert (m.family(), m.dir()) == ("grid", "lr")


def test_focus_clears_when_its_item_is_destroyed():
    """The item is gone — the view cannot keep pointing at nothing."""
    m = ScreenModel()
    a = m.open("http://a").id
    m.set_focus(a)
    assert m.focus() == a
    m.destroy(a)
    assert m.focus() is None


def test_focus_survives_a_membership_change_and_rejects_unknown_items():
    """Focus is about *looking*, so leaving a group must not clear it."""
    m = ScreenModel()
    a = m.open("http://a", group="code").id
    m.set_focus(a)
    m.dismiss(a)                       # 退回桌面
    assert m.focus() == a
    with pytest.raises(KeyError):
        m.set_focus("nope")


# -- adoption / tombstones ----------------------------------------------


def test_adopt_lands_on_the_desktop_with_its_service():
    m = ScreenModel()
    item = m.adopt("cell/a/webview", "http://x", label="Terminal")
    assert item is not None
    assert item.service == "cell/a/webview"
    assert m.desktop_items() == [item.id]


def test_adopt_is_idempotent_for_a_live_service():
    m = ScreenModel()
    m.adopt("cell/a/webview", "http://x", label="A")
    assert m.adopt("cell/a/webview", "http://x", label="A") is None


def test_destroyed_service_is_tombstoned_until_it_releases():
    m = ScreenModel()
    item = m.adopt("cell/a/webview", "http://x", label="A")
    m.destroy(item.id)
    # The service is still live, but the tombstone holds — no re-adoption.
    assert m.adopt("cell/a/webview", "http://x", label="A") is None
    # The service goes away, then returns: adoption resumes.
    m.release("cell/a/webview")
    assert m.adopt("cell/a/webview", "http://x", label="A") is not None


def test_dismiss_is_soft_and_keeps_the_service():
    m = ScreenModel()
    item = m.adopt("cell/a/webview", "http://x", label="A")
    m.arrange("code", [item.id], family="grid", dir="lr")
    m.dismiss(item.id)
    # Dismiss only moves the item off its group; the service stays attached,
    # so the item still exists on the desktop (and adoption sees it).
    assert m.get(item.id) is not None
    assert m.desktop_items() == [item.id]
    assert m.service_of(item.id) == "cell/a/webview"


def test_release_removes_the_adopted_item():
    m = ScreenModel()
    item = m.adopt("cell/a/webview", "http://x", label="A")
    m.release("cell/a/webview")
    assert m.get(item.id) is None


# -- navigate -----------------------------------------------------------


def test_navigate_repoints_a_hand_opened_item():
    m = ScreenModel()
    item = m.open("http://a")
    m.navigate(item.id, "http://b")
    assert m.get(item.id).url == "http://b"


def test_navigate_rejects_a_webview_item():
    m = ScreenModel()
    item = m.adopt("cell/a/webview", "http://x", label="A")
    with pytest.raises(ValueError):
        m.navigate(item.id, "http://y")


def test_navigate_rejects_an_unknown_item():
    m = ScreenModel()
    with pytest.raises(KeyError):
        m.navigate("ghost", "http://y")


# -- pool order ---------------------------------------------------------------


def test_a_new_item_lands_at_the_front_of_the_pool():
    m = ScreenModel()
    a = m.open("http://a").id
    b = m.open("http://b").id
    assert m.pool_order() == [b, a]


def test_raise_moves_items_to_the_front_and_the_rest_follow():
    m = ScreenModel()
    ids = [m.open(f"http://{k}").id for k in range(4)]
    assert m.pool_order() == [ids[3], ids[2], ids[1], ids[0]]
    assert m.raise_to_front([ids[0], ids[1]]) == [ids[0], ids[1], ids[3], ids[2]]


def test_raise_keeps_the_order_of_the_ids_it_names():
    m = ScreenModel()
    ids = [m.open(f"http://{k}").id for k in range(4)]
    assert m.raise_to_front([ids[1], ids[0]])[:2] == [ids[1], ids[0]]


def test_raise_is_idempotent():
    m = ScreenModel()
    ids = [m.open(f"http://{k}").id for k in range(3)]
    once = m.raise_to_front([ids[0]])
    assert m.raise_to_front([ids[0]]) == once


def test_raise_rejects_unknown_empty_and_duplicate_ids():
    m = ScreenModel()
    a = m.open("http://a").id
    with pytest.raises(ValueError):
        m.raise_to_front([])
    with pytest.raises(ValueError):
        m.raise_to_front([a, a])
    with pytest.raises(KeyError):
        m.raise_to_front(["ghost"])


def test_pool_order_drops_items_that_left_the_pool():
    m = ScreenModel()
    a = m.open("http://a").id
    b = m.open("http://b").id
    m.destroy(a)
    assert m.pool_order() == [b]


def test_raise_does_not_care_about_groups():
    """Order is about distance from the eye, not about where an item is arranged."""
    m = ScreenModel()
    a = m.open("http://a").id
    b = m.open("http://b").id
    m.arrange("code", [a], family="grid", dir="lr")
    assert m.raise_to_front([a]) == [a, b]
    assert m.group_items("code") == [a]


# ---- pip：主人铺满整块，角落卡浮在一角 -------------------------------------

def test_pip_master_is_full_stage():
    layout = compute_layout(2, "pip", "br")
    assert (layout.family, layout.dir) == ("pip", "br")
    master = layout.cells[0]
    assert (master.r, master.c, master.rs, master.cs) == (1, 1, layout.rows, layout.cols)


def test_pip_corner_moves_with_dir():
    br = compute_layout(2, "pip", "br").cells[1]
    bl = compute_layout(2, "pip", "bl").cells[1]
    tr = compute_layout(2, "pip", "tr").cells[1]
    tl = compute_layout(2, "pip", "tl").cells[1]
    # 角不对：br 贴右下，tl 贴左上，bl/tr 各占另外两角
    assert br.c > bl.c and br.r == bl.r
    assert tl.r < br.r and tl.c == bl.c
    assert tr.r == tl.r and tr.c == br.c
    # 角卡必须真的落在 20x20 的网格里，且是"小卡片"而不是半块屏
    for cell in (br, bl, tr, tl):
        assert cell.r + cell.rs - 1 <= 20 and cell.c + cell.cs - 1 <= 20
        assert cell.cs <= 4 and cell.rs <= 7


def test_pip_cells_overlap_on_purpose():
    layout = compute_layout(2, "pip", "br")
    assert [c.rs for c in layout.cells] == [20, 7] or layout.cells[0].rs > layout.cells[1].rs


def test_pip_rejects_wrong_count_and_dir():
    with pytest.raises(ValueError):
        compute_layout(1, "pip", "br")
    with pytest.raises(ValueError):
        compute_layout(3, "pip", "br")
    with pytest.raises(ValueError):
        compute_layout(2, "pip", "lr")


def test_pip_rail_keeps_the_stage_whole():
    layout = compute_layout(2, "pip", "rail")
    master = layout.cells[0]
    assert (master.r, master.c, master.rs, master.cs) == (1, 1, layout.rows, layout.cols)
    # 栏里的那块不占舞台的格子 —— 位置由页面 fixed 摆，格子只是占位
    assert layout.cells[1].rs < layout.rows and layout.cells[1].cs < layout.cols


# ---- overlay：站在屏上，而不是被屏展示 -------------------------------------

def test_overlay_does_not_change_what_the_screen_shows():
    m = ScreenModel()
    a = m.open("http://a", group="desk")
    b = m.open("http://b")
    m.activate("desk")
    m.set_overlay(b.id)
    assert m.overlay() == b.id
    # 舞台还是那个分组 —— 站在屏上的东西不该把台下换掉
    assert m.arena() == "desk"
    assert m.arena_items() == [a.id]


def test_overlay_clears_without_touching_focus():
    m = ScreenModel()
    a = m.open("http://a")
    m.set_focus(a.id)
    m.set_overlay(a.id)
    m.set_overlay(None)
    assert m.overlay() == ""
    assert m.focus() == a.id


# ---- presence：桌面的住户，不是 pool 里的一件 -------------------------------

def test_presence_is_empty_until_someone_lives_here():
    m = ScreenModel()
    assert m.presence() == ""


def test_presence_is_set_and_cleared_by_url():
    m = ScreenModel()
    m.set_presence("http://127.0.0.1:20381/local/abc")
    assert m.presence() == "http://127.0.0.1:20381/local/abc"
    m.set_presence("")
    assert m.presence() == ""
    m.set_presence("http://x")
    m.set_presence(None)
    assert m.presence() == ""


def test_presence_is_furniture_not_a_window():
    """arrange / dismiss / activate 动不到它 —— 它是桌面，不是桌面上的一件。"""
    m = ScreenModel()
    a = m.open("http://a")
    m.set_presence("http://ghost")
    m.arrange("g", [a.id], family="grid", dir="lr")
    m.dismiss(a.id)
    m.activate("")
    assert m.presence() == "http://ghost"
    # 它也没有 id —— 不在 pool 里，不参与 order
    assert m.presence() not in m.pool_order()
    assert m.presence() not in [i.id for i in m.items()]


def test_presence_survives_a_snapshot_without_becoming_an_item():
    from ghoshell_screen_manager.projection import snapshot

    m = ScreenModel()
    m.set_presence("http://ghost")
    f = snapshot(m)
    assert f["presence"] == "http://ghost"
    assert f["items"] == []



# -- watch (auto-follow) -----------------------------------------------------


def test_watch_folds_active_items_into_the_base_arena():
    m = ScreenModel()
    a = m.open("http://a", group="g")
    b = m.open("http://b", group="g")
    m.activate("g")
    c = m.open("http://c")
    m.set_watch(True)
    assert m.arena() == "g", "nothing active yet — the base group shows as is"

    m.set_status(c.id, "working", None)
    assert m.arena() == WATCH_ARENA
    assert m.arena_items() == [c.id, a.id, b.id]

    # activity ending does not retract the item; a newer awaiting takes the front.
    m.set_status(c.id, None, None)
    assert m.arena_items() == [c.id, a.id, b.id]
    d = m.open("http://d")
    m.set_status(d.id, None, Awaiting(description="approve"))
    assert m.arena_items() == [d.id, c.id, a.id, b.id]
    assert m.layout() is not None and m.layout().family == "stack"

    m.set_watch(False)
    assert m.arena() == "g"
    assert m.arena_items() == [a.id, b.id]


def test_choosing_a_view_drops_the_watch_wall():
    """Home stays reachable while watch is on: picking a view cancels the wall."""
    m = ScreenModel()
    m.open("http://a", group="g")
    c = m.open("http://c")
    m.activate("g")
    m.set_watch(True)
    m.set_status(c.id, "working", None)
    assert m.arena() == WATCH_ARENA

    m.activate("")          # human goes home
    assert m.arena() == ""
    assert m.arena_items() == []
    assert m.layout() is None

    # watch is still on: the next activity folds in again
    m.set_status(c.id, "working", Awaiting(description="approve"))
    assert m.arena() == WATCH_ARENA


def test_set_watch_clears_focus_and_reports_change():
    m = ScreenModel()
    a = m.open("http://a")
    m.set_focus(a.id)
    assert m.set_watch(True) is True
    assert m.focus() is None
    assert m.set_watch(True) is False


def test_watch_pins_awaiting_and_orders_the_gallery_by_activity():
    import time

    from ghoshell_screen_manager.model import WATCH_QUIET_SECONDS  # noqa: F401

    m = ScreenModel()
    a = m.open("http://a")
    b = m.open("http://b")
    m.set_watch(True)

    m.set_status(a.id, None, Awaiting(description="approve"))
    time.sleep(0.01)
    m.set_status(b.id, "working", None)
    time.sleep(0.01)
    m.set_status(b.id, "working 2", None)
    assert m.arena_items() == [a.id, b.id], "awaiting stays pinned in front of newer activity"


def test_watch_retires_a_long_quiet_item():
    import time

    from ghoshell_screen_manager.model import WATCH_QUIET_SECONDS

    m = ScreenModel()
    a = m.open("http://a")
    m.set_watch(True)
    m.set_status(a.id, "working", None)
    assert m.arena_items() == [a.id]

    m.set_status(a.id, None, None)
    item = next(i for i in m.items() if i.id == a.id)
    item.status_at = time.time() - WATCH_QUIET_SECONDS - 1
    assert m.arena_items() != [a.id], "a long-quiet tile retires on its own"
    assert m.arena() != WATCH_ARENA


# -- screen audio queue: server-side player state ---------------------------


def test_audio_play_inserts_at_cursor_and_queue_appends():
    from ghoshell_screen_manager.model import ScreenModel

    m = ScreenModel()
    a = m.audio_play("a.mp3", "/audio/a.mp3", "A")
    assert m.audio_state()["queue"][0]["id"] == a["id"]
    assert m.audio_state()["cursor"] == 0 and m.audio_state()["playing"] is True
    # play inserts after the cursor (history stays in front of it)
    b = m.audio_play("b.mp3", "/audio/b.mp3", "B")
    assert [e["title"] for e in m.audio_state()["queue"]] == ["A", "B"]
    assert m.audio_state()["cursor"] == 1
    # queue appends without changing the cursor
    c, started = m.audio_enqueue("c.mp3", "/audio/c.mp3", "C")
    assert started is False and m.audio_state()["cursor"] == 1
    assert [e["title"] for e in m.audio_state()["queue"]] == ["A", "B", "C"]


def test_audio_queue_starts_when_idle():
    from ghoshell_screen_manager.model import ScreenModel

    m = ScreenModel()
    entry, started = m.audio_enqueue("a.wav", "/audio/a.wav", "A")
    assert started is True and m.audio_state()["playing"] is True and m.audio_state()["cursor"] == 0


def test_audio_next_respects_repeat_and_stops_at_the_end():
    from ghoshell_screen_manager.model import ScreenModel

    m = ScreenModel()
    m.audio_play("a.wav", "/u/a", "A")
    m.audio_play("b.wav", "/u/b", "B")
    # cursor at B (last); repeat off -> next stops
    assert m.audio_next() is None
    assert m.audio_state()["playing"] is False
    # repeat all wraps to A
    m.audio_settings(repeat="all")
    nxt = m.audio_next()
    assert nxt is not None and nxt["title"] == "A"
    # repeat one on automatic repeat stays on the same track
    m.audio_settings(repeat="one")
    cur = m.audio_current()
    assert m.audio_ended()["id"] == cur["id"]


def test_audio_shuffle_picks_unseen_then_restarts_round():
    from ghoshell_screen_manager.model import ScreenModel

    m = ScreenModel()
    for name in ("A", "B", "C"):
        m.audio_enqueue(f"{name}.wav", f"/u/{name}", name)
    m.audio_settings(shuffle=True, repeat="all")
    seen = {m.audio_current()["title"]}
    for _ in range(2):
        seen.add(m.audio_next()["title"])
    assert seen == {"A", "B", "C"}
    # round exhausted with repeat all -> a fresh round still returns a track
    assert m.audio_next() is not None


def test_audio_remove_and_jump_adjust_cursor():
    from ghoshell_screen_manager.model import ScreenModel

    m = ScreenModel()
    a = m.audio_play("a.wav", "/u/a", "A")
    b = m.audio_play("b.wav", "/u/b", "B")
    c = m.audio_play("c.wav", "/u/c", "C")
    assert m.audio_jump(a["id"])["title"] == "A"
    m.audio_remove(a["id"])
    assert m.audio_current()["title"] == "B"
    m.audio_remove(c["id"])
    assert [e["title"] for e in m.audio_state()["queue"]] == ["B"]
    assert m.audio_current()["title"] == "B"
    m.audio_clear()
    assert m.audio_state()["queue"] == [] and m.audio_state()["cursor"] == -1


def test_audio_settings_validates_and_notice_reports_state():
    from ghoshell_screen_manager.model import ScreenModel

    m = ScreenModel()
    assert m.audio_notice() is None
    m.audio_play("a.wav", "/u/a", "A")
    m.audio_enqueue("b.wav", "/u/b", "B")
    assert m.audio_notice() == "playing: A (1/2) · loop off · shuffle off"
    assert "paused (muted)" in m.audio_notice(muted=True)
    m.audio_settings(repeat="all", shuffle=True)
    assert "loop all" in m.audio_notice() and "shuffle on" in m.audio_notice()
    import pytest
    with pytest.raises(ValueError):
        m.audio_settings(repeat="nope")
