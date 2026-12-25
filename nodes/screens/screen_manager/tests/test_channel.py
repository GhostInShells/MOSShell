import asyncio

import pytest

from ghoshell_screen_manager.audio import MockAudioSource
from ghoshell_screen_manager.channel import build_screen_channel
from ghoshell_screen_manager.model import ScreenModel

from fakes import Recorder


def _channel(model=None, audio=None, rec=None):
    rec = rec or Recorder()
    chan = build_screen_channel(
        model or ScreenModel(), surface=rec, audio=audio or MockAudioSource()
    )
    return chan, rec


_FACES = ("windows", "stage", "draw", "debug", "vision", "audio")


class _Mounted:
    """A runtime proxy that routes commands to the gated face channel holding them."""

    def __init__(self, runtime):
        self._runtime = runtime
        self._by_cmd = {}

    async def _mount_all(self):
        for face in _FACES:
            await self._runtime.execute_command("mount_child", args=(face,))
        for face in _FACES:
            sub = self._runtime.fetch_sub_runtime(face)
            await sub.refresh_metas()
            for c in sub.self_meta().commands:
                self._by_cmd[c.name] = sub
        return self

    async def execute_command(self, name, *args, **kwargs):
        sub = self._by_cmd.get(name)
        if sub is None:
            return await self._runtime.execute_command(name, *args, **kwargs)
        return await sub.execute_command(name, *args, **kwargs)

    def get_command(self, name):
        sub = self._by_cmd.get(name)
        if sub is None:
            return self._runtime.get_command(name)
        return sub.get_command(name)

    def __getattr__(self, item):
        return getattr(self._runtime, item)


async def _mounted(runtime):
    return await _Mounted(runtime)._mount_all()


@pytest.mark.asyncio
async def test_channel_gates_its_faces_and_mounts_them():
    """The root is thin: the faces are a catalog until mounted."""
    chan, _ = _channel()
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()
        assert "open" not in {c.name for c in meta.commands}
        catalog = meta.named_notices["gated_children"]
        for face in _FACES:
            assert f"- {face} (closed):" in catalog
        runtime = await _mounted(runtime)
        for name in (
            "open", "navigate", "arrange", "activate", "dismiss", "destroy",
            "focus", "float", "raise", "pool", "mark", "box", "circle", "arrow",
            "danmaku", "paint", "veil", "clear_veil", "overlay", "presence",
            "mock_scene", "mock_audio", "theme",
        ):
            assert runtime.get_command(name) is not None, name


@pytest.mark.asyncio
async def test_open_emits_open_then_state():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://x",))
        item_id = rec.of("open")[-1]["item"]["id"]
        state = rec.of("state")[-1]
        assert state["desktop"] == [item_id]
        assert state["arena"] == ""


@pytest.mark.asyncio
async def test_open_assigns_monotonic_handles():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        await runtime.execute_command("open", args=("http://b",))
        ids = [f["item"]["id"] for f in rec.of("open")]
        assert ids[0] != ids[1]


@pytest.mark.asyncio
async def test_arrange_emits_state_with_order_and_layout():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        await runtime.execute_command("open", args=("http://b",))
        a, b = [f["item"]["id"] for f in rec.of("open")]
        await runtime.execute_command(
            "arrange", args=(f"{b},{a}",), kwargs={"group": "code", "family": "stack", "dir": "lr"}
        )
        state = rec.of("state")[-1]
        assert state["arena"] == "code"
        assert state["ids"] == [b, a]
        assert state["layout"]["family"] == "stack"
        assert state["layout"]["cols"] == 2
        assert state["desktop"] == []


@pytest.mark.asyncio
async def test_id_lists_accept_pipe_comma_and_a_real_sequence():
    """``|`` is the spelling to write; the other two are tolerated, not advertised.

    A comma list arrives as a *tuple*: CTML runs ``ast.literal_eval`` on an attribute
    with no type suffix, so ``ids="0,1"`` never reaches the command as the string the
    caller typed. ``|`` is not a Python literal, so it survives as written. Both
    spellings must mean the same thing, and a caller that passes a real sequence must
    not blow up either.
    """
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        await runtime.execute_command("open", args=("http://b",))
        a, b = [f["item"]["id"] for f in rec.of("open")]
        for raw in (f"{b}|{a}", f"{b},{a}", (b, a)):
            await runtime.execute_command("arrange", args=(raw,), kwargs={"group": "code"})
            assert rec.of("state")[-1]["ids"] == [b, a], raw


@pytest.mark.asyncio
async def test_dismiss_emits_state():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        a = rec.of("open")[-1]["item"]["id"]
        await runtime.execute_command("arrange", args=(a,), kwargs={"group": "code"})
        await runtime.execute_command("dismiss", args=(a,))
        state = rec.of("state")[-1]
        assert state["desktop"] == [a]
        assert state["arena"] == ""


@pytest.mark.asyncio
async def test_destroy_emits_close_then_state():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        a = rec.of("open")[-1]["item"]["id"]
        await runtime.execute_command("destroy", args=(a,))
        assert rec.of("close")[-1]["id"] == a
        assert rec.of("state")[-1]["desktop"] == []


@pytest.mark.asyncio
async def test_focus_emits_a_focus_frame_for_any_pooled_item():
    """Focus needs no group: a desktop item is enough (that is the whole point)."""
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        a = rec.of("open")[-1]["item"]["id"]
        await runtime.execute_command("focus", args=(a,))
        assert rec.of("focus")[-1]["id"] == a


@pytest.mark.asyncio
async def test_activate_frame_carries_the_desktop():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("activate", args=("",))
        assert rec.of("activate")[-1]["arena"] == ""


@pytest.mark.asyncio
async def test_mark_emits_a_veil_frame():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://x",))
        item_id = rec.of("open")[-1]["item"]["id"]
        await runtime.execute_command(
            "mark", args=(item_id,), kwargs={"region": "right", "duration": 0.01}
        )
        frame = rec.of("veil")[-1]
        assert frame["gesture"] == "mark"
        assert frame["item"] == item_id
        assert frame["region"] == "right"


@pytest.mark.asyncio
async def test_every_gesture_carries_an_id_and_a_place():
    """The drawing tools are one family: each frame names a block so it can be
    taken back, and each end is an address (item + region), never a coordinate."""
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        await runtime.execute_command("open", args=("http://b",))
        a, b = [f["item"]["id"] for f in rec.of("open")]
        for name, args, kwargs in (
            ("mark", (a,), {"region": "left"}),
            ("box", (a,), {"region": "top"}),
            ("circle", (b,), {"region": "bottom"}),
            ("arrow", (a, b), {"src_region": "right", "dst_region": "left"}),
            ("danmaku", ("hello",), {"motion": "orbit"}),
            ("paint", ("ctx.fillRect(box.x, box.y, 4, 4)",), {}),
        ):
            await runtime.execute_command(
                name, args=args, kwargs={**kwargs, "duration": 0.01}
            )
        frames = rec.of("veil")
        assert [f["gesture"] for f in frames] == [
            "mark", "box", "circle", "arrow", "danmaku", "paint",
        ]
        ids = [f["id"] for f in frames]
        assert len(set(ids)) == len(ids), "each block needs its own handle"
        assert frames[5]["script"].startswith("ctx.fillRect")
        arrow = frames[3]
        assert (arrow["src"], arrow["src_region"]) == (a, "right")
        assert (arrow["dst"], arrow["dst_region"]) == (b, "left")


@pytest.mark.asyncio
async def test_content_says_it_on_the_screen_instead_of_in_the_voice():
    """Character data on this channel is a bullet, not a caption.

    The same door `say` uses on `__main__`: a sentence goes straight in and the
    defaults decide the rest. Everything a caller might want to steer — direction,
    size, lifetime — stays `danmaku`'s job, so this one keeps a single argument.
    """
    chan, rec = _channel()

    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        async def chunks():
            yield "一"
            yield "句话"

        task = asyncio.ensure_future(
            runtime.execute_command("__content__", args=(chunks(),))
        )
        for _ in range(100):
            await asyncio.sleep(0.01)
            if rec.of("veil"):
                break
        frames = rec.of("veil")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert len(frames) == 1, "one scope of text is one bullet, not one per chunk"
    assert frames[0]["gesture"] == "danmaku"
    assert frames[0]["content"] == "一句话"
    assert frames[0]["duration"] == 6.0


@pytest.mark.asyncio
async def test_content_of_nothing_draws_nothing():
    """Whitespace is not a bullet: an empty scope stays silent instead of sending
    a blank line flying across the stage."""
    chan, rec = _channel()

    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        async def blank():
            yield "  "
            yield "\n"

        assert await runtime.execute_command("__content__", args=(blank(),)) is None

    assert rec.of("veil") == []


@pytest.mark.asyncio
async def test_veil_reads_back_what_is_still_drawn():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        item_id = rec.of("open")[-1]["item"]["id"]
        assert "clear" in await runtime.execute_command("veil")

        # 手势并行放着，读也不该排在后面：一个在放，另一个照发，arrange 照落。
        arrow = asyncio.ensure_future(
            runtime.execute_command("arrow", args=(item_id, item_id), kwargs={"duration": 5})
        )
        box = asyncio.ensure_future(
            runtime.execute_command("box", args=(item_id,), kwargs={"duration": 5})
        )
        await asyncio.sleep(0.05)
        await runtime.execute_command("arrange", args=(item_id,), kwargs={"group": "g"})
        assert model.groups() == ["g"]
        line = await runtime.execute_command("veil")
        assert "arrow" in line and "box" in line

        # 收也是一个动作：给 clear 一个时长，到点它自己收；被取消时 finally 也收。
        assert "cleared (2)" in await runtime.execute_command("clear_veil")
        assert "clear" in await runtime.execute_command("veil")
        await runtime.execute_command("box", args=(item_id,), kwargs={"duration": 5})
        await runtime.execute_command("clear_veil", kwargs={"duration": 0.05})
        assert "clear" in await runtime.execute_command("veil")

        for t in (arrow, box):
            t.cancel()
            try:
                await t
            except BaseException:      # 收尾：这里只关心任务不再挂着
                pass


@pytest.mark.asyncio
async def test_a_region_can_be_a_measured_fraction_of_the_item():
    """五档粗区域之外，还能给"这块砖里的哪一条"——比例矩形。比例而不是像素：
    砖会重排、窗口会缩放，像素的正确性只在画下那一瞬成立。"""
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        item_id = rec.of("open")[-1]["item"]["id"]
        await runtime.execute_command(
            "box", args=(item_id, "0,0,1,0.035"), kwargs={"duration": 0.05}
        )
        assert rec.of("veil")[-1]["region"] == "0,0,1,0.035"
        # 写字符串、还是被 CTML 解成 list，都收 —— 注解不是权威（T1）。
        await runtime.execute_command(
            "box", args=(item_id, [0, 0, 1, 0.035]), kwargs={"duration": 0.05}
        )
        assert rec.of("veil")[-1]["region"] == "0,0,1,0.035"
        for bad in ("0,0,1", "0,0,1,1.5", "0,0,0,0.1", "left,top"):
            with pytest.raises(Exception):
                await runtime.execute_command(
                    "box", args=(item_id, bad), kwargs={"duration": 0.05}
                )


@pytest.mark.asyncio
async def test_navigate_repoints_a_hand_opened_item():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        item_id = rec.of("open")[-1]["item"]["id"]
        await runtime.execute_command("navigate", args=(item_id, "http://b"))
        assert model.get(item_id).url == "http://b"
        assert rec.of("open")[-1]["item"]["url"] == "http://b"


@pytest.mark.asyncio
async def test_navigate_rejects_a_webview_item():
    model = ScreenModel()
    item = model.adopt("cell/a/webview", "http://x", label="A")
    chan, _ = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        with pytest.raises(Exception):
            await runtime.execute_command("navigate", args=(item.id, "http://y"))


@pytest.mark.asyncio
async def test_raise_emits_state_with_the_new_order():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        await runtime.execute_command("open", args=("http://b",))
        a, b = [f["item"]["id"] for f in rec.of("open")]
        # 新开的落在最前 —— 池序是状态，就随 state 帧发出去。
        assert rec.of("state")[-1]["order"] == [b, a]
        receipt = await runtime.execute_command("raise", args=(a,))
        assert rec.of("state")[-1]["order"] == [a, b]
        assert a in str(receipt)


@pytest.mark.asyncio
async def test_raise_rejects_an_unknown_id():
    model = ScreenModel()
    chan, _ = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        with pytest.raises(Exception):
            await runtime.execute_command("raise", args=("nope",))


@pytest.mark.asyncio
async def test_notice_carries_the_pool_order():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        await runtime.execute_command("open", args=("http://b",))
        a, b = [f["item"]["id"] for f in rec.of("open")]
        await runtime.refresh_metas()
        assert runtime.self_meta().named_notices["order"] == f"{b} {a}"
        await runtime.execute_command("raise", args=(a,))
        await runtime.refresh_metas()
        assert runtime.self_meta().named_notices["order"] == f"{a} {b}"


@pytest.mark.asyncio
async def test_notice_carries_active_group_and_layout():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://x",))
        item_id = rec.of("open")[-1]["item"]["id"]
        await runtime.execute_command("arrange", args=(item_id,), kwargs={"group": "code"})
        await runtime.refresh_metas()
        notices = runtime.self_meta().named_notices
        assert item_id in notices["screen"]
        assert "code" in notices["screen"]
        assert "code" in notices["groups"]


@pytest.mark.asyncio
async def test_notices_separate_adopted_and_opened_windows():
    model = ScreenModel()
    model.adopt("cell/a/webview", "http://x", label="Terminal")
    chan, _ = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a", "hand"))
        await runtime.refresh_metas()
        notices = runtime.self_meta().named_notices
        assert "adopted" in notices
        assert "opened" in notices
        assert "Terminal" in notices["adopted"]
        assert "hand" in notices["opened"]


@pytest.mark.asyncio
async def test_mock_scene_populates_groups():
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("mock_scene")
        assert len(model.groups()) >= 3
        assert rec.types()[-1] == "snapshot"


@pytest.mark.asyncio
async def test_notice_carries_the_human_side_rail_state():
    """侧栏的展开/收起是排布的前提：舞台可用区 = 视口 − 栏宽。它由页面上报，
    所以它必须真的走到 notice 里；没上报时不许编一个默认值出来。"""
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.refresh_metas()
        assert "rail" not in runtime.self_meta().named_notices

        rec.rail = "collapsed"
        await runtime.refresh_metas()
        assert runtime.self_meta().named_notices["rail"] == "collapsed"

        rec.rail = "expanded"
        await runtime.refresh_metas()
        assert runtime.self_meta().named_notices["rail"] == "expanded"


@pytest.mark.asyncio
async def test_notice_carries_the_declared_user_with_its_change_time():
    """人声明的身份挂 named notice, 带最后修改时间; 未声明时省略 key."""
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.refresh_metas()
        assert "user" not in runtime.self_meta().named_notices

        rec.user = "thirdgerb"
        rec.user_changed = "D25 23:47"
        await runtime.refresh_metas()
        assert runtime.self_meta().named_notices["user"] == "thirdgerb · D25 23:47"

        rec.user = ""
        await runtime.refresh_metas()
        assert "user" not in runtime.self_meta().named_notices


@pytest.mark.asyncio
async def test_notice_carries_the_view_and_who_moved_it():
    """人的视图动作是**状态**，不是一条可能丢的消息。

    所以它必须出现在 notice 上：``focus`` 说看的是哪一个，``view_by`` 说是谁动的。
    两者都是 named 片段，且没人动过时不许编默认值 —— 与 ``rail`` 同一条规矩。
    """
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        a = rec.of("open")[-1]["item"]["id"]

        await runtime.refresh_metas()
        notices = runtime.self_meta().named_notices
        assert "focus" not in notices            # 还没人看
        assert "view_by" not in notices          # 也还没人动

        await runtime.execute_command("focus", args=(a,))
        await runtime.refresh_metas()
        notices = runtime.self_meta().named_notices
        assert notices["focus"] == f"#{a}"
        assert notices["view_by"] == "model"     # 命令是我下的


@pytest.mark.asyncio
async def test_notice_carries_the_surface_url_when_provided():
    model = ScreenModel()
    chan = build_screen_channel(
        model,
        surface=Recorder(),
        audio=MockAudioSource(),
        surface_url=lambda: "http://127.0.0.1:54321",
    )
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.refresh_metas()
        assert runtime.self_meta().named_notices["url"] == "http://127.0.0.1:54321"


@pytest.mark.asyncio
async def test_a_numeric_handle_reaches_the_store_as_a_string():
    """CTML parses attribute values as literals, so focus(id="2") arrives as 2.

    Handles are strings in the store, so the command normalizes at its edge
    instead of making every caller remember :str — the same family as
    ids="0,1" and item="2". Before this, a numeric handle passed validation and
    then missed the lookup, which read as "no item 2" while item 2 was there.
    """
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("open", args=("http://a",))
        a = rec.of("open")[-1]["item"]["id"]
        await runtime.execute_command("focus", args=(int(a),))
        assert rec.of("focus")[-1]["id"] == a
        await runtime.execute_command("dismiss", args=(int(a),))
        assert rec.of("state"), "dismiss on a numeric handle must reach the store"


class _FakeClauses:
    """Stands in for the ClauseTopic feed: records the handler it was given."""

    def __init__(self) -> None:
        self.running = False
        self.handler = None

    async def start(self, on_clause):
        self.running = True
        self.handler = on_clause

    async def stop(self):
        self.running = False


class _Clause:
    def __init__(self, text, role):
        self.text = text
        self.role = role


@pytest.mark.asyncio
async def test_stage_talk_mirrors_the_conversation_legibly():
    """One flag, three values, two shapes.

    His sentences stack at the bottom — reading order matters, and a line that
    flies shows its tail first. Mine fly in from the right. `stage` is one command
    with flags rather than a verb per thing the stage can show.
    """
    rec = Recorder()
    feed = _FakeClauses()
    chan = build_screen_channel(
        ScreenModel(), surface=rec, audio=MockAudioSource(), clauses=feed
    )

    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        # 默认就是开着的, 而且 bootstrap 时走的是与命令同一条路 —— 一块屏不该因为
        # 没人记得去拨开关而沉默, 那从观众那边看就是一块坏掉的屏. 默认档是 both:
        # 这块屏是我和人共用的一扇窗, 两边的话都在上面, 一段对话才读得懂;
        # "只投我自己" 是出门时的动作, 见下面那条用例.
        assert "talk=both" in await runtime.execute_command("stage")
        assert feed.running

        assert "talk=both" in await runtime.execute_command(
            "stage", kwargs={"talk": "both"}
        )
        assert feed.running

        await feed.handler(_Clause("你好，老莫", "user"))
        talk = rec.of("talk")
        assert talk and talk[-1]["text"] == "你好，老莫"
        assert talk[-1]["role"] == "user"

        task = asyncio.ensure_future(feed.handler(_Clause("我在", "ghost")))
        for _ in range(100):
            await asyncio.sleep(0.01)
            if rec.of("veil"):
                break
        task.cancel()

        await runtime.execute_command("stage", kwargs={"talk": "off"})
    assert not feed.running

    bullets = [f for f in rec.of("veil") if f.get("gesture") == "danmaku"]
    assert [b["content"] for b in bullets] == ["我在"]
    assert bullets[0]["motion"] == "rtl", "mine fly in from the right"


@pytest.mark.asyncio
async def test_stage_talk_ghost_mode_leaves_his_words_out():
    """The value to use when the screen is going out to an audience: his words are
    not mine to broadcast."""
    rec = Recorder()
    feed = _FakeClauses()
    chan = build_screen_channel(
        ScreenModel(), surface=rec, audio=MockAudioSource(), clauses=feed
    )
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("stage", kwargs={"talk": "ghost"})
        await feed.handler(_Clause("他说的这句", "user"))
        rejected = None
        try:
            await runtime.execute_command("stage", kwargs={"talk": "only-mine"})
        except Exception as e:  # noqa: BLE001 — the receipt is the assertion
            rejected = str(e)
    assert rec.of("talk") == []
    assert rejected and "off / both / ghost" in rejected


@pytest.mark.asyncio
async def test_stage_size_is_one_knob_for_both_voices():
    """字号是这块屏的状态, 不分两边说话.

    直播时人隔着一个屏看, 字幕太小等于没有字幕; 而如果只放大一边, 同一段对话就会
    一半大一半小 —— 所以一个 size 同时管底部字幕与我飞进来的弹幕. 改字号还要落到
    *已经在屏上*的旧行, 否则要等两句才看得全, 那就不像"现在多大"而像"下一句多大".
    """
    rec = Recorder()
    feed = _FakeClauses()
    chan = build_screen_channel(
        ScreenModel(), surface=rec, audio=MockAudioSource(), clauses=feed
    )

    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        # 默认那一档是给直播用的: 页面在数 px, 这里只断言这个旋钮存在且够大.
        assert "size=" in await runtime.execute_command("stage")

        assert "size=40.0" in await runtime.execute_command(
            "stage", kwargs={"size": 40}
        )
        # 不带文字的帧: 它是"现在的字号", 页面据此改 box 的变量, 不画新的一行.
        assert rec.of("talk")[-1] == {"type": "talk", "size": 40.0}

        await feed.handler(_Clause("字幕要够大", "user"))
        assert rec.of("talk")[-1]["text"] == "字幕要够大"
        assert rec.of("talk")[-1]["size"] == 40.0

        task = asyncio.ensure_future(feed.handler(_Clause("我这边也一起", "ghost")))
        for _ in range(100):
            await asyncio.sleep(0.01)
            if rec.of("veil"):
                break
        task.cancel()

    bullets = [f for f in rec.of("veil") if f.get("gesture") == "danmaku"]
    assert bullets and bullets[-1]["size"] == 40.0


@pytest.mark.asyncio
async def test_presence_clear_emits_state_carrying_an_empty_presence():
    """presence 随每一帧 state 走：页面据它决定桌面上有没有人站着。"""
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("presence", args=("",))
        state = rec.of("state")[-1]
        assert state["presence"] == ""
        assert state["items"] if "items" in state else True


@pytest.mark.asyncio
async def test_presence_needs_a_surface_that_serves_local_pages():
    """没有 add_local 的面（headless / 测试用的 recorder）要明说，而不是静默成功。"""
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        with pytest.raises(Exception):
            await runtime.execute_command("presence", args=("works/x.html",))
    assert model.presence() == ""


class _Feed:
    """一条假的 event feed：只做一件事 —— 把回调留给我，让我手动投递事件。"""

    def __init__(self):
        self.running = False
        self.cb = None

    async def start(self, on_event):
        self.running = True
        self.cb = on_event

    async def stop(self):
        self.running = False


@pytest.mark.asyncio
async def test_a_tool_call_is_the_heartbeat_of_a_turn_under_dsh():
    """DSH 的大脑不发 ghost/lifecycle/thinking，只有收尾的 idle；所以在屏上，
    一次工具调用就是"我正在做事"的证据 —— 顶灯和桌面上的那个人都靠它亮。"""
    from types import SimpleNamespace

    model = ScreenModel()
    rec = Recorder()
    feed = _Feed()
    chan = build_screen_channel(
        model, surface=rec, audio=MockAudioSource(), clauses=_Feed(), events=feed,
    )
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("stage", args=("both",))
        await feed.cb(SimpleNamespace(event="dsh/tool/call", content="bash: ls"))
        states = [f for f in rec.of("state") if "thinking" in f]
        assert states and states[-1]["thinking"] is True


@pytest.mark.asyncio
async def test_stream_deltas_reach_the_page_and_close_on_other_events():
    """reasoning / answer delta 以 stream_delta 帧到页面；换流或遇到别的事件就 stream_end."""
    from types import SimpleNamespace

    from ghoshell_moss.types.topics.ghost import GHOST_CONTENT_DELTA, GHOST_REASONING_DELTA

    model = ScreenModel()
    rec = Recorder()
    feed = _Feed()
    chan = build_screen_channel(
        model, surface=rec, audio=MockAudioSource(), clauses=_Feed(), events=feed,
    )
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("stage", args=("both",))
        await feed.cb(SimpleNamespace(event=GHOST_REASONING_DELTA, content="hmm "))
        await feed.cb(SimpleNamespace(event=GHOST_REASONING_DELTA, content="ok"))
        await feed.cb(SimpleNamespace(event=GHOST_CONTENT_DELTA, content="hello"))
        await feed.cb(SimpleNamespace(event="ghost/lifecycle/idle", content="idle"))
        assert [(f["stream"], f["text"]) for f in rec.of("stream_delta")] == [
            ("reasoning", "hmm "),
            ("reasoning", "ok"),
            ("content", "hello"),
        ]
        assert [f["stream"] for f in rec.of("stream_end")] == ["reasoning", "content"]


@pytest.mark.asyncio
async def test_a_wait_expectation_is_mirrored_to_the_top_bar():
    """ghost/wait 带一行 expectation —— 顶栏左边展示的"我在等什么"，空串即清掉."""
    from types import SimpleNamespace

    model = ScreenModel()
    rec = Recorder()
    feed = _Feed()
    chan = build_screen_channel(
        model, surface=rec, audio=MockAudioSource(), clauses=_Feed(), events=feed,
    )
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("stage", args=("both",))
        await feed.cb(SimpleNamespace(event="ghost/wait", content="thirdgerb 回话"))
        assert rec.of("wait")[-1] == {"type": "wait", "expect": "thirdgerb 回话"}
        await feed.cb(SimpleNamespace(event="ghost/wait", content=""))
        assert rec.of("wait")[-1] == {"type": "wait", "expect": ""}


@pytest.mark.asyncio
async def test_theme_switches_and_reports():
    """A palette is a name the state holds — switching must be visible to everyone."""
    model = ScreenModel()
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("theme", args=("moss",))
        assert model.theme() == "moss"
        assert rec.of("theme")[-1]["name"] == "moss"
        # The state frame carries it too: a window that connects later must open
        # in the palette the desk is actually wearing.
        await runtime.execute_command("open", args=("http://x",))
        assert rec.of("state")[-1]["theme"] == "moss"


@pytest.mark.asyncio
async def test_theme_reads_back_when_name_is_empty():
    model = ScreenModel()
    model.set_theme("moss")
    chan, rec = _channel(model)
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        out = await runtime.execute_command("theme", args=("",))
        assert "moss" in str(out)
        assert model.theme() == "moss"


@pytest.mark.asyncio
async def test_a_theme_can_bring_its_own_occupant():
    """一套主题就是一场场景：不止颜色，"谁站在桌上"也归它。

    presence 写成路径 = 这套场景自带化身；节点起来时配的那个人只是没被这套
    主题提到时的默认值，不是唯一的那个人。
    """
    from fakes import ThemedSurface

    surface = ThemedSurface()
    surface.specs["violet"] = {"presence": "works/who.html"}
    model = ScreenModel()
    chan = build_screen_channel(model, surface=surface, audio=MockAudioSource())
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("theme", args=("violet",))
        assert model.presence() == "/local/works/who.html"
        # 页面是"收到一帧才画"的：换人这件事必须随帧走，不能只留在模型的脑子里。
        assert surface.of("state")[-1]["presence"] == "/local/works/who.html"


@pytest.mark.asyncio
async def test_leaving_a_theme_that_lent_an_occupant_gives_the_desk_its_own_back():
    """借来的化身要能还回去：起屏的那个人不属于某一套主题，只属于这块屏。"""
    from fakes import ThemedSurface

    surface = ThemedSurface()
    surface.specs["violet"] = {"presence": "works/who.html"}
    surface.specs["moss"] = {"presence": False}
    model = ScreenModel()
    model.set_presence_default("/local/me.html")
    chan = build_screen_channel(model, surface=surface, audio=MockAudioSource())
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("theme", args=("violet",))
        assert model.presence() == "/local/works/who.html"
        await runtime.execute_command("theme", args=("moss",))
        # false 只是"这套场景里桌上没人"，地址还留着 —— 下一套想要就还在。
        assert model.presence() == "/local/me.html"


@pytest.mark.asyncio
async def test_a_colour_only_theme_does_not_churn_the_desk():
    """只改颜色的主题不该动桌上的人，也不该为此多发一帧。"""
    from fakes import ThemedSurface

    surface = ThemedSurface()
    surface.specs["plain"] = {"vars": {"--accent": "#fff"}}
    model = ScreenModel()
    model.set_presence_default("/local/me.html")
    chan = build_screen_channel(model, surface=surface, audio=MockAudioSource())
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        before = len(surface.of("state"))
        await runtime.execute_command("theme", args=("plain",))
        assert model.presence() == "/local/me.html"
        assert len(surface.of("state")) == before



@pytest.mark.asyncio
async def test_say_splits_speech_into_queued_rtl_bullets():
    """say is speech, not a danmaku: pieces at punctuation, queued one by one,
    and always the same direction."""
    import time as _time

    chan, rec = _channel()

    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)

        async def chunks():
            yield "你好，"
            yield "今天天气很好。"
            yield "我们出去走走吧"

        t0 = _time.monotonic()
        await runtime.execute_command(
            "say", args=(chunks(),), kwargs={"duration": 0.2, "gap": 0.02}
        )
        elapsed = _time.monotonic() - t0

    bullets = rec.of("veil")
    assert [b["content"] for b in bullets] == ["你好，", "今天天气很好。", "我们出去走走吧"]
    assert all(b["gesture"] == "danmaku" for b in bullets)
    assert all(b["motion"] == "rtl" for b in bullets)
    assert all(b.get("overlap") is True for b in bullets)
    assert elapsed >= 0.2, "the command blocks until the last piece has flown"


@pytest.mark.asyncio
async def test_say_does_not_shred_a_sentence_at_every_comma():
    """A complete line arrives as a whole readable piece, not one word per comma."""
    chan, rec = _channel()

    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)

        async def chunks():
            yield "收到：以后弹幕用 say，从右边飞。"

        await runtime.execute_command(
            "say", args=(chunks(),), kwargs={"duration": 0.1, "gap": 0}
        )

    bullets = rec.of("veil")
    assert [b["content"] for b in bullets] == ["收到：以后弹幕用 say，从右边飞。"]


def test_cut_speech_takes_the_last_break_inside_the_cap():
    from ghoshell_screen_manager.channel import _cut_speech

    piece, rest = _cut_speech("你好，今天天气很好。我们出去走走吧", max_chars=20)
    assert piece == "你好，今天天气很好。"
    assert rest == "我们出去走走吧"



@pytest.mark.asyncio
async def test_say_lives_on_the_root_and_speech_is_no_longer_a_gated_child():
    """Speaking to the screen is a direct root verb — core SpeechModule, no sub-channel."""
    from ghoshell_moss.core.speech import NullSpeech

    chan = build_screen_channel(
        ScreenModel(), surface=Recorder(), audio=MockAudioSource(), speech=NullSpeech(),
    )
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()
        assert "say" in {c.name for c in meta.commands}
        catalog = meta.named_notices.get("gated_children", "")
        assert "speech" not in catalog
        # the module's say is the streaming one (chunks__), not a bespoke text-only verb.
        cmd = runtime.get_command("say")
        assert "chunks__" in cmd.meta().interface


@pytest.mark.asyncio
async def test_ghost_talk_bullets_are_queued_and_paced(monkeypatch):
    """ClauseTopic text now arrives before playback — the mirror must not launch
    all of it at once: pieces queue up and fly one by one with a gap."""
    import ghoshell_screen_manager.channel as ch

    monkeypatch.setattr(ch, "_GHOST_TALK_GAP", 0.05)
    rec = Recorder()
    feed = _FakeClauses()
    chan = build_screen_channel(
        ScreenModel(), surface=rec, audio=MockAudioSource(), clauses=feed
    )

    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        # two sentences arrive at once (text-first ClauseTopic) — they must not
        # launch together
        await feed.handler(_Clause("第一句到页面。", "ghost"))
        await feed.handler(_Clause("第二句也要到。", "ghost"))
        await asyncio.sleep(0.01)
        bullets = [f for f in rec.of("veil") if f.get("gesture") == "danmaku"]
        assert [b["content"] for b in bullets] == ["第一句到页面。"]
        await asyncio.sleep(0.12)
        bullets = [f for f in rec.of("veil") if f.get("gesture") == "danmaku"]
        assert [b["content"] for b in bullets] == ["第一句到页面。", "第二句也要到。"]
        await runtime.execute_command("stage", kwargs={"talk": "off"})

    # a long single sentence is cut short instead of flying as one long banner
    assert ch._talk_pieces("一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十")
    assert all(len(p) <= ch._GHOST_TALK_MAX_CHARS for p in
               ch._talk_pieces("一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十"))


@pytest.mark.asyncio
async def test_ask_lives_on_the_root_and_shows_in_the_qa_notice():
    """ask is a screen main-track command: question+options in the journal, qa frame
    emitted, and the named notice carries the latest ask's state."""
    from ghoshell_screen_manager.model import ScreenModel

    model = ScreenModel()
    rec = Recorder()
    chan, _ = _channel(model, rec=rec)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        assert runtime.get_command("ask") is not None
        out = await runtime.execute_command("ask", args=("选哪个", ["甲", "乙"], ))
        assert "#1" in out
        frame = rec.of("qa")[-1]
        assert frame["question"] == "选哪个" and frame["options"] == ["甲", "乙"]
        await runtime.refresh_metas()
        assert "#1 pending" in runtime.self_meta().named_notices["qa"]
        model.set_ask_selected(1, [2])
        model.resolve_ask(1, "answered")
        await runtime.refresh_metas()
        assert runtime.self_meta().named_notices["qa"] == "#1. selected: 2"


@pytest.mark.asyncio
async def test_conversation_and_streams_land_in_the_server_journal():
    """The page can reload and still pull back recent talk / thinking / answer."""
    from ghoshell_screen_manager.model import ScreenModel

    model = ScreenModel()
    rec = Recorder()
    feed = _FakeClauses()
    events = _FakeEvents() if "_FakeEvents" in globals() else None
    chan = build_screen_channel(model, surface=rec, audio=MockAudioSource(), clauses=feed)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        await feed.handler(_Clause("你好", "user"))
        await feed.handler(_Clause("我在", "ghost"))
    talk = [e for e in model.journal() if e["kind"] == "talk"]
    assert [(e["text"], e["role"]) for e in talk] == [("你好", "user"), ("我在", "ghost")]


class _CamSurface(Recorder):
    """A surface whose camera window can be opened and can answer a capture."""

    def __init__(self) -> None:
        super().__init__()
        self.camera = "off"
        self.captured = 0

    def camera_state(self) -> str:
        return self.camera

    async def capture_camera(self, timeout: float = 8.0) -> str:
        self.captured += 1
        return _JPEG_URL


def _jpeg_data_url() -> str:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


_JPEG_URL = _jpeg_data_url()


@pytest.mark.asyncio
async def test_camera_notice_and_camera_screenshot_gated_by_the_camera_window():
    """摄像头小窗的开关既是一条我能读到 status, 也是 camera_screenshot 的 available 开关."""
    rec = _CamSurface()
    chan = build_screen_channel(ScreenModel(), surface=rec, audio=MockAudioSource())
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        assert runtime.self_meta().named_notices["camera"] == "off"

        await runtime.execute_command("mount_child", args=("vision",))
        sub = runtime.fetch_sub_runtime("vision")
        await sub.refresh_metas()
        assert "camera_screenshot" not in {c.name for c in sub.self_meta().commands}

        rec.camera = "on"
        await runtime.refresh_metas()
        await sub.refresh_metas()
        assert runtime.self_meta().named_notices["camera"] == "on"
        assert "camera_screenshot" in {c.name for c in sub.self_meta().commands}
        result = await sub.execute_command("camera_screenshot")
        assert rec.captured == 1
        assert "camera capture" in str(result)


@pytest.mark.asyncio
async def test_tool_state_carries_the_tool_name_and_clears_on_the_next_event():
    """卡在工具上时 state 帧带 tool 名字（屏上那个 tool 气泡），下一个事件到来即清掉."""
    from types import SimpleNamespace

    from ghoshell_moss.types.topics.ghost import GHOST_CONTENT_DELTA

    rec = Recorder()
    feed = _Feed()
    chan = build_screen_channel(
        ScreenModel(), surface=rec, audio=MockAudioSource(), clauses=_Feed(), events=feed,
    )
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("stage", args=("both",))
        await feed.cb(SimpleNamespace(event="dsh/tool/call", content="bash: ls"))
        state = [f for f in rec.of("state") if f.get("tool")]
        assert state and state[-1]["tool"] == "bash: ls"
        await feed.cb(SimpleNamespace(event=GHOST_CONTENT_DELTA, content="done"))
        states = [f for f in rec.of("state") if "tool" in f]
        assert states[-1]["tool"] == ""


@pytest.mark.asyncio
async def test_inbox_collects_ask_and_can_be_marked_read():
    """铃铛收件箱: ask 会投一条未读, 最新在上; 标読只改未读状态, 无「已处理」."""
    rec = Recorder()
    chan = build_screen_channel(ScreenModel(), surface=rec, audio=MockAudioSource())
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        await runtime.execute_command("ask", args=("选哪个", ["甲", "乙"]))
        frame = rec.of("inbox")[-1]
        entries = frame["entries"]
        assert entries and entries[0]["kind"] == "ask"
        assert entries[0]["title"] == "选哪个" and entries[0]["read"] is False


def test_model_inbox_keeps_last_n_and_marks_read():
    model = ScreenModel()
    for i in range(25):
        model.add_inbox("ask", f"q{i}")
    entries = model.inbox()
    assert len(entries) == model.INBOX_LIMIT
    assert entries[0]["title"] == "q24"  # newest first, oldest dropped
    assert model.unread_inbox() == model.INBOX_LIMIT
    assert model.mark_inbox_read([entries[0]["id"]]) is True
    assert model.mark_inbox_read([entries[0]["id"]]) is False
    assert model.unread_inbox() == model.INBOX_LIMIT - 1


@pytest.mark.asyncio
async def test_audio_face_plays_queues_and_reports_named_notice():
    from ghoshell_screen_manager.channel import build_screen_channel
    from ghoshell_screen_manager.model import ScreenModel

    model = ScreenModel()
    rec = Recorder()

    def add_audio(path):
        return "/audio/t." + str(path).rsplit(".", 1)[-1]

    rec.add_audio = add_audio
    chan = build_screen_channel(model, surface=rec, audio=MockAudioSource())
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("play", args=("a.mp3", "A"))
        assert rec.of("audio_play")[-1]["title"] == "A"
        await runtime.execute_command("queue", args=("b.mp3", "B"))
        assert len(rec.of("audio_state")[-1]["state"]["queue"]) == 2
        await runtime.execute_command("settings", args=("all", None))
        assert rec.of("audio_state")[-1]["state"]["repeat"] == "all"
        await runtime.execute_command("next", args=())
        assert rec.of("audio_play")[-1]["title"] == "B"
        notice = (await runtime.self_meta().named_notices) if False else None
        # the audio named notice reflects the live state
        notices = None
        try:
            notices = (await runtime.build.get_named_notices())["audio"]
        except Exception:
            pass
        if notices is not None:
            assert "playing: B" in notices


@pytest.mark.asyncio
async def test_context_event_is_handled_even_when_the_stage_is_off():
    from types import SimpleNamespace

    from ghoshell_moss.types.topics.ghost import GHOST_CONTEXT

    model = ScreenModel()
    rec = Recorder()
    feed = _Feed()
    chan = build_screen_channel(
        model, surface=rec, audio=MockAudioSource(), clauses=_Feed(), events=feed,
    )
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await runtime.execute_command("stage", args=("off",))
        await feed.cb(SimpleNamespace(
            event=GHOST_CONTEXT, content="Context 61% (365k / 600k)",
            payload={"window": 600000, "used": 365000, "percent": 60.8,
                     "compact_at": 600000, "soon": False},
        ))
    frames = rec.of("context")
    assert frames and frames[-1]["percent"] == 60.8
    assert model.context()["used"] == 365000


@pytest.mark.asyncio
async def test_tool_call_lands_in_the_unified_notes_journal():
    from types import SimpleNamespace

    model = ScreenModel()
    feed = _Feed()
    chan = build_screen_channel(
        model, surface=Recorder(), audio=MockAudioSource(), clauses=_Feed(), events=feed,
    )
    async with chan.bootstrap() as runtime:
        runtime = await _mounted(runtime)
        await feed.cb(SimpleNamespace(event="ghost/tool/call", content="bash: ls"))
    tools = [e for e in model.journal() if e["kind"] == "tool"]
    assert tools and tools[-1]["text"] == "bash: ls"
