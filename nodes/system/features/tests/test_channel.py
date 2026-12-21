import pytest

from ghoshell_features_node.channel import build_features_channel, snapshot

from fakes import FakeSurface, SignalRecorder


def _write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def features_dir(tmp_path):
    root = tmp_path / "features"
    _write(
        root / "workstreams/2026/12/alpha/FEATURE.md",
        "---\n"
        "title: Alpha Feature\n"
        "status: in-progress\n"
        "priority: P1\n"
        "created: 2026-12-01\n"
        "updated: 2026-12-20\n"
        "description: something being built\n"
        "---\n\n# Alpha\n\nbody text\n",
    )
    _write(
        root / "workstreams/2026/11/beta/FEATURE.md",
        "---\n"
        "title: Beta Feature\n"
        "status: completed\n"
        "created: 2026-11-01\n"
        "updated: 2026-11-20\n"
        "description: finished\n"
        "---\n\n# Beta\n",
    )
    _write(root / "workstreams/2026/12/alpha/design/notes.md", "design notes")
    _write(
        root / "stages/2026-12-x/STAGE.md",
        "---\nstatus: active\nperiod: 2026-12\n---\n",
    )
    _write(
        root / "regressions/existence/REGRESSION.md",
        "---\ntitle: Existence\nstatus: active\ndescription: reg check\n---\n",
    )
    _write(root / "SURFACE.md", "# Surface\n- item\n")
    return root


def _channel(features_dir):
    surf = FakeSurface()
    sig = SignalRecorder()
    chan = build_features_channel(features_dir, surface=surf, signaler=sig)
    return chan, surf, sig


@pytest.mark.asyncio
async def test_channel_exposes_commands(features_dir):
    chan, _, _ = _channel(features_dir)
    async with chan.bootstrap() as runtime:
        for name in (
            "list", "get", "read", "show", "stages", "regressions",
            "check", "surface", "create", "set_status",
        ):
            assert runtime.get_command(name) is not None, name


def test_snapshot_shape(features_dir):
    snap = snapshot(features_dir)
    assert snap["workspace"] == features_dir.parent.name
    names = {f["name"] for f in snap["features"]}
    assert names == {"alpha", "beta"}
    alpha = next(f for f in snap["features"] if f["name"] == "alpha")
    assert alpha["status"] == "in-progress"
    assert alpha["month"] == "12"
    assert alpha["progress"] == 0
    beta = next(f for f in snap["features"] if f["name"] == "beta")
    assert beta["progress"] == 100
    assert len(snap["stages"]) == 1
    assert len(snap["regressions"]) == 1
    assert snap["counts"]["in-progress"] == 1
    assert snap["counts"]["completed"] == 1


@pytest.mark.asyncio
async def test_list_get_read(features_dir):
    chan, _, _ = _channel(features_dir)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("list", args=("", True))
        assert "alpha" in out and "beta" in out
        out = await runtime.execute_command("get", args=("alpha",))
        assert "Alpha Feature" in out and "design/notes.md" in out
        out = await runtime.execute_command("read", args=("alpha",))
        assert "body text" in out
        out = await runtime.execute_command("read", args=("alpha", "design/notes.md"))
        assert "design notes" in out
        out = await runtime.execute_command("read", args=("alpha", "../beta/FEATURE.md"))
        assert "escapes" in out
        out = await runtime.execute_command("stages")
        assert "2026-12-x" in out
        out = await runtime.execute_command("regressions")
        assert "existence" in out
        out = await runtime.execute_command("check")
        assert "alpha" in out and "beta" not in out
        out = await runtime.execute_command("surface")
        assert "Surface" in out


@pytest.mark.asyncio
async def test_create_and_set_status(features_dir):
    chan, surf, _ = _channel(features_dir)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("create", args=("gamma",))
        assert "created" in out
        assert (features_dir / "workstreams").glob("**/gamma/FEATURE.md")
        out = await runtime.execute_command("set_status", args=("gamma", "completed", "done"))
        assert "completed" in out
        meta = snapshot(features_dir)["features"]
        gamma = next(f for f in meta if f["name"] == "gamma")
        assert gamma["status"] == "completed"
        assert surf.of("state")
        out = await runtime.execute_command("set_status", args=("missing", "completed"))
        assert "not found" in out


@pytest.mark.asyncio
async def test_surface_actions_become_detail_and_signals(features_dir):
    chan, surf, sig = _channel(features_dir)
    await surf.on_action({"type": "user.action", "action": "select", "name": "alpha"})
    details = surf.of("detail")
    assert details and details[-1]["exists"] is True
    assert "body text" in details[-1]["content"]
    await surf.on_action({"type": "user.action", "action": "set_status",
                          "name": "alpha", "status": "completed"})
    assert sig.signals
    await surf.on_action({"type": "user.action", "action": "confirm", "name": "alpha"})
    assert len(sig.signals) == 2


@pytest.mark.asyncio
async def test_surface_actions_read_the_selected_file(features_dir):
    chan, surf, _ = _channel(features_dir)
    await surf.on_action({"type": "user.action", "action": "select", "name": "alpha"})
    assert surf.of("detail")[-1]["file"] == "FEATURE.md"
    assert "body text" in surf.of("detail")[-1]["content"]

    await surf.on_action({"type": "user.action", "action": "select",
                          "name": "alpha", "file": "design/notes.md"})
    d = surf.of("detail")[-1]
    assert d["file"] == "design/notes.md"
    assert "design notes" in d["content"]

    await surf.on_action({"type": "user.action", "action": "select",
                          "name": "alpha", "file": "../beta/FEATURE.md"})
    d = surf.of("detail")[-1]
    assert d["content"] == ""
    assert "escapes" in (d.get("file_error") or "")


@pytest.mark.asyncio
async def test_show_points_the_surface_at_a_workstream(features_dir):
    chan, surf, _ = _channel(features_dir)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("show", args=("alpha",))
        assert out == "showing alpha / FEATURE.md on the web surface"
        d = surf.of("detail")[-1]
        assert d["name"] == "alpha"
        assert d["file"] == "FEATURE.md"
        assert "body text" in d["content"]

        out = await runtime.execute_command("show", args=("alpha", "design/notes.md"))
        assert out == "showing alpha / design/notes.md on the web surface"
        d = surf.of("detail")[-1]
        assert d["file"] == "design/notes.md"
        assert "design notes" in d["content"]

        out = await runtime.execute_command("show", args=("missing",))
        assert "not found" in out
        assert surf.of("detail")[-1]["exists"] is False

        out = await runtime.execute_command("show", args=("alpha", "../beta/FEATURE.md"))
        assert "escapes" in out


@pytest.mark.asyncio
async def test_show_without_surface(features_dir):
    chan = build_features_channel(features_dir)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("show", args=("alpha",))
        assert "no web surface" in out
