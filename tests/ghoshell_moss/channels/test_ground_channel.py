"""Tests for ground_channel — 一个 home 一条命令.

测的是 channel 对协议的唯一增量承诺: 把「某个位置的渲染」推进 ghost 的活上下文.
命令面只有 `render`; 编辑归文件工具, 发现归 GROUND.md 自己, 边界归 home.
"""

from __future__ import annotations

import pytest

from ghoshell_moss.channels.ground_channel import new_ground_channel


@pytest.fixture
def home(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "hot.py").write_text("def hot():\n    return 1\n")
    (tmp_path / "GROUND.md").write_text(
        "---\n"
        "name: test\n"
        "pins:\n"
        "- label: hot\n"
        "  verb: file\n"
        "  arguments:\n"
        "    path: data/hot.py\n"
        "  description: hot spot\n"
        "---\n"
        "\n"
        "# Test Ground\n"
        "body line\n",
        encoding="utf-8",
    )
    return tmp_path


def _chan(home, **kw):
    return new_ground_channel(home, **kw)


@pytest.mark.asyncio
async def test_exposes_exactly_one_command(home):
    """命令面就是一个 render —— 其余能力各有其主 (文件工具 / 协议本身)."""
    chan = _chan(home)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()
    assert {c.name for c in meta.commands} == {"render"}


@pytest.mark.asyncio
async def test_render_defaults_to_the_home_root(home):
    chan = _chan(home)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("render")
    assert 'name="test"' in out
    assert "body line" in out


@pytest.mark.asyncio
async def test_render_a_subdirectory_walks(home):
    (home / "data" / "inner").mkdir()
    chan = _chan(home)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("render", kwargs={"path": "data/inner"})
    assert "<cwd" in out
    assert "body line" not in out


@pytest.mark.asyncio
async def test_render_full_keeps_the_body_at_a_subdirectory(home):
    """full=True 是 walk 的替代面: 子目录仍拿到正文, $CWD 指子目录 (SPEC §6.3.2)."""
    (home / "data" / "inner").mkdir()
    chan = _chan(home)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command(
            "render", kwargs={"path": "data/inner", "full": True}
        )
    assert 'body line' in out
    assert f'<cwd path="{(home / "data" / "inner").resolve()}"/>' in out


@pytest.mark.asyncio
async def test_render_outside_the_home_is_an_error_face(home):
    """边界是这个 home: 越界不是一个空结果, 而是一句说清楚的话."""
    chan = _chan(home)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("render", kwargs={"path": "../.."})
    assert 'status="error"' in out
    assert "outside boundary" in out


@pytest.mark.asyncio
async def test_render_through_a_template(home):
    templates = home / ".grounds"
    templates.mkdir()
    (templates / "lens.md").write_text("---\nname: lens\n---\n\nLENS BODY\n", encoding="utf-8")
    chan = _chan(home)
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("render", kwargs={"template": "lens"})
    assert "LENS BODY" in out
    assert "body line" not in out


@pytest.mark.asyncio
async def test_instruction_names_the_home(home):
    chan = _chan(home)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()
    assert str(home.resolve()) in (meta.instruction or "")


def test_one_home_one_channel_id(home):
    """The id is the permission boundary: same root, same channel; another root, another one."""
    same = _chan(home)
    again = _chan(home)
    other = _chan(home / "data")
    assert same.id() == again.id()
    assert same.id() != other.id()


def test_the_boundary_is_a_policy_not_an_identity(home):
    """A narrower walk on the same home is still the same channel; the first mount wins."""
    default = _chan(home)
    bounded = _chan(home, boundary=home / "data")
    assert default.id() == bounded.id()


@pytest.mark.asyncio
async def test_a_default_template_is_used_only_without_an_own_ground(home):
    templates = home / ".grounds"
    templates.mkdir()
    (templates / "desk.md").write_text("---\nname: desk\n---\n\nDESK TEMPLATE\n", encoding="utf-8")
    desk = home / "desk"
    desk.mkdir()
    chan = new_ground_channel(desk, boundary=home, template="desk")

    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("render")

    assert "DESK TEMPLATE" in out

    (desk / "GROUND.md").write_text("---\nname: own\n---\n\nOWN FACE\n", encoding="utf-8")
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("render")

    assert "OWN FACE" in out
    assert "DESK TEMPLATE" not in out


@pytest.mark.asyncio
async def test_an_explicit_template_is_always_full(home):
    templates = home / ".grounds"
    templates.mkdir()
    (templates / "lens.md").write_text("---\nname: lens\n---\n\nLENS BODY\n", encoding="utf-8")
    desk = home / "desk"
    desk.mkdir()
    chan = new_ground_channel(home)

    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command(
            "render", kwargs={"path": "desk", "template": "lens"},
        )

    assert "LENS BODY" in out
