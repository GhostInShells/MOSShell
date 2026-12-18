"""Tests for _render.py — budget truncation, human-readable sizes,
multi-file frontmatter, result blocks.
"""

import asyncio
from pathlib import Path

import pytest

from ghoshell_moss.ground._addr import Anchor
from ghoshell_moss.ground._render import (
    _apply_budget,
    _build_content_with_at,
    _content_file,
    _content_frontmatter,
    _content_glob,
    _content_ls,
    _fmt_size,
)
from ghoshell_moss.ground._hash import Observation
from ghoshell_moss.ground.contract import (
    FileArguments,
    FilePin,
    FrontmatterArguments,
    FrontmatterPin,
    GlobArguments,
    GlobPin,
    ContentArguments,
    ContentPin,
    LsArguments,
    LsPin,
)


def run(coro):
    return asyncio.run(coro)


# -- size formatting -------------------------------------------------------


class TestFmtSize:
    def test_bytes(self):
        assert _fmt_size(0) == "0B"
        assert _fmt_size(500) == "500B"
        assert _fmt_size(1023) == "1023B"

    def test_kilobytes(self):
        assert _fmt_size(1024) == "1K"
        assert _fmt_size(1536) == "2K"
        assert _fmt_size(1024 * 50) == "50K"

    def test_megabytes(self):
        assert _fmt_size(1024 * 1024) == "1.0M"
        assert _fmt_size(int(1.5 * 1024 * 1024)) == "1.5M"

    def test_gigabytes(self):
        assert _fmt_size(1024 * 1024 * 1024) == "1.0G"


# -- budget truncation -----------------------------------------------------


class TestApplyBudget:
    def test_no_budget(self):
        assert _apply_budget("hello world", None) == "hello world"

    def test_within_budget(self):
        assert _apply_budget("short", budget=100) == "short"

    def test_exceeds_budget(self):
        result = _apply_budget("hello world!", budget=8)
        assert result == "hello wo\n[truncated at 8 chars, 4 omitted]"

    def test_exact_budget(self):
        result = _apply_budget("12345678", budget=8)
        assert result == "12345678"


# -- glob content (size formatting, no mtime) ------------------------------


class TestContentGlob:
    @pytest.fixture
    def anchor(self, tmp_path):
        # create test files
        (tmp_path / "a.py").write_text("x")
        (tmp_path / "b.py").write_text("y" * 100)
        return Anchor(ground=tmp_path, cwd=tmp_path)

    def test_no_mtime_in_output(self, anchor):
        pin = GlobPin(label="g", arguments=GlobArguments(path="*.py"))
        result = _content_glob(pin, anchor)
        assert "mtime" not in result
        assert "B" in result or "K" in result

    def test_limit_truncation(self, anchor):
        pin = GlobPin(label="g", arguments=GlobArguments(path="*.py", limit=1))
        result = _content_glob(pin, anchor)
        assert "showing 1 of 2" in result

    def test_no_matches(self, anchor):
        pin = GlobPin(label="g", arguments=GlobArguments(path="*.rs"))
        result = _content_glob(pin, anchor)
        assert result == "(no matches)"


# -- ls content ------------------------------------------------------------


class TestContentLs:
    @pytest.fixture
    def anchor(self, tmp_path):
        (tmp_path / "a.md").write_text("a")
        (tmp_path / ".ghost.log").write_text("noise")
        (tmp_path / ".moss").mkdir()
        (tmp_path / ".moss" / "b.log").write_text("noise")
        return Anchor(ground=tmp_path, cwd=tmp_path)

    def test_ignore_filters_files_and_dirs(self, anchor):
        from pathspec import PathSpec

        spec = PathSpec.from_lines("gitignore", [".moss/", "*.log"])
        pin = LsPin(label="ls", arguments=LsArguments(path=".", depth=2))
        result = _content_ls(pin, anchor, ignore=spec)
        assert "a.md" in result
        assert ".ghost.log" not in result
        assert ".moss" not in result

    def test_no_ignore_lists_everything(self, anchor):
        pin = LsPin(label="ls", arguments=LsArguments(path=".", depth=2))
        result = _content_ls(pin, anchor, ignore=None)
        assert ".ghost.log" in result
        assert ".moss" in result


# -- frontmatter pattern mode ----------------------------------------------


class TestContentFrontmatterPattern:
    @pytest.fixture
    def anchor(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        (tmp_path / "a" / "GROUND.md").write_text(
            "---\n$id: moss:a\nlabel: A\n---\n\nbody a\n"
        )
        (tmp_path / "b" / "GROUND.md").write_text(
            "---\n$id: moss:b\nlabel: B\n---\n\nbody b\n"
        )
        return Anchor(ground=tmp_path, cwd=tmp_path)

    def test_pattern_renders_multiple(self, anchor):
        pin = FrontmatterPin(
            label="children", arguments=FrontmatterArguments(path="*/GROUND.md")
        )
        result = _content_frontmatter(pin, anchor)
        assert "moss:a" in result
        assert "moss:b" in result

    def test_pattern_limit(self, anchor):
        pin = FrontmatterPin(
            label="children",
            arguments=FrontmatterArguments(path="*/GROUND.md", limit=1),
        )
        result = _content_frontmatter(pin, anchor)
        assert "showing 1 of 2" in result

    def test_pattern_budget_truncation(self, anchor):
        pin = FrontmatterPin(
            label="children",
            arguments=FrontmatterArguments(path="*/GROUND.md", budget=60),
        )
        result = _content_frontmatter(pin, anchor)
        assert len(result) <= 100  # budget + truncation marker

    def test_pattern_no_matches(self, anchor):
        pin = FrontmatterPin(
            label="none", arguments=FrontmatterArguments(path="*/nonexistent.md")
        )
        result = _content_frontmatter(pin, anchor)
        assert result == "(no matches)"

    def test_pattern_keys_filter(self, anchor):
        pin = FrontmatterPin(
            label="ids",
            arguments=FrontmatterArguments(path="*/GROUND.md", keys=["$id"]),
        )
        result = _content_frontmatter(pin, anchor)
        assert "$id: moss:a" in result
        assert "label" not in result


# -- single-file frontmatter -----------------------------------------------


class TestContentFrontmatterSingle:
    @pytest.fixture
    def anchor(self, tmp_path):
        (tmp_path / "test.md").write_text(
            "---\n$id: x\nlabel: X\n---\n\nbody here\n"
        )
        return Anchor(ground=tmp_path, cwd=tmp_path)

    def test_single_file(self, anchor):
        pin = FrontmatterPin(
            label="fm", arguments=FrontmatterArguments(path="test.md")
        )
        result = _content_frontmatter(pin, anchor)
        assert "$id: x" in result
        assert "body here" not in result  # body excluded

    def test_keys_filter_single(self, anchor):
        pin = FrontmatterPin(
            label="fm", arguments=FrontmatterArguments(path="test.md", keys=["$id"])
        )
        result = _content_frontmatter(pin, anchor)
        assert "$id: x" in result
        assert "label" not in result

    def test_no_frontmatter(self, anchor, tmp_path):
        (tmp_path / "plain.md").write_text("just text")
        pin = FrontmatterPin(
            label="fm", arguments=FrontmatterArguments(path="plain.md")
        )
        result = _content_frontmatter(pin, anchor)
        assert "error" in result


# -- content pin rendering ------------------------------------------------------


class TestContentPinRender:
    """content pin — 文件名向上收集, root-first, 一层 @-展开, 截断."""

    def _tree(self, tmp_path) -> Path:
        (tmp_path / "CLAUDE.md").write_text("# root\n\nroot body\n")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "CLAUDE.md").write_text("# sub\n\nsub body\n")
        return tmp_path.resolve()

    def test_at_root_renders_only_root(self, tmp_path):
        root = self._tree(tmp_path)
        anchor = Anchor(ground=root, cwd=root)
        pin = ContentPin(label="l", arguments=ContentArguments(filename="CLAUDE.md"))
        out = _build_content_with_at(pin, anchor)[0]
        assert "-- CLAUDE.md" in out
        assert "root body" in out
        assert "sub body" not in out

    def test_walk_renders_root_first_chain(self, tmp_path):
        root = self._tree(tmp_path)
        anchor = Anchor(ground=root, cwd=root / "sub")
        pin = ContentPin(label="l", arguments=ContentArguments(filename="CLAUDE.md"))
        out = _build_content_with_at(pin, anchor)[0]
        # 父级向下: root 块在前, cwd 块在后
        assert out.index("-- CLAUDE.md") < out.index("-- sub/CLAUDE.md")
        assert "root body" in out
        assert "sub body" in out

    def test_no_matching_file(self, tmp_path):
        root = self._tree(tmp_path)
        anchor = Anchor(ground=root, cwd=root)
        pin = ContentPin(label="l", arguments=ContentArguments(filename="AGENT.md"))
        assert _build_content_with_at(pin, anchor)[0] == "(no files)"

    def test_one_level_at_expansion(self, tmp_path):
        root = tmp_path.resolve()
        (root / "CLAUDE.md").write_text("# root\n\nsee @notes.md here\n")
        (root / "notes.md").write_text("NOTES CONTENT\n")
        anchor = Anchor(ground=root, cwd=root)
        pin = ContentPin(label="l", arguments=ContentArguments(filename="CLAUDE.md"))
        # @-ref 在 children 里, 不在 content 里展开
        content, children = _build_content_with_at(pin, anchor)
        assert "@notes.md" in content
        assert any("NOTES CONTENT" in c.content for c in children)

    def test_lines_cap(self, tmp_path):
        from ghoshell_moss.ground._render import render_position

        (tmp_path / "GROUND.md").write_text(
            "---\nname: g\npins:\n- label: l\n  verb: content\n"
            "  arguments:\n    filename: CLAUDE.md\n    lines: 2\n---\n\nbody\n"
        )
        (tmp_path / "CLAUDE.md").write_text("l1\nl2\nl3\nl4\n")
        out = asyncio.run(render_position(tmp_path, boundary=tmp_path))
        assert "[truncated at 2 lines, 3 omitted]" in out

    def test_budget_cap(self, tmp_path):
        from ghoshell_moss.ground._render import render_position

        (tmp_path / "GROUND.md").write_text(
            "---\nname: g\npins:\n- label: l\n  verb: content\n"
            "  arguments:\n    filename: CLAUDE.md\n    budget: 30\n---\n\nbody\n"
        )
        (tmp_path / "CLAUDE.md").write_text("a" * 100)
        out = asyncio.run(render_position(tmp_path, boundary=tmp_path))
        assert "[truncated at 30 chars, 83 omitted]" in out

    def test_walk_expands_positional_and_folds_ground_pins(self, tmp_path):
        """walk 面: $CWD/内容 pin 展开, $GROUND 锚的 pin 折叠成 TOC (SPEC §6.3)."""
        from ghoshell_moss.ground._render import render_position

        root = tmp_path.resolve()
        (root / "GROUND.md").write_text(
            "---\nname: g\npins:\n"
            "- label: here\n  verb: file\n  arguments:\n    path: $CWD/CLAUDE.md\n"
            "- label: rootonly\n  verb: file\n  arguments:\n    path: GROUND.md\n"
            "---\n\nbody\n"
        )
        (root / "CLAUDE.md").write_text("# root content\n")
        (root / "sub").mkdir()
        (root / "sub" / "CLAUDE.md").write_text("# sub content\n")

        out = asyncio.run(render_position(root / "sub", boundary=root))

        assert "# sub content" in out          # positional pin 展开
        assert "<folded>" in out
        assert 'label="rootonly"' in out        # 场锚 pin 只留一行
        assert "<body>" not in out              # walk 不重发正文


def test_render_position_full_face_at_a_subdirectory_keeps_body(tmp_path):
    """full face: 子目录仍渲染所属场的正文和全部 pins, $CWD 指子目录 (SPEC §6.3.2)."""
    from ghoshell_moss.ground._render import render_position

    root = tmp_path.resolve()
    (root / "GROUND.md").write_text(
        "---\nname: g\npins:\n"
        "- label: here\n  verb: file\n  arguments:\n    path: $CWD/CLAUDE.md\n"
        "- label: rootonly\n  verb: file\n  arguments:\n    path: GROUND.md\n"
        "---\n\nROOT BODY\n"
    )
    (root / "CLAUDE.md").write_text("# root content\n")
    (root / "sub").mkdir()
    (root / "sub" / "CLAUDE.md").write_text("# sub content\n")

    out = asyncio.run(render_position(root / "sub", boundary=root, full=True))

    assert "ROOT BODY" in out
    assert f'<cwd path="{(root / "sub").resolve()}"/>' in out
    assert "# sub content" in out
    assert 'label="rootonly"' in out
    assert "<folded>" not in out              # 全部 pins 展开


def test_render_position_full_template_at_a_subdirectory(tmp_path):
    """full + template: 子目录渲染 template 的整张脸, 不再是 walk (SPEC §6.3.2)."""
    from ghoshell_moss.ground._render import render_position

    root = tmp_path.resolve()
    (root / "GROUND.md").write_text("---\nname: root\n---\n\nROOT BODY\n")
    templates = root / ".grounds"
    templates.mkdir()
    (templates / "lens.md").write_text("---\nname: lens\n---\n\nLENS BODY\n")
    (root / "sub").mkdir()

    walk = asyncio.run(render_position(root / "sub", boundary=root, template="lens"))
    full = asyncio.run(
        render_position(root / "sub", boundary=root, template="lens", full=True)
    )

    assert "LENS BODY" not in walk
    assert "LENS BODY" in full
    # A template face at a position with no own ground targets the position itself:
    # the ancestor ground lends neither path nor name nor a <cwd> line.
    assert f'<ground path="{(root / "sub").resolve()}" name="template render"' in full
    assert 'name="root"' not in full
    assert "<cwd " not in full
    assert 'template="' in full
    assert "ROOT BODY" not in full


def test_render_position_full_without_ground_or_template_stays_empty(tmp_path):
    """full 不凭空造脸: 没有 ground / template 时仍然是 status=empty."""
    from ghoshell_moss.ground._render import render_position

    (tmp_path / "sub").mkdir()

    out = asyncio.run(render_position(tmp_path / "sub", boundary=tmp_path, full=True))

    assert 'status="empty"' in out


# -- frame rendering (integration) -----------------------------------------


class TestFrameBudget:
    def test_file_pin_truncated_in_frame(self, tmp_path):
        from ghoshell_moss.ground._render import render_position

        (tmp_path / "readme.md").write_text("# Hello\n\nThis is a test file.\n" * 100)
        (tmp_path / "GROUND.md").write_text(
            "---\nname: g\npins:\n- label: readme\n  verb: file\n"
            "  arguments:\n    path: readme.md\n    budget: 50\n---\n\nbody\n"
        )
        out = asyncio.run(render_position(tmp_path, boundary=tmp_path))
        assert "[truncated at 50 chars, 2950 omitted]" in out


# -- position rendering (SPEC 0.3.0) -----------------------------------------


def _write_ground(root: Path, text: str) -> None:
    (root / "GROUND.md").write_text(text, encoding="utf-8")


def test_render_position_honors_ground_ignore(tmp_path: Path):
    """ground 级的 ignore 必须真的生效 —— 这是渲染路径里唯一会构造 PathSpec 的
    分支, 一个只在 TYPE_CHECKING 里导入的 PathSpec 曾在这里抛 NameError。"""
    from ghoshell_moss.ground._render import render_position

    (tmp_path / "seen.txt").write_text("x", encoding="utf-8")
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "hidden.txt").write_text("y", encoding="utf-8")
    _write_ground(
        tmp_path,
        "---\nname: g\nignore:\n- secret/\npins:\n"
        "- label: all\n  verb: glob\n  arguments:\n    path: '**/*'\n---\n\nbody\n",
    )

    out = asyncio.run(render_position(tmp_path, boundary=tmp_path))

    assert "seen.txt" in out
    assert "hidden.txt" not in out


def test_render_position_renders_only_imported_directories(tmp_path: Path):
    """`imports` 点名的目录被渲染, 未点名的不出现 (SPEC §3.1/§6.6)."""
    from ghoshell_moss.ground._render import render_position

    for name in ("shown", "hidden"):
        child = tmp_path / name
        child.mkdir()
        _write_ground(child, f"---\nname: {name}\n---\n\n{name} body\n")
    _write_ground(
        tmp_path,
        "---\nname: root\nimports:\n- shown\n---\n\nroot body\n",
    )

    out = asyncio.run(render_position(tmp_path, boundary=tmp_path))

    assert 'name="shown"' in out
    assert 'name="hidden"' not in out


def test_render_position_walk_face_has_cwd_and_no_body(tmp_path: Path):
    """walk 面: 位置在场内子目录, 出 <cwd>, 不出 body (SPEC §6.3)."""
    from ghoshell_moss.ground._render import render_position

    inner = tmp_path / "inner"
    inner.mkdir()
    _write_ground(tmp_path, "---\nname: root\n---\n\nROOT BODY\n")

    out = asyncio.run(render_position(inner, boundary=tmp_path))

    assert f'<cwd path="{inner.resolve()}"/>' in out
    assert "ROOT BODY" not in out


def test_render_position_cycle_is_a_result_not_a_hang(tmp_path: Path):
    """A imports B, B imports A: 环渲染成 truncated, 不是无限递归 (SPEC §6.6)."""
    from ghoshell_moss.ground._render import render_position

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _write_ground(a, "---\nname: a\nimports:\n- ../b\n---\n\na\n")
    _write_ground(b, "---\nname: b\nimports:\n- ../a\n---\n\nb\n")

    out = asyncio.run(render_position(a, boundary=tmp_path))

    assert 'reason="cycle"' in out


def test_walk_face_does_not_render_imports(tmp_path: Path):
    """imports 是 GROUND.md 所在目录的机制, walk 面不重画它 (SPEC §6.3)."""
    from ghoshell_moss.ground._render import render_position

    child = tmp_path / "child"
    child.mkdir()
    _write_ground(child, "---\nname: child\n---\n\nchild body\n")
    _write_ground(tmp_path, "---\nname: root\nimports:\n- child\n---\n\nroot body\n")

    inside = child / "deeper"
    inside.mkdir()
    out = asyncio.run(render_position(inside, boundary=tmp_path))

    assert "<imports>" not in out
    assert 'name="child"' in out  # header 仍是 child 这个场的身份


def test_importing_a_plain_directory_terminates(tmp_path: Path):
    """imports 点名一个不是场的子目录 → 它是 walk 面, 不带 imports, 不成环.

    回归: 只按"场"判环时, 这条路径会把父场的 imports 无限重放 (SPEC §6.6).
    """
    from ghoshell_moss.ground._render import render_position

    (tmp_path / "plain" / "inner").mkdir(parents=True)
    _write_ground(tmp_path, "---\nname: root\nimports:\n- plain\n---\n\nroot\n")

    out = asyncio.run(render_position(tmp_path, boundary=tmp_path))

    assert out.count("<ground ") == 2  # root + plain 的 walk 面, 仅此而已
    assert 'reason="cycle"' not in out
    assert f'<cwd path="{(tmp_path / "plain").resolve()}"/>' in out


def _body_of(out: str) -> str:
    return out.split("<body>", 1)[1].split("</body>", 1)[0]


def test_the_budget_counts_content_not_the_container(tmp_path: Path):
    """预算是内容字符: 标签、属性、缩进都不占额度 (SPEC §7.2).

    同样的额度下, 容器再长也挤不掉内容 —— 这一面交付的字节会超过额度, 超出的全是容器。
    """
    from ghoshell_moss.ground._render import RenderLimits, render_position

    for name in ("a", "b", "c"):
        child = tmp_path / name
        child.mkdir()
        _write_ground(child, f"---\nname: {name}\n---\n\n{name * 400}\n")
    _write_ground(
        tmp_path,
        "---\nname: root\nimports:\n- a\n- b\n- c\n---\n\nroot body\n",
    )

    limit = 1500
    out = asyncio.run(
        render_position(
            tmp_path, boundary=tmp_path, limits=RenderLimits(chars=limit)
        )
    )

    assert 'reason="budget"' not in out  # 内容 9 + 3×400 = 1209, 装得下
    assert len(out) > limit  # 交付的字节确实超了 —— 超出的都是容器


def test_ground_declares_its_own_content_budget(tmp_path: Path):
    """预算写在 GROUND.md 自己身上 — 声明多少内容就交付多少, 渲染器默认只是兜底 (SPEC §7.2)."""
    from ghoshell_moss.ground._render import render_position

    _write_ground(
        tmp_path,
        "---\nname: small\nbudget: 300\n---\n\n" + "word " * 200 + "\n",
    )

    out = asyncio.run(render_position(tmp_path, boundary=tmp_path))

    assert len(_body_of(out)) == 300
    assert 'chars="999"' in out  # "word " * 200 去掉行尾空白
    assert 'omitted="699"' in out


def test_truncation_keeps_the_head_of_the_content_and_says_what_it_dropped(tmp_path: Path):
    """截断不是丢弃: 留前缀, 并说出原本要交付多少、砍了多少 (SPEC §7.2)."""
    from ghoshell_moss.ground._render import render_position

    body = "x" * 600
    _write_ground(tmp_path, f"---\nname: small\nbudget: 300\n---\n\n{body}\n")

    out = asyncio.run(render_position(tmp_path, boundary=tmp_path))

    assert _body_of(out) == "x" * 300
    assert 'chars="600"' in out
    assert 'omitted="300"' in out


def test_a_deep_path_does_not_eat_the_body(tmp_path: Path):
    """深路径的头曾经吃光小预算, 让整张脸渲染成一个字符都没有 (SPEC §7.2).

    这是真机形状: branch ground 的路径很深, 声明 1200, 正文 1000 —— 头再长也不该挤掉正文。
    """
    from ghoshell_moss.ground._render import render_position

    deep = tmp_path / ("d" * 60) / "branches" / ("b" * 34)
    deep.mkdir(parents=True)
    _write_ground(
        deep,
        "---\nname: branch ground\nbudget: 1200\n---\n\n" + "face " * 200 + "\n",
    )

    out = asyncio.run(render_position(deep, boundary=tmp_path))

    assert 'reason="budget"' not in out
    assert "face face" in out


def test_explicit_limits_never_exceed_the_declared_budget(tmp_path: Path):
    """调用方传上限时与声明取小: 两条上限同时生效."""
    from ghoshell_moss.ground._render import RenderLimits, render_position

    _write_ground(
        tmp_path,
        "---\nname: small\nbudget: 300\n---\n\n" + "word " * 200 + "\n",
    )

    wider = asyncio.run(
        render_position(
            tmp_path, boundary=tmp_path, limits=RenderLimits(chars=9000)
        )
    )
    assert len(_body_of(wider)) == 300

    tighter = asyncio.run(
        render_position(
            tmp_path, boundary=tmp_path, limits=RenderLimits(chars=400)
        )
    )
    assert len(_body_of(tighter)) == 300


def test_render_and_measure_speaks_the_budget_s_own_unit(tmp_path: Path):
    """调用方拿到的数字是内容字符 — 与声明的预算同一把尺子, 不是交付字节."""
    from ghoshell_moss.ground._render import render_and_measure

    body = "hello ground"
    _write_ground(tmp_path, f"---\nname: measured\n---\n\n{body}\n")

    text, content = asyncio.run(render_and_measure(tmp_path, boundary=tmp_path))

    assert content == len(body)
    assert len(text) > content  # 容器不计入这个数


def test_a_ground_without_a_declaration_falls_back_to_the_default(tmp_path: Path):
    """没声明 → 渲染器默认值兜底, 不是无限."""
    from ghoshell_moss.ground._render import DEFAULT_RENDER_CHARS, render_position

    _write_ground(tmp_path, "---\nname: bare\n---\n\nbody\n")

    out = asyncio.run(render_position(tmp_path, boundary=tmp_path))

    assert len(out) < DEFAULT_RENDER_CHARS
    assert 'reason="budget"' not in out
