"""Dolores ghost_home 认知场骨架测试 — 场装配的协议承诺, 与 ghost 运行时无关.

被装配的是 Dolores 包里随包分发的 stubs 树; 这里验的是 ground 的机制, 不是 ghost.
- root 场只渲染 ``imports`` 点名的认知子场, 不穿透进子件内部
- existence 场是「一张脸」: 子文档融进 GROUND.md 的一级节, 不再 @ 装载兄弟文件
- journal 是目录标记, 不是认知场: 它不出现在 root 的渲染里, 单独 render 时给出共享轨迹说明

装配的是这棵树的**副本**: 渲染可能跑 pin, 直接渲染包内的树等于把源码树写脏 ——
那是测试的错, 不是 pin 的错.
"""

import asyncio
import shutil
from importlib.resources import files
from pathlib import Path

import pytest

from ghoshell_moss.ground import DefaultGroundSet

# 被测的桩树住在 dolores 包里; 测试自己的地址说明不了它在哪.
STUBS = Path(str(files("ghoshell_moss.ghosts.dolores"))) / "stubs"


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def stub_tree(tmp_path: Path) -> Path:
    """The packaged skeleton, copied — the only tree a test may render."""
    dest = tmp_path / "stubs"
    shutil.copytree(STUBS, dest)
    return dest


class TestRootGroundDisclosure:
    def test_renders_imported_subfields_only(self, stub_tree: Path):
        """root 场只渲染 imports 点名的认知子场; journal 是目录, 不是场."""

        async def scenario():
            return await DefaultGroundSet(root=stub_tree).render()

        text = run(scenario())
        assert 'name="existence"' in text
        assert 'name="people"' in text
        assert 'name="skills"' in text
        assert 'name="works"' in text
        assert 'name="world"' in text
        # journal 已从认知面摘除: 它仍是目录, 但不作为子场渲染.
        assert 'name="journal"' not in text
        # startup 是操作性的, 不进面.
        assert 'name="startup"' not in text
        # root 不穿透进 people 子场, 不披露具体人物.
        assert "thirdgerb" not in text


class TestExistenceGroundDisclosure:
    def test_face_is_one_document_with_section_placeholders(self, stub_tree: Path):
        """existence 场: 一张脸(GROUND.md)带六个一级节占位; 旧代 @ 装载的兄弟文档不在种子里."""

        async def scenario():
            return await DefaultGroundSet(root=stub_tree / "existence").render()

        text = run(scenario())
        for section in (
            "## Identity", "## Purpose", "## Values",
            "## Style", "## Commitments", "## Conditions",
        ):
            assert section in text
        assert "@purpose.md" not in text
        assert not (stub_tree / "existence" / "identity.md").exists()
        assert not (stub_tree / "existence" / "behaviors.md").exists()

    def test_each_field_seed_ships_its_own_law(self, stub_tree: Path):
        """每个 seed 场都有一份自己的 AGENTS.md 首稿, 并提示自己可改."""
        for field in ("", "existence", "people", "skills", "works", "world", "nodes"):
            law = stub_tree / field / "AGENTS.md"
            assert law.is_file(), f"missing AGENTS.md at {field or 'root'}"
            text = law.read_text(encoding="utf-8")
            assert "amend" in text.lower()


class TestJournalGroundMarker:
    def test_journal_is_a_directory_marker_not_a_field(self, stub_tree: Path):
        """journal/GROUND.md 只说明目录与共享轨迹; 它不是 root 认知面的一部分."""

        marker = run(DefaultGroundSet(root=stub_tree / "journal").render())
        assert "Ghost 所有 Session 共享的轨迹" in marker

        root = run(DefaultGroundSet(root=stub_tree).render())
        assert 'name="journal"' not in root
