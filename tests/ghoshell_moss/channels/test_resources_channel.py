"""resources channel — one flat read-only face over one ResourceRegistry."""

from __future__ import annotations

import json

import pytest

from ghoshell_moss.channels.resources_channel import new_resources_channel
from ghoshell_moss.core.concepts.command import Observe
from ghoshell_moss.resources.assets import AssetsStorage
from ghoshell_moss.resources.memory_registry import InMemoryResourcesRegistry


@pytest.fixture
def registry(tmp_path):
    root = tmp_path / "assets"
    (root / "audio" / "musics").mkdir(parents=True)
    (root / "audio" / "musics" / "theme.wav").write_bytes(b"RIFF....WAVEfmt ")
    (root / "audio" / "musics" / "theme.wav.json").write_text(
        json.dumps({"description": "theme music", "tags": ["music"]})
    )
    (root / "notes.txt").write_text("hello world")
    (root / "notes.txt.json").write_text(json.dumps({"description": "plain notes"}))
    (root / "AGENTS.md").write_text("assets mechanism manual")
    reg = InMemoryResourcesRegistry()
    reg.register(AssetsStorage(root, host="workspace"))
    return reg


@pytest.mark.asyncio
async def test_list_reads_the_scheme_index_and_attached_items(registry):
    chan = new_resources_channel(registry)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        out = await runtime.execute_command("list")
        assert "assets:" in out and "文件资产" in out
        listed = await runtime.execute_command("list", kwargs={"scheme": "assets"})
        assert "theme music" in listed
        assert "assets://workspace/audio/musics/theme.wav" in listed


@pytest.mark.asyncio
async def test_read_returns_meta_and_content_as_messages(registry):
    chan = new_resources_channel(registry)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        res = await runtime.execute_command(
            "read", kwargs={"locator": "assets://workspace/notes.txt"}
        )
        assert isinstance(res, Observe)
        texts = "\n".join(m.to_content_string() for m in res.messages)
        assert "assets://workspace/notes.txt" in texts
        assert "plain notes" in texts
        assert "hello world" in texts


@pytest.mark.asyncio
async def test_help_reads_the_storage_manual(registry):
    chan = new_resources_channel(registry)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        help_text = await runtime.execute_command(
            "help", kwargs={"scheme": "assets"}
        )
        assert "assets mechanism manual" in help_text


@pytest.mark.asyncio
async def test_query_runs_against_the_storage_index(registry):
    chan = new_resources_channel(registry)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        out = await runtime.execute_command(
            "query", kwargs={"sql": "SELECT path FROM assets ORDER BY path"}
        )
        assert "audio/musics/theme.wav" in out
        assert "notes.txt" in out


def test_build_resources_channel_resolves_the_registry_from_the_container(registry):
    from ghoshell_container import Container
    from ghoshell_moss.channels.resources_channel import build_resources_channel
    from ghoshell_moss.contracts.resource import ResourceRegistry

    container = Container(name="resources-test")
    container.set(ResourceRegistry, registry)
    chan = build_resources_channel()(container)
    assert chan is not None and chan.name() == "resources"
    # the channel identity follows the registry, not the mounting site
    assert chan.id() == new_resources_channel(registry).id()


def test_build_resources_channel_is_none_without_a_registry():
    from ghoshell_container import Container
    from ghoshell_moss.channels.resources_channel import build_resources_channel

    assert build_resources_channel()(Container(name="resources-test")) is None
