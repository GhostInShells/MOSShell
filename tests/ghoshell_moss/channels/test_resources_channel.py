"""resources channel — one channel over one ResourceRegistry, read-only discovery."""

import pytest

from ghoshell_moss.channels.resources_channel import new_resources_channel, scheme_child_name
from ghoshell_moss.resources.local_audio import AudioAssetStorage
from ghoshell_moss.resources.memory_registry import InMemoryResourcesRegistry


@pytest.fixture
def registry(tmp_path):
    (tmp_path / "music").mkdir()
    (tmp_path / "music" / "battle.mp3").write_bytes(b"ID3fake")
    (tmp_path / "music" / "battle.mp3.json").write_text('{"title":"Battle","description":"boss"}')
    reg = InMemoryResourcesRegistry()
    reg.register(AudioAssetStorage(tmp_path, host="workspace-assets"))
    return reg


@pytest.mark.asyncio
async def test_list_reads_the_scheme_index_and_scheme_child_lists(registry):
    chan = new_resources_channel(registry)
    assert scheme_child_name("pil-image") == "pil_image"
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        out = await runtime.execute_command("list")
        assert "audio" in out and "workspace-assets" in out
        listed = await runtime.execute_command("list", kwargs={"scheme": "audio"})
        assert "Battle" in listed
        # the per-scheme child exists and does the same without the scheme arg
        child = runtime.fetch_sub_runtime("audio")
        await child.refresh_metas()
        out2 = await child.execute_command("list")
        assert "Battle" in out2


@pytest.mark.asyncio
async def test_read_returns_a_message_with_the_locator(registry):
    chan = new_resources_channel(registry)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        res = await runtime.execute_command(
            "read", kwargs={"locator": "audio://workspace-assets/music/battle.mp3"}
        )
        assert "audio://workspace-assets/music/battle.mp3" in str(res)
        assert "Battle" in str(res)


@pytest.mark.asyncio
async def test_help_explains_how_files_are_added(registry):
    chan = new_resources_channel(registry)
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        child = runtime.fetch_sub_runtime("audio")
        await child.refresh_metas()
        usage = await child.execute_command("usage")
        assert "放" in usage
