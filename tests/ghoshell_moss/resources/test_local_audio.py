"""AudioAssetStorage — files on disk + rebuildable sqlite index."""

import json

import pytest

from ghoshell_moss.resources.local_audio import AudioAssetStorage


@pytest.fixture
def root(tmp_path):
    (tmp_path / "music").mkdir()
    (tmp_path / "voice").mkdir()
    (tmp_path / "music" / "battle.mp3").write_bytes(b"ID3fake")
    (tmp_path / "voice" / "hello.wav").write_bytes(b"RIFFfake")
    (tmp_path / "notes.txt").write_text("not audio")
    return tmp_path


@pytest.mark.asyncio
async def test_scan_indexes_audio_files_and_ignores_others(root):
    st = AudioAssetStorage(root, host="workspace-assets")
    infos = await st.list_infos()
    paths = sorted(i.path for i in infos)
    assert paths == ["music/battle.mp3", "voice/hello.wav"]
    battle = next(i for i in infos if i.path == "music/battle.mp3")
    assert battle.title == "battle" and battle.format == "mp3"
    assert battle.host == "workspace-assets"
    assert battle.file_path == str((root / "music" / "battle.mp3").resolve())
    assert "music" in battle.tags  # directory segment becomes a tag


@pytest.mark.asyncio
async def test_sidecar_gives_title_description_tags(root):
    (root / "music" / "battle.mp3.json").write_text(json.dumps(
        {"title": "Battle Theme", "description": "boss fight", "tags": ["combat"]}
    ))
    st = AudioAssetStorage(root)
    infos = await st.list_infos("battle")
    assert len(infos) == 1
    assert infos[0].title == "Battle Theme"
    assert infos[0].description == "boss fight"
    assert infos[0].tags == ["combat"]
    # tag: query matches exact tag term
    assert [i.path for i in await st.list_infos("tag:combat")] == ["music/battle.mp3"]


@pytest.mark.asyncio
async def test_new_file_appears_on_next_list_without_manual_index(root):
    st = AudioAssetStorage(root)
    assert len(await st.list_infos()) == 2
    (root / "music" / "new.mp3").write_bytes(b"ID3new")
    assert len(await st.list_infos()) == 3
    # removing the sqlite cache rebuilds it
    (root / ".assets.sqlite").unlink()
    assert len(await st.list_infos()) == 3


@pytest.mark.asyncio
async def test_get_returns_item_with_file_path(root):
    st = AudioAssetStorage(root)
    item = await st.get("music/battle.mp3")
    assert item is not None
    assert item.info.title == "battle"
    assert await item.get() == item.info.file_path
    assert await st.get("music/nope.mp3") is None


@pytest.mark.asyncio
async def test_usage_explains_how_to_add_and_storage_is_read_only(root):
    st = AudioAssetStorage(root)
    usage = st.usage()
    assert "放" in usage and "sidecar" in usage
    with pytest.raises(NotImplementedError):
        await st.put(None)
    with pytest.raises(NotImplementedError):
        await st.delete("music/battle.mp3")
