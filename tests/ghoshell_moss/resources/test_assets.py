"""Generic file assets — sidecar metadata, sqlite cache, and the assets bin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ghoshell_moss.resources.asset_tool import run as tool_run
from ghoshell_moss.resources.assets import (
    INDEX_FILENAME,
    AssetInfo,
    AssetsStorage,
    sidecar_path,
)


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "assets"
    musics = root / "audio" / "musics"
    musics.mkdir(parents=True)
    (musics / "theme.wav").write_bytes(b"RIFF....WAVEfmt ")
    (musics / "theme.wav.json").write_text(
        json.dumps({"description": "theme music", "tags": ["music"], "extra": {"artist": "x"}}),
        encoding="utf-8",
    )
    (musics / "raw.mp3").write_bytes(b"ID3fake")
    (root / "notes.txt").write_text("hello world", encoding="utf-8")
    (root / "notes.txt.json").write_text(
        json.dumps({"description": "plain notes"}), encoding="utf-8"
    )
    (root / "AGENTS.md").write_text("ASSETS MECHANISM TEXT", encoding="utf-8")
    return root


@pytest.mark.asyncio
async def test_list_shows_only_attached_files(tmp_path):
    root = _tree(tmp_path)
    storage = AssetsStorage(root, host="workspace")

    infos = await storage.list_infos()
    paths = sorted(info.path for info in infos)
    assert paths == ["audio/musics/theme.wav", "notes.txt"]
    assert all(isinstance(info, AssetInfo) for info in infos)
    theme = next(i for i in infos if i.path.endswith("theme.wav"))
    assert theme.description == "theme music"
    assert theme.tags == ["music"]
    assert theme.kind == "audio"
    assert theme.extra == {"artist": "x"}
    assert theme.locator == "assets://workspace/audio/musics/theme.wav"

    # query syntax: keyword / tag: / kind:
    assert [i.path for i in await storage.list_infos("music")] == ["audio/musics/theme.wav"]
    assert [i.path for i in await storage.list_infos("tag:music")] == ["audio/musics/theme.wav"]
    assert [i.path for i in await storage.list_infos("kind:audio")] == ["audio/musics/theme.wav"]


@pytest.mark.asyncio
async def test_get_reads_any_file_inside_the_root_and_refuses_escape(tmp_path):
    root = _tree(tmp_path)
    storage = AssetsStorage(root, host="workspace")

    raw = await storage.get("audio/musics/raw.mp3")  # unattached is still readable
    assert raw is not None
    assert raw.info.path == "audio/musics/raw.mp3"
    assert raw.info.description == ""

    assert await storage.get("../outside.txt") is None
    assert await storage.get("") is None
    assert await storage.get("nope.txt") is None

    item = await storage.get("notes.txt")
    assert item is not None
    message = await item.get()
    assert "hello world" in message.to_content_string()


@pytest.mark.asyncio
async def test_query_is_read_only_sql_over_the_cache(tmp_path):
    root = _tree(tmp_path)
    storage = AssetsStorage(root, host="workspace")

    out = await storage.query("SELECT path, description FROM assets ORDER BY path")
    assert "[assets.query] 2 row(s)" in out
    assert "theme music" in out

    schema = await storage.query("PRAGMA table_info(assets)")
    assert "description" in schema

    with pytest.raises(ValueError):
        await storage.query("DELETE FROM assets")
    with pytest.raises(ValueError):
        await storage.query("SELECT 1; DROP TABLE assets")


@pytest.mark.asyncio
async def test_scan_reports_deviations_and_rebuilds_a_deleted_cache(tmp_path):
    root = _tree(tmp_path)
    storage = AssetsStorage(root, host="workspace")
    await storage.scan()
    assert (root / INDEX_FILENAME).is_file()

    # delete the cache: scan rebuilds it
    (root / INDEX_FILENAME).unlink()
    stats = await storage.scan()
    assert stats["attached"] == 2
    assert stats["unattached"] == 1  # raw.mp3
    assert stats["orphans"] == 0

    # removing a file leaves a stale row that the next scan clears
    (root / "notes.txt").unlink()
    (root / "notes.txt.json").unlink()
    stats = await storage.scan()
    assert stats["stale"] == 1
    assert [i.path for i in await storage.list_infos()] == ["audio/musics/theme.wav"]


def test_tool_attach_note_detach(tmp_path):
    root = _tree(tmp_path)

    out = tool_run(root, ["attach", "audio/musics/raw.mp3", "--desc", "raw track", "--tag", "music"])
    assert "attached audio/musics/raw.mp3" in out
    sc = sidecar_path(root / "audio" / "musics" / "raw.mp3")
    assert sc.is_file()
    data = json.loads(sc.read_text(encoding="utf-8"))
    assert data["description"] == "raw track"
    assert data["tags"] == ["music"]
    assert "size" in data["extra"]

    out = tool_run(root, ["note", "audio/musics/raw.mp3", "--extra", "artist=someone"])
    assert "artist" in out
    data = json.loads(sc.read_text(encoding="utf-8"))
    assert data["extra"]["artist"] == "someone"

    out = tool_run(root, ["detach", "audio/musics/raw.mp3"])
    assert "detached audio/musics/raw.mp3" in out
    assert not sc.exists()

    scanned = tool_run(root, ["scan"])
    assert "attached=2" in scanned
