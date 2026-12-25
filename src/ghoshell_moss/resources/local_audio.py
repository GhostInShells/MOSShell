"""AudioAssetStorage — local audio assets: files on disk + a rebuildable sqlite index.

Deprecated (2026-12-26): superseded by the generic file assets storage
(``ghoshell_moss.resources.assets``); no longer exported by the openbox resource
manifest. Kept for older projects.

The files are the truth; the sqlite index (``.assets.sqlite``) is a cache built by
scanning ``root`` and can be deleted at any time. Each audio file may carry a sidecar
``<file name>.json`` with ``title`` / ``description`` / ``tags`` — that is how a
human-written "self-description" travels with the file without a second database
being authoritative.

Read-only on the resource channel: to add audio, drop the file under the root (see
``usage()``) — the next ``list`` rescans and the file appears. No CTML write op.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from pydantic import Field

from ghoshell_moss.contracts.resource import (
    ResourceInfo,
    ResourceItem,
    ResourceStorage,
    ResourceStorageMeta,
)
from ghoshell_container import IoCContainer, INSTANCE

__all__ = [
    "AUDIO_SUFFIXES",
    "AudioAssetInfo",
    "AudioAssetItem",
    "AudioAssetStorage",
    "AudioAssetResourceMeta",
]

AUDIO_SUFFIXES = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus", ".webm")
_INDEX_NAME = ".assets.sqlite"


class AudioAssetInfo(ResourceInfo):
    """一个音频资产的元信息 — 地址 scheme://host/path, 文件仍在本地磁盘."""

    host: str = Field(default="workspace-assets", description="Storage 实例标识")
    path: str = Field(default="", description="host 内的唯一路径 (相对 assets 根)")
    description: str = Field(default="", description="给人读的描述")
    title: str = Field(default="", description="标题 (默认取文件名)")
    file_name: str = Field(default="", description="文件名")
    file_path: str = Field(default="", description="本地绝对路径 — 可直接交给播放器")
    format: str = Field(default="", description="音频格式 (mp3 / wav / m4a ...)")
    file_size: int = Field(default=0, description="文件大小 (bytes)")
    duration_s: float | None = Field(default=None, description="时长(秒), wav 可算; 其他为 null")
    tags: list[str] = Field(default_factory=list, description="标签")
    updated_at: float = Field(default=0.0, description="文件 mtime (unix)")

    @classmethod
    def scheme(cls) -> str:
        return "audio"

    @classmethod
    def scheme_description(cls) -> str:
        return "本地音频资产 (文件系统 + 可重建 sqlite 索引): 音乐 / 语音 / 音效"


class AudioAssetItem(ResourceItem[AudioAssetInfo, str]):
    """音频资源项. get() 返回本地绝对路径 — 播放器/播放命令直接用它."""

    def __init__(self, meta: AudioAssetInfo, file_path: str) -> None:
        self._meta = meta
        self._file_path = file_path

    @classmethod
    def meta_type(cls) -> type[AudioAssetInfo]:
        return AudioAssetInfo

    @property
    def info(self) -> AudioAssetInfo:
        return self._meta

    async def get(self) -> str:
        return self._file_path


def _read_sidecar(audio_path: Path) -> dict[str, Any]:
    """<file>.json beside the audio is its human-written metadata (optional)."""
    sidecar = audio_path.with_suffix(audio_path.suffix + ".json")
    if not sidecar.is_file():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _wav_duration(path: Path) -> float | None:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            return round(wav.getnframes() / rate, 2) if rate else None
    except Exception:  # noqa: BLE001 — a broken wav is still a file
        return None


class AudioAssetStorage(ResourceStorage[AudioAssetInfo, str]):
    """Files are the truth; the sqlite index is a rebuildable cache.

    Layout: all audio files anywhere under ``root`` (recursive); path = relative path
    from root. Sidecar ``<file>.json`` may give title/description/tags.
    """

    def __init__(self, root: str | Path, host: str = "workspace-assets") -> None:
        self._host = host
        self._root = Path(root)
        self._db_path = self._root / _INDEX_NAME

    # -- class-level --------------------------------------------------

    @classmethod
    def scheme(cls) -> str:
        return AudioAssetInfo.scheme()

    @classmethod
    def scheme_description(cls) -> str:
        return AudioAssetInfo.scheme_description()

    @property
    def host(self) -> str:
        return self._host

    # -- self-describing -----------------------------------------------

    def usage(self) -> str:
        return (
            "audio: 本地音频资产 (scheme://host/path)\n"
            f"\n"
            f"根目录: {self._root}\n"
            "  - 任意子目录里的音频文件都会被索引 (.mp3 .wav .m4a .aac .ogg .flac .opus .webm)\n"
            "  - 可选同目录 sidecar: `<文件名>.json` 写 {\"title\", \"description\", \"tags\"}\n"
            "    (音频文件本身是真相; .assets.sqlite 只是可重建索引, 不要手改)\n"
            "\n"
            "查询语法: 关键词 (空格分隔, 全部命中 title / description / tags / path)\n"
            "  list              → 全部音频\n"
            "  list \"battle\"     → 搜索关键词\n"
            "  list \"tag:music\"  → 按 tag 精确匹配 (写成 tag:<值>)\n"
            "\n"
            "如何新增: 把音频文件放进根目录(可带 sidecar), 下一次 list 会自动重建索引.\n"
            "没有 CTML 写入命令 —— 控制面不来这里, 读写文件本身就是写.\n"
            "\n"
            "返回字段: host, path, locator, description, title, file_name, file_path,\n"
            "          format, file_size, duration_s, tags, updated_at"
        )

    async def help(self, question: str | None = None) -> str:
        if question is None:
            return self.usage()
        q = question.lower()
        if "怎么" in q or "如何" in q or "add" in q or "新增" in q or "写" in q:
            return (
                f"把音频文件放到 {self._root} (子目录随意) 即可; 可选同目录 `<文件名>.json` "
                "写 title / description / tags; 下一次 list 自动重建索引. "
                "索引 .assets.sqlite 可以删, 会重建."
            )
        if "格式" in q or "format" in q:
            return "支持: " + ", ".join(AUDIO_SUFFIXES)
        if "播放" in q or "play" in q or "play" in q:
            return "read(locator) 返回带 file_path 的 meta; screen 的 audio.play 收 file_path 或 locator."
        return f"[audio help] 没有预设答案: {question}\n用法概览:\n{self.usage()}"

    # -- index ---------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        self._root.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self._db_path)
        con.execute(
            "CREATE TABLE IF NOT EXISTS assets ("
            "path TEXT PRIMARY KEY, title TEXT, description TEXT, tags TEXT, "
            "file_name TEXT, file_path TEXT, format TEXT, file_size INTEGER, "
            "duration_s REAL, updated_at REAL)"
        )
        return con

    def _scan(self) -> None:
        """Reconcile the sqlite cache with the filesystem. Cheap: mtime+size check."""
        con = self._connect()
        try:
            existing: dict[str, tuple[float, int]] = {}
            for path, mtime, size in con.execute(
                    "SELECT path, updated_at, file_size FROM assets"):
                existing[path] = (float(mtime or 0.0), int(size or 0))
            seen: set[str] = set()
            if self._root.is_dir():
                for file in self._root.rglob("*"):
                    if not file.is_file() or file.suffix.lower() not in AUDIO_SUFFIXES:
                        continue
                    try:
                        stat = file.stat()
                    except OSError:
                        continue
                    rel = file.relative_to(self._root).as_posix()
                    seen.add(rel)
                    prev = existing.get(rel)
                    if prev and prev[0] == stat.st_mtime and prev[1] == stat.st_size:
                        continue
                    side = _read_sidecar(file)
                    title = str(side.get("title") or file.stem)
                    description = str(side.get("description") or "")
                    raw_tags = side.get("tags")
                    if isinstance(raw_tags, list):
                        tags = [str(t) for t in raw_tags]
                    elif isinstance(raw_tags, str) and raw_tags.strip():
                        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
                    else:
                        tags = [p for p in Path(rel).parts[:-1] if p and not p.startswith(".")]
                    con.execute(
                        "INSERT OR REPLACE INTO assets VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (
                            rel, title, description, json.dumps(tags, ensure_ascii=False),
                            file.name, str(file.resolve()), file.suffix.lower().lstrip("."),
                            int(stat.st_size), _wav_duration(file), float(stat.st_mtime),
                        ),
                    )
            stale = [p for p in existing if p not in seen]
            for p in stale:
                con.execute("DELETE FROM assets WHERE path = ?", (p,))
            con.commit()
        finally:
            con.close()

    @staticmethod
    def _row_to_info(row: tuple, host: str) -> AudioAssetInfo:
        (path, title, description, tags, file_name, file_path, fmt, size,
         duration, updated) = row
        try:
            tag_list = json.loads(tags) if tags else []
        except ValueError:
            tag_list = []
        return AudioAssetInfo(
            host=host, path=path, description=description, title=title,
            file_name=file_name, file_path=file_path, format=fmt,
            file_size=int(size or 0), duration_s=duration,
            tags=[str(t) for t in tag_list], updated_at=float(updated or 0.0),
        )

    async def list_infos(
            self, query: str | None = None, limit: int = -1
    ) -> Sequence[AudioAssetInfo]:
        return await asyncio.to_thread(self._query, query, limit)

    def _query(self, query: str | None, limit: int) -> list[AudioAssetInfo]:
        self._scan()
        con = self._connect()
        try:
            sql = ("SELECT path, title, description, tags, file_name, file_path, "
                   "format, file_size, duration_s, updated_at FROM assets")
            args: list[Any] = []
            terms: list[tuple[str, str]] = []
            for term in (query or "").split():
                if term.lower().startswith("tag:"):
                    terms.append(("tag", term[4:]))
                else:
                    terms.append(("kw", term))
            if terms:
                clauses = []
                for kind, val in terms:
                    if kind == "tag":
                        clauses.append("LOWER(tags) LIKE ?")
                        args.append(f'%"{val.lower()}"%')
                    else:
                        clauses.append(
                            "(LOWER(title) LIKE ? OR LOWER(description) LIKE ? "
                            "OR LOWER(tags) LIKE ? OR LOWER(path) LIKE ?)")
                        args.extend([f"%{val.lower()}%"] * 4)
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY path"
            if limit >= 0:
                sql += " LIMIT ?"
                args.append(int(limit))
            rows = con.execute(sql, args).fetchall()
        finally:
            con.close()
        return [self._row_to_info(row, self._host) for row in rows]

    async def get(self, path: str) -> AudioAssetItem | None:
        return await asyncio.to_thread(self._get, path)

    def _get(self, path: str) -> AudioAssetItem | None:
        self._scan()
        con = self._connect()
        try:
            row = con.execute(
                "SELECT path, title, description, tags, file_name, file_path, "
                "format, file_size, duration_s, updated_at FROM assets WHERE path = ?",
                (path,),
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        info = self._row_to_info(row, self._host)
        if not Path(info.file_path).is_file():
            return None
        return AudioAssetItem(info, info.file_path)

    async def put(self, item: ResourceItem[AudioAssetInfo, str]) -> str:
        raise NotImplementedError(
            "audio asset storage is read-only on the channel — add files under "
            f"{self._root} (see usage())"
        )

    async def delete(self, path: str) -> bool:
        raise NotImplementedError(
            "audio asset storage is read-only on the channel — remove the file from disk"
        )


class AudioAssetResourceMeta(ResourceStorageMeta):
    """Register AudioAssetStorage into the ResourceRegistry (default root: assets/audio)."""

    def __init__(self, host: str = "workspace-assets", assets_sub_path: str = "audio"):
        self._host = host
        self._assets_sub_path = assets_sub_path

    def factory(self, con: IoCContainer) -> INSTANCE:
        from ghoshell_moss.contracts.workspace import Workspace

        workspace = con.force_fetch(Workspace)
        root = workspace.assets().abspath() / self._assets_sub_path
        return AudioAssetStorage(root, host=self._host)

    @classmethod
    def scheme(cls) -> str:
        return AudioAssetStorage.scheme()

    @property
    def host(self) -> str:
        return self._host

    def description(self) -> str:
        return "Local audio asset storage — files on disk + rebuildable sqlite index"
