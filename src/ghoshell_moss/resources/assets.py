"""Generic file assets — a directory tree of files with sidecar metadata and a sqlite cache | cognition | beta

Scheme ``assets``: one directory tree is one storage (host = root alias, path = the file's
relative path under the root). The files are the truth; a file's metadata lives in a sidecar
``<file>.json`` beside it::

    {"description": "...", "tags": ["..."], "extra": {...}}

The sqlite file ``.assets.idx.sqlite`` in the root is a rebuildable cache for ``list`` /
``query`` (it follows the sidecars; delete it and ``scan`` rebuilds it). The ghost's own
topology and per-kind schema live in the tree's GROUND.md / AGENTS.md documents, not here.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import sqlite3
from pathlib import Path
from typing import Any, Sequence

from pydantic import Field

from ghoshell_moss.contracts.resource import (
    ResourceInfo,
    ResourceItem,
    ResourceStorage,
    ResourceStorageMeta,
)
from ghoshell_moss.message import Message
from ghoshell_moss.message.prompt import message_from_file

__all__ = [
    "ASSETS_SCHEME",
    "INDEX_FILENAME",
    "SIDECAR_SUFFIX",
    "AssetInfo",
    "AssetItem",
    "AssetsStorage",
    "AssetsResourceMeta",
    "sidecar_path",
    "read_sidecar",
    "probe_extra",
]

ASSETS_SCHEME = "assets"
SIDECAR_SUFFIX = ".json"
INDEX_FILENAME = ".assets.idx.sqlite"
_GOVERNANCE_NAMES = frozenset({"GROUND.md", "AGENTS.md"})
_SIDECAR_KEYS = frozenset({"description", "tags", "extra", "kind"})
_MAX_QUERY_ROWS = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    path TEXT PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    extra TEXT NOT NULL DEFAULT '{}',
    mime TEXT NOT NULL DEFAULT '',
    size INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0,
    sidecar_mtime REAL NOT NULL DEFAULT 0
)
"""


def sidecar_path(file_path: str | Path) -> Path:
    """``X`` → ``X.json`` (appended to the full name, extension included)."""
    p = Path(file_path)
    return p.with_name(p.name + SIDECAR_SUFFIX)


def _is_governance(name: str) -> bool:
    return name in _GOVERNANCE_NAMES


def _is_sidecar_of(p: Path) -> bool:
    """``X.json`` whose base ``X`` exists as a file beside it."""
    if not p.name.endswith(SIDECAR_SUFFIX):
        return False
    base = p.with_name(p.name[: -len(SIDECAR_SUFFIX)])
    return base.is_file()


def read_sidecar(file_path: str | Path) -> dict[str, Any]:
    """Read a file's sidecar; ``{}`` when absent or unreadable."""
    sc = sidecar_path(file_path)
    if not sc.is_file():
        return {}
    try:
        data = json.loads(sc.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _looks_like_orphan_sidecar(p: Path) -> bool:
    if not p.name.endswith(SIDECAR_SUFFIX):
        return False
    if p.with_name(p.name[: -len(SIDECAR_SUFFIX)]).exists():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(data, dict)
        and any(k in data for k in _SIDECAR_KEYS)
        and set(data.keys()).issubset(_SIDECAR_KEYS)
    )


def probe_extra(file_path: str | Path) -> dict[str, Any]:
    """Cheap technical metadata for a file — the auto part of ``attach``."""
    p = Path(file_path)
    extra: dict[str, Any] = {}
    mime, _ = mimetypes.guess_type(p.name)
    if mime:
        extra["mime"] = mime
    try:
        extra["size"] = p.stat().st_size
    except OSError:
        pass
    if mime and mime.startswith("image/"):
        try:
            from PIL import Image
            with Image.open(p) as image:
                extra["width"], extra["height"] = image.size
                if image.format:
                    extra["format"] = image.format.lower()
        except Exception:  # noqa: BLE001 — probe is best-effort
            pass
    if p.suffix.lower() == ".wav":
        try:
            import wave
            with wave.open(str(p), "rb") as wav:
                rate = wav.getframerate()
                if rate:
                    extra["duration_s"] = round(wav.getnframes() / rate, 2)
        except Exception:  # noqa: BLE001
            pass
    return extra


class AssetInfo(ResourceInfo):
    """One file's attached metadata — ``assets://<host>/<path>``."""

    host: str = Field(default="workspace", description="Storage 实例标识 (根别名)")
    path: str = Field(default="", description="文件在 assets 根下的相对路径")
    description: str = Field(default="", description="这个文件是什么")
    kind: str = Field(default="", description="所属大类 (sidecar 的 kind, 否则最上层目录名)")
    tags: list[str] = Field(default_factory=list, description="标签")
    mime: str = Field(default="", description="媒体类型")
    size: int = Field(default=0, description="文件大小 (bytes)")
    updated_at: float = Field(default=0.0, description="文件 mtime (unix)")
    extra: dict[str, Any] = Field(default_factory=dict, description="附着元信息 (由所在 ground 约定)")

    @classmethod
    def scheme(cls) -> str:
        return ASSETS_SCHEME

    @classmethod
    def scheme_description(cls) -> str:
        return "文件资产: 一个目录树里的文件; 元信息在旁置 sidecar, sqlite 是可重建缓存"


class AssetItem(ResourceItem[AssetInfo, Message]):
    """A file asset; ``get()`` converts the file into a moss Message."""

    def __init__(self, meta: AssetInfo, file_path: Path) -> None:
        self._meta = meta
        self._file_path = file_path

    @classmethod
    def meta_type(cls) -> type[AssetInfo]:
        return AssetInfo

    @property
    def info(self) -> AssetInfo:
        return self._meta

    async def get(self) -> Message:
        return await asyncio.to_thread(
            message_from_file, self._file_path, expose_file_meta=True
        ) or Message.new(tag="file", attributes={"path": self._meta.path})


class AssetsStorage(ResourceStorage[AssetInfo, Message]):
    """Files under ``root``; sidecars carry metadata, sqlite is a query cache."""

    def __init__(self, root: str | Path, host: str = "workspace") -> None:
        self._root = Path(root)
        self._host = host
        self._index_path = self._root / INDEX_FILENAME

    # -- class-level --------------------------------------------------

    @classmethod
    def scheme(cls) -> str:
        return ASSETS_SCHEME

    @classmethod
    def scheme_description(cls) -> str:
        return AssetInfo.scheme_description()

    @property
    def host(self) -> str:
        return self._host

    # -- self-describing ----------------------------------------------

    def usage(self) -> str:
        agents = self._root / "AGENTS.md"
        if agents.is_file():
            try:
                return agents.read_text(encoding="utf-8")
            except OSError:
                pass
        return (
            "assets: 一个文件树 (scheme://host/path, path 相对 assets 根)\n"
            f"根目录: {self._root}\n"
            "元信息在旁置 sidecar `<文件>.json` ({description, tags, extra}); "
            "`.assets.idx.sqlite` 是可重建缓存.\n"
            "写元信息: `assets attach <path>` / `assets note <path>` / `assets detach <path>`; "
            "大移动后跑 `assets scan`.\n"
            "list 只列 attach 过的; 没有 sidecar 的文件用普通文件工具裸查."
        )

    async def help(self, question: str | None = None) -> str:
        text = self.usage()
        if question:
            return f"{text}\n\n[question] {question}: 见本目录的 GROUND.md / AGENTS.md"
        return text

    # -- index --------------------------------------------------------

    def _connect(self, readonly: bool = False) -> sqlite3.Connection:
        if readonly:
            return sqlite3.connect(f"file:{self._index_path}?mode=ro", uri=True)
        return sqlite3.connect(str(self._index_path))

    def _scan_sync(self) -> dict[str, Any]:
        """Refresh the sqlite cache from the sidecars; returns scan stats."""
        root = self._root
        stats: dict[str, Any] = {
            "root": str(root), "attached": 0, "unattached": 0, "stale": 0, "orphans": 0,
        }
        if not root.is_dir():
            return stats

        files: set[str] = set()
        sidecars: dict[str, Path] = {}
        orphans = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for name in filenames:
                p = Path(dirpath) / name
                if p.is_symlink() or not p.is_file():
                    continue
                if name.startswith(".") or _is_governance(name):
                    continue
                rel = p.relative_to(root).as_posix()
                if _is_sidecar_of(p):
                    base_rel = rel[: -len(SIDECAR_SUFFIX)]
                    sidecars[base_rel] = p
                    continue
                if p.name.endswith(SIDECAR_SUFFIX) and _looks_like_orphan_sidecar(p):
                    orphans += 1
                    continue
                files.add(rel)

        attached = sorted(set(files) & set(sidecars))
        stats["attached"] = len(attached)
        stats["unattached"] = len(files - set(attached))
        stats["orphans"] = orphans

        self._root.mkdir(parents=True, exist_ok=True)
        con = self._connect()
        try:
            con.execute(_SCHEMA)
            existing = {}
            for path, sc_mtime, size in con.execute(
                    "SELECT path, sidecar_mtime, size FROM assets"):
                existing[path] = (float(sc_mtime or 0.0), int(size or 0))
            current = set(attached)
            removed = [path for path in existing if path not in current]
            for path in removed:
                con.execute("DELETE FROM assets WHERE path = ?", (path,))
            stats["stale"] = len(removed)

            for rel in attached:
                file_path = root / rel
                sc = sidecars[rel]
                try:
                    file_stat = file_path.stat()
                    sc_stat = sc.stat()
                except OSError:
                    continue
                prev = existing.get(rel)
                if prev is not None and prev[0] == sc_stat.st_mtime and prev[1] == file_stat.st_size:
                    continue
                data = read_sidecar(file_path)
                tags = data.get("tags") if isinstance(data.get("tags"), list) else []
                extra = data.get("extra") if isinstance(data.get("extra"), dict) else {}
                kind = str(data.get("kind") or (rel.split("/", 1)[0] if "/" in rel else ""))
                mime, _ = mimetypes.guess_type(rel)
                con.execute(
                    "INSERT OR REPLACE INTO assets "
                    "(path, kind, description, tags, extra, mime, size, updated_at, sidecar_mtime) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        rel,
                        kind,
                        str(data.get("description") or ""),
                        json.dumps([str(t) for t in tags], ensure_ascii=False),
                        json.dumps(extra, ensure_ascii=False),
                        mime or "",
                        file_stat.st_size,
                        file_stat.st_mtime,
                        sc_stat.st_mtime,
                    ),
                )
            con.commit()
        finally:
            con.close()
        return stats

    async def scan(self) -> dict[str, Any]:
        """Rebuild the sqlite cache from the sidecars and report the deviations."""
        return await asyncio.to_thread(self._scan_sync)

    def _ensure_index_sync(self) -> None:
        if not self._index_path.is_file():
            self._scan_sync()

    # -- storage API ---------------------------------------------------

    async def list_infos(
        self, query: str | None = None, limit: int = -1,
    ) -> Sequence[AssetInfo]:
        return await asyncio.to_thread(self._list_sync, query, limit)

    def _list_sync(self, query: str | None, limit: int) -> list[AssetInfo]:
        self._ensure_index_sync()
        con = self._connect(readonly=True)
        try:
            sql = (
                "SELECT path, kind, description, tags, extra, mime, size, updated_at "
                "FROM assets"
            )
            args: list[Any] = []
            terms: list[tuple[str, str]] = []
            for term in (query or "").split():
                if term.lower().startswith("tag:"):
                    terms.append(("tag", term[4:]))
                elif term.lower().startswith("kind:"):
                    terms.append(("kind", term[5:]))
                else:
                    terms.append(("kw", term))
            if terms:
                clauses = []
                for kind, val in terms:
                    if kind == "tag":
                        clauses.append("LOWER(tags) LIKE ?")
                        args.append(f'%"{val.lower()}"%')
                    elif kind == "kind":
                        clauses.append("LOWER(kind) LIKE ?")
                        args.append(f"%{val.lower()}%")
                    else:
                        clauses.append(
                            "(LOWER(path) LIKE ? OR LOWER(description) LIKE ? "
                            "OR LOWER(tags) LIKE ? OR LOWER(extra) LIKE ?)"
                        )
                        args.extend([f"%{val.lower()}%"] * 4)
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY path"
            if limit >= 0:
                sql += " LIMIT ?"
                args.append(int(limit))
            rows = con.execute(sql, args).fetchall()
        finally:
            con.close()
        return [self._row_to_info(row) for row in rows]

    def _row_to_info(self, row: tuple) -> AssetInfo:
        path, kind, description, tags, extra, mime, size, updated = row
        try:
            tag_list = json.loads(tags) if tags else []
        except ValueError:
            tag_list = []
        try:
            extra_dict = json.loads(extra) if extra else {}
        except ValueError:
            extra_dict = {}
        file_path = self._root / path
        return AssetInfo(
            host=self._host,
            path=path,
            description=description or "",
            kind=kind or "",
            tags=[str(t) for t in tag_list],
            mime=mime or "",
            size=int(size or 0),
            updated_at=float(updated or 0.0),
            extra=extra_dict if isinstance(extra_dict, dict) else {},
        )

    async def get(self, path: str) -> AssetItem | None:
        return await asyncio.to_thread(self._get_sync, path)

    def _resolve(self, path: str) -> Path | None:
        rel = (path or "").strip().lstrip("/")
        if not rel:
            return None
        root = self._root.resolve()
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate

    def _get_sync(self, path: str) -> AssetItem | None:
        candidate = self._resolve(path)
        if candidate is None or not candidate.is_file():
            return None
        rel = candidate.relative_to(self._root.resolve()).as_posix()
        data = read_sidecar(candidate)
        file_stat = candidate.stat()
        tags = data.get("tags") if isinstance(data.get("tags"), list) else []
        extra = data.get("extra") if isinstance(data.get("extra"), dict) else {}
        kind = str(data.get("kind") or (rel.split("/", 1)[0] if "/" in rel else ""))
        mime, _ = mimetypes.guess_type(rel)
        info = AssetInfo(
            host=self._host,
            path=rel,
            description=str(data.get("description") or ""),
            kind=kind,
            tags=[str(t) for t in tags],
            mime=mime or "",
            size=file_stat.st_size,
            updated_at=file_stat.st_mtime,
            extra=extra,
        )
        return AssetItem(info, candidate)

    async def put(self, item: ResourceItem[AssetInfo, Message]) -> str:
        raise NotImplementedError(
            "assets storage is read-only on the channel — write sidecars with the "
            "`assets` bin (attach / note / detach); the files themselves are plain files"
        )

    async def delete(self, path: str) -> bool:
        raise NotImplementedError(
            "assets storage is read-only on the channel — remove the file and its sidecar "
            "from disk"
        )

    # -- sqlite query ---------------------------------------------------

    async def query(self, sql: str) -> str:
        """Run one read-only SQL statement over the sqlite cache."""
        return await asyncio.to_thread(self._query_sync, sql)

    def _query_sync(self, sql: str) -> str:
        text = (sql or "").strip().rstrip(";").strip()
        if not text:
            raise ValueError("empty SQL")
        if ";" in text:
            raise ValueError("one statement at a time")
        head = text.split(None, 1)[0].upper()
        if head not in ("SELECT", "WITH", "EXPLAIN", "PRAGMA"):
            raise ValueError("read-only: only SELECT / WITH / EXPLAIN / PRAGMA")
        self._ensure_index_sync()
        con = self._connect(readonly=True)
        try:
            cursor = con.execute(text)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            rows = cursor.fetchmany(_MAX_QUERY_ROWS)
        finally:
            con.close()
        lines = [f"[assets.query] {len(rows)} row(s): " + ", ".join(columns)]
        for row in rows:
            lines.append(json.dumps(
                {col: (val.decode("utf-8", "replace") if isinstance(val, bytes) else val)
                 for col, val in zip(columns, row)},
                ensure_ascii=False,
            ))
        if len(rows) >= _MAX_QUERY_ROWS:
            lines.append(f"... limited to {_MAX_QUERY_ROWS} rows")
        return "\n".join(lines)


class AssetsResourceMeta(ResourceStorageMeta):
    """Register the generic assets storage for one root: ``root`` basis + ``relative_path``.

    ``root`` is ``workspace`` (default, ``.moss``) / ``project`` / ``ghost`` / ``home`` or an
    absolute path; the storage root is ``<root basis>/<relative_path>``.
    """

    def __init__(
            self,
            host: str = "workspace",
            root: str = "workspace",
            relative_path: str = "assets",
    ) -> None:
        self._host = host
        self._root_kind = root
        self._relative_path = relative_path

    @classmethod
    def scheme(cls) -> str:
        return ASSETS_SCHEME

    @property
    def host(self) -> str:
        return self._host

    def description(self) -> str:
        return (
            f"File assets — files under {self._root_kind}/{self._relative_path} with sidecar "
            "metadata and a rebuildable sqlite query index"
        )

    def resolve_root(self, container: "IoCContainer") -> Path:
        from ghoshell_moss.core.blueprint.environment import Environment

        token = (self._root_kind or "workspace").strip()
        lowered = token.lower()
        path = Path(token).expanduser()
        if path.is_absolute():
            base = path
        else:
            env = container.force_fetch(Environment)
            if lowered in ("workspace", "$workspace"):
                base = env.workspace_path
            elif lowered in ("project", "project_home", "$project_home"):
                base = env.project_path
            elif lowered in ("ghost", "ghost_home", "$ghost_home"):
                base = env.ghost_home
            elif lowered in ("home", "$home"):
                base = Path.home()
            else:
                raise ValueError(
                    f"assets root must be workspace / project / ghost / home or an absolute "
                    f"path, got {token!r}"
                )
        rel = Path(self._relative_path or "assets")
        return base / rel

    def factory(self, container: "IoCContainer") -> AssetsStorage:
        return AssetsStorage(self.resolve_root(container), host=self._host)
