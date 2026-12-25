"""The ``assets`` bin — attach metadata to files, note it down, scan the index.

A plain script behind ``.moss/bin/assets`` (it is NOT a moss subcommand). It writes the
sidecar ``<file>.json`` beside each file and refreshes the sqlite cache
``.assets.idx.sqlite`` so the ``resources`` channel's ``list`` / ``query`` see it.

Usage::

    assets attach audio/musics/theme.mp3 --desc "main theme" --tag music
    assets note audio/musics/theme.mp3 --desc "opening theme"
    assets detach audio/musics/theme.mp3
    assets scan
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from ghoshell_moss.resources.assets import (
    AssetsStorage,
    _looks_like_orphan_sidecar,
    probe_extra,
    read_sidecar,
    sidecar_path,
)

__all__ = ["main", "apply_meta", "run"]


def find_root(explicit: str | None = None) -> Path:
    """``--root`` → ``MOSS_ASSETS_ROOT`` → nearest ``.moss/assets`` above cwd."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("MOSS_ASSETS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        candidate = base / ".moss" / "assets"
        if candidate.is_dir():
            return candidate
    raise SystemExit("assets: cannot find .moss/assets (pass --root or set MOSS_ASSETS_ROOT)")


def _resolve_file(root: Path, path: str) -> tuple[Path, str]:
    candidate = (root / path).resolve()
    try:
        rel = candidate.relative_to(root.resolve()).as_posix()
    except ValueError:
        raise SystemExit(f"assets: {path} is outside {root}")
    if not candidate.is_file():
        raise SystemExit(f"assets: no such file: {rel}")
    return candidate, rel


def apply_meta(
        file_path: Path,
        *,
        description: str | None = None,
        tags: Sequence[str] = (),
        remove_tags: Sequence[str] = (),
        extra: dict[str, Any] | None = None,
        kind: str | None = None,
        probe: bool = False,
) -> dict[str, Any]:
    """Merge the given changes into a file's sidecar and write it back."""
    data = read_sidecar(file_path)
    if description is not None:
        data["description"] = description
    existing_tags = [str(t) for t in (data.get("tags") or []) if str(t)]
    for tag in tags:
        if tag and tag not in existing_tags:
            existing_tags.append(tag)
    for tag in remove_tags:
        existing_tags = [t for t in existing_tags if t != tag]
    if existing_tags or "tags" in data:
        data["tags"] = existing_tags
    if probe:
        probed = probe_extra(file_path)
        current = data.get("extra") if isinstance(data.get("extra"), dict) else {}
        data["extra"] = {**probed, **current}
    if extra:
        current = data.get("extra") if isinstance(data.get("extra"), dict) else {}
        current.update(extra)
        data["extra"] = current
    if kind is not None:
        data["kind"] = kind
    data.setdefault("description", "")
    data.setdefault("tags", [])
    data.setdefault("extra", {})
    sc = sidecar_path(file_path)
    sc.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def _stats_line(stats: dict[str, Any]) -> str:
    return (
        f"attached={stats.get('attached', 0)} unattached={stats.get('unattached', 0)} "
        f"stale={stats.get('stale', 0)} orphans={stats.get('orphans', 0)}"
    )


def run(root: Path, argv: Sequence[str]) -> str:
    parser = argparse.ArgumentParser(prog="assets", description=__doc__)
    parser.add_argument("--root", default=None, help="assets root (default: nearest .moss/assets)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_attach = sub.add_parser("attach", help="attach sidecar metadata to file(s)")
    p_attach.add_argument("paths", nargs="+")
    p_attach.add_argument("--desc", default=None)
    p_attach.add_argument("--tag", action="append", default=[])
    p_attach.add_argument("--kind", default=None)

    p_note = sub.add_parser("note", help="edit a file's sidecar metadata")
    p_note.add_argument("path")
    p_note.add_argument("--desc", default=None)
    p_note.add_argument("--tag", action="append", default=[])
    p_note.add_argument("--remove-tag", action="append", default=[])
    p_note.add_argument("--extra", action="append", default=[], metavar="KEY=VALUE")
    p_note.add_argument("--kind", default=None)

    p_detach = sub.add_parser("detach", help="remove a file's sidecar")
    p_detach.add_argument("paths", nargs="+")

    sub.add_parser("scan", help="refresh the sqlite cache from the sidecars")

    args = parser.parse_args(list(argv))
    storage = AssetsStorage(root)

    if args.cmd == "attach":
        lines = []
        for raw in args.paths:
            fp, rel = _resolve_file(root, raw)
            data = apply_meta(
                fp, description=args.desc, tags=args.tag, kind=args.kind, probe=True,
            )
            lines.append(f"attached {rel}: {json.dumps(data, ensure_ascii=False)}")
        stats = asyncio.run(storage.scan())
        lines.append(_stats_line(stats))
        return "\n".join(lines)

    if args.cmd == "note":
        fp, rel = _resolve_file(root, args.path)
        extra: dict[str, Any] = {}
        for pair in args.extra:
            key, sep, value = pair.partition("=")
            if not sep or not key.strip():
                raise SystemExit(f"assets: --extra expects KEY=VALUE, got {pair!r}")
            extra[key.strip()] = value
        data = apply_meta(
            fp, description=args.desc, tags=args.tag, remove_tags=args.remove_tag,
            extra=extra, kind=args.kind,
        )
        stats = asyncio.run(storage.scan())
        return (
            f"noted {rel}: {json.dumps(data, ensure_ascii=False)}\n{_stats_line(stats)}"
        )

    if args.cmd == "detach":
        lines = []
        for raw in args.paths:
            fp, rel = _resolve_file(root, raw)
            sc = sidecar_path(fp)
            if sc.exists():
                sc.unlink()
                lines.append(f"detached {rel}")
            else:
                lines.append(f"no sidecar for {rel}")
        stats = asyncio.run(storage.scan())
        lines.append(_stats_line(stats))
        return "\n".join(lines)

    # scan
    stats = asyncio.run(storage.scan())
    return f"scanned {stats.get('root')}: {_stats_line(stats)}"


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # --root may appear before the subcommand (the seeded shim puts it there).
    explicit_root = None
    if "--root" in argv:
        idx = argv.index("--root")
        if idx + 1 < len(argv):
            explicit_root = argv[idx + 1]
            del argv[idx: idx + 2]
    root = find_root(explicit_root)
    print(run(root, argv))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
