"""The features channel — the model's control surface over one features directory.

Verbs mirror the `moss features` CLI; the data layer is the core module
``ghoshell_moss.core.codex.features`` (the CLI is only a shell around it).
The web surface is the human's view: a workstream list and a detail pane that
renders FEATURE.md (with the Dyson shell as auxiliary overview); human clicks
come back as signals for the model to act on, and `show(name, file)` points the
page at a workstream.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.codex import features as features_core
from ghoshell_moss.message import Message
from ghoshell_moss.signals import NotifySignalMeta

__all__ = ["build_features_channel", "snapshot"]


def _month_of(meta: dict[str, Any]) -> str:
    """The creation month, from the path-encoded date (workstreams/<year>/<month>/<name>)."""
    path = str(meta.get("_feature_path") or "")
    parts = path.split("/")
    if len(parts) >= 3:
        return parts[1]
    created = meta.get("created")
    if created is not None:
        text = created.isoformat() if hasattr(created, "isoformat") else str(created)
        if len(text) >= 7:
            return text[5:7]
    return ""


def _plain(value: Any) -> Any:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _feature_row(meta: dict[str, Any]) -> dict[str, Any]:
    status = str(meta.get("status") or "")
    return {
        "name": str(meta.get("_feature_dir") or ""),
        "title": str(meta.get("title") or meta.get("_feature_dir") or ""),
        "status": status,
        "status_note": meta.get("status_note"),
        "priority": meta.get("priority"),
        "description": str(meta.get("description") or ""),
        "updated": _plain(meta.get("updated")),
        "created": _plain(meta.get("created")),
        "path": str(meta.get("_feature_path") or ""),
        "month": _month_of(meta),
        # The features system has no numeric progress: completed = the whole shell piece.
        "progress": 100 if status == "completed" else 0,
    }


def snapshot(features_dir: str | Path) -> dict[str, Any]:
    """The read model the web surface draws: features, stages, regressions, counts."""
    features_dir = Path(features_dir)
    metas, parse_errors = features_core.list_features(features_dir, all_months=True)
    stages = features_core.list_stages(features_dir)
    regressions = features_core.list_regressions(features_dir)
    return {
        "workspace": features_dir.parent.name,
        "dir": str(features_dir),
        "features": [_feature_row(m) for m in metas],
        "stages": [
            {
                "name": str(s.get("_stage_dir") or ""),
                "status": str(s.get("status") or ""),
                "period": s.get("period"),
                "delivery": s.get("delivery"),
            }
            for s in stages
        ],
        "regressions": [
            {
                "name": str(r.get("_regression_dir") or ""),
                "status": str(r.get("status") or ""),
                "description": str(r.get("description") or ""),
            }
            for r in regressions
        ],
        "counts": features_core.count_statuses(metas),
        "parse_errors": [
            {"feature_dir": e["feature_dir"], "error": e["error"]} for e in parse_errors
        ],
    }


def _feature_files(feat_dir: Path) -> list[str]:
    if not feat_dir.is_dir():
        return []
    files: list[str] = []
    for p in sorted(feat_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files.append(str(p.relative_to(feat_dir)))
    return files


def _find_feature_dir(features_dir: Path, name: str) -> Path | None:
    workstreams = features_dir / "workstreams"
    if not workstreams.is_dir():
        return None
    for fm in workstreams.glob(f"**/{name}/FEATURE.md"):
        if fm.parent.name == name:
            return fm.parent
    return None


def build_features_channel(
    features_dir: str | Path,
    *,
    surface: Any = None,
    signaler: Callable | None = None,
) -> Any:
    features_dir = Path(features_dir).resolve()

    chan = new_channel(
        name="features",
        description=(
            "a features directory as a channel + a content-first web view — lists workstreams, "
            "stages and regressions; reads FEATURE.md; creates workstreams and sets status; "
            "show(name, file) points the web page at one workstream. The web surface draws "
            "each workstream as a shell panel and points the human back."
        ),
    )

    recent: deque[str] = deque(maxlen=20)
    snap_cache: dict[str, Any] = {"at": 0.0, "value": None}
    selected: dict[str, str] = {"name": "", "file": "", "selection": ""}

    def _snapshot() -> dict[str, Any]:
        """snapshot() with a short TTL — a full re-scan of ~200 workstreams is ~0.8s."""
        cached = snap_cache["value"]
        if cached is None or time.monotonic() - snap_cache["at"] > 15.0:
            cached = snapshot(features_dir)
            snap_cache["value"] = cached
            snap_cache["at"] = time.monotonic()
        return cached

    def _note(text: str) -> None:
        recent.append(f"[{time.strftime('%H:%M:%S')}] {text}")

    async def _refresh() -> None:
        snap_cache["value"] = None
        if surface is not None:
            await surface.broadcast({"type": "state", **_snapshot()})

    def _notify(text: str) -> None:
        if signaler is None:
            return
        signal = NotifySignalMeta(next=True).to_signal(
            Message.new(tag="features", name="features").with_content(text),
            description=text[:120],
        )
        signaler(signal)

    async def _push_detail(name: str, file: str = "FEATURE.md") -> dict[str, Any] | None:
        if surface is None:
            return None
        feat_dir = _find_feature_dir(features_dir, name)
        if feat_dir is None:
            frame: dict[str, Any] = {"type": "detail", "name": name, "exists": False}
            await surface.broadcast(frame)
            return frame
        file = (file or "FEATURE.md").strip() or "FEATURE.md"
        target = (feat_dir / file).resolve()
        file_error: str | None = None
        if not str(target).startswith(str(feat_dir.resolve())):
            content = ""
            file_error = f"path escapes the workstream directory: {file}"
        elif not target.is_file():
            content = ""
            file_error = f"file not found: {name}/{file}"
        else:
            try:
                content = target.read_text(encoding="utf-8")
            except OSError as exc:
                content = ""
                file_error = str(exc)
        meta: dict[str, Any] | None = None
        err: Any = None
        fm_path = feat_dir / "FEATURE.md"
        if fm_path.is_file():
            raw, parse_err = features_core.parse_frontmatter_with_error(fm_path)
            if parse_err is not None:
                err = parse_err
            elif raw is not None:
                raw = dict(raw)
                raw["_feature_dir"] = name
                raw["_feature_path"] = str(feat_dir.relative_to(features_dir / "workstreams"))
                meta = raw
        frame = {
            "type": "detail",
            "name": name,
            "exists": True,
            "dir": str(feat_dir),
            "file": file,
            "content": content,
            "file_error": file_error,
            "files": _feature_files(feat_dir),
            "meta": _feature_row(meta) if meta else None,
            "error": err,
        }
        await surface.broadcast(frame)
        return frame

    async def _on_action(frame: dict[str, Any]) -> None:
        action = str(frame.get("action") or "")
        name = str(frame.get("name") or "")
        if action == "refresh":
            _note("human refreshed")
            await _refresh()
            return
        if action == "selection":
            text = str(frame.get("text") or "").strip()
            if text:
                selected["selection"] = text
                _note(f"human selected {len(text)} chars of text")
            return
        if action == "select":
            _note(f"human selected {name}")
            if name:
                selected["name"] = name
                selected["file"] = str(frame.get("file") or "FEATURE.md")
                selected["selection"] = ""
                await _push_detail(name, selected["file"])
        elif action == "confirm":
            _note(f"human confirmed {name or '(unnamed)'}")
            _notify(f"[features] human confirmed: {name or json_hint(frame)}")
        elif action == "set_status":
            status = str(frame.get("status") or "")
            _note(f"human requests set_status {name} -> {status}")
            _notify(
                f"[features] human requests set_status: {name} -> {status}. "
                f"Call features:set_status to apply it."
            )
        elif action == "create":
            _note(f"human requests create {name}")
            _notify(
                f"[features] human requests create: {name}. "
                f"Call features:create to apply it."
            )

    if surface is not None:
        surface.get_state = _snapshot
        surface.on_action = _on_action

    @chan.build.startup
    async def _warm_snapshot() -> None:
        # Warm the read model so the first page connect gets its state at once.
        await asyncio.to_thread(_snapshot)

    # -- instruction / notice ----------------------------------------------

    @chan.build.instruction
    def instruction() -> str:
        return (
            f"This channel drives one features directory: {features_dir}\n"
            "Its verbs mirror the `moss features` CLI and are backed by "
            "ghoshell_moss.core.codex.features (the CLI is only a shell around it):\n"
            "- list(status_filter='', all_months=False) — list workstreams with status/description.\n"
            "- get(name) — one workstream's frontmatter, description and directory files.\n"
            "- read(name, file='FEATURE.md') — read FEATURE.md or a file inside that workstream.\n"
            "- show(name, file='FEATURE.md') — point the web page at that workstream (select + render).\n"
            "- stages() / regressions() / check() / surface() — the other axes.\n"
            "- create(name) — create a workstream from TEMPLATE.md.\n"
            "- set_status(name, status, note='') — update a workstream's status in place.\n"
            "A live web surface is in this channel's `url` notice: Dyson shell where each "
            "workstream is a shell panel (colour = status), click a panel for its detail. "
            "Human actions on the page: confirm / set_status / create arrive as signals — "
            "the page never writes; call the verb yourself. Selecting a workstream on the page is "
            "passive: the `selected` named notice says what the human is looking at (no signal per click); "
            "if the human selects text in a document, it adds a short excerpt (length + first chars) there too."
        )

    @chan.build.named_notices
    def named_notices() -> dict[str, str]:
        notices = {"dir": str(features_dir)}
        if surface is not None:
            notices["url"] = surface.url
        if selected["name"]:
            line = (
                f"{selected['name']} / {selected['file']} — what the human is looking at on the page"
            )
            sel = selected.get("selection", "")
            if sel:
                snippet = " ".join(sel.split())[:120]
                line += f"\nselected text ({len(sel)} chars): {snippet}"
            notices["selected"] = line
        return notices

    @chan.build.notice
    def notice() -> str:
        snap = _snapshot()
        counts = ", ".join(f"{k}={v}" for k, v in sorted(snap["counts"].items()))
        lines = [
            f"dir: {features_dir}",
            f"workstreams: {len(snap['features'])}" + (f" ({counts})" if counts else ""),
            f"stages: {len(snap['stages'])} | regressions: {len(snap['regressions'])}",
        ]
        if snap["parse_errors"]:
            lines.append(f"parse errors: {len(snap['parse_errors'])}")
        if recent:
            lines.append("recent: " + "; ".join(list(recent)[-3:]))
        return "\n".join(lines)

    # -- read verbs ---------------------------------------------------------

    @chan.build.command()
    async def list(status_filter: str = "", all_months: bool = False) -> str:
        """List workstreams: name, status, priority, description. Empty filter = active ones."""
        metas, errors = features_core.list_features(
            features_dir, status_filter=status_filter or None, all_months=all_months
        )
        if not metas:
            return "no workstreams"
        rows = []
        for m in metas:
            name = str(m.get("_feature_dir") or "")
            status = str(m.get("status") or "")
            priority = str(m.get("priority") or "")
            desc = str(m.get("description") or "").strip().replace("\n", " ")
            rows.append(f"{name} [{status}{' ' + priority if priority else ''}] {desc[:90]}")
        if errors:
            rows.append(f"({len(errors)} parse errors)")
        return "\n".join(rows)

    @chan.build.command()
    async def get(name: str) -> str:
        """One workstream: its frontmatter, description and directory files."""
        meta, err = features_core.get_feature(features_dir, name)
        if err is not None:
            return f"parse error in {name}: {err['error']}"
        if meta is None:
            return f"workstream '{name}' not found"
        feat_dir = _find_feature_dir(features_dir, name)
        files = _feature_files(feat_dir) if feat_dir is not None else []
        lines = [
            f"name: {name}",
            f"title: {meta.get('title')}",
            f"status: {meta.get('status')}",
            f"priority: {meta.get('priority')}",
            f"created: {_plain(meta.get('created'))} | updated: {_plain(meta.get('updated'))}",
            f"description: {meta.get('description')}",
        ]
        if meta.get("status_note"):
            lines.append(f"status_note: {meta.get('status_note')}")
        if files:
            lines.append("files: " + ", ".join(files))
        return "\n".join(lines)

    @chan.build.command()
    async def read(name: str, file: str = "FEATURE.md") -> str:
        """Read FEATURE.md or a file inside a workstream's directory."""
        feat_dir = _find_feature_dir(features_dir, name)
        if feat_dir is None:
            return f"workstream '{name}' not found"
        target = (feat_dir / file).resolve()
        if not str(target).startswith(str(feat_dir.resolve())):
            return f"path escapes the workstream directory: {file}"
        if not target.is_file():
            return f"file not found: {name}/{file}"
        return target.read_text(encoding="utf-8")

    @chan.build.command()
    async def show(name: str, file: str = "FEATURE.md") -> str:
        """Point the web surface at one workstream: select it and render file (default FEATURE.md)."""
        file = (file or "FEATURE.md").strip() or "FEATURE.md"
        frame = await _push_detail(name, file)
        if frame is None:
            return "no web surface attached to this channel"
        if not frame.get("exists"):
            return f"workstream '{name}' not found"
        if frame.get("file_error"):
            return f"showing {name}: {frame['file_error']}"
        _note(f"show {name} ({frame.get('file')})")
        selected["name"] = name
        selected["file"] = str(frame.get("file") or file)
        return f"showing {name} / {frame.get('file')} on the web surface"

    @chan.build.command()
    async def stages() -> str:
        """List stages (L2 development periods)."""
        items = features_core.list_stages(features_dir)
        if not items:
            return "no stages"
        return "\n".join(
            f"{s.get('_stage_dir')} [{s.get('status')}] {s.get('period') or ''} "
            f"{s.get('delivery') or ''}".strip()
            for s in items
        )

    @chan.build.command()
    async def regressions() -> str:
        """List regression sets (long-lived verification axes)."""
        items = features_core.list_regressions(features_dir)
        if not items:
            return "no regressions"
        return "\n".join(
            f"{r.get('_regression_dir')} [{r.get('status')}] {r.get('description') or ''}".strip()
            for r in items
        )

    @chan.build.command()
    async def check() -> str:
        """List unfinished workstreams (the pre-commit reminder)."""
        metas, _ = features_core.list_features(features_dir, all_months=True)
        open_items = [m for m in metas if not features_core.is_terminal(m.get("status"))]
        if not open_items:
            return "no unfinished workstreams"
        return "\n".join(
            f"{m.get('_feature_dir')} [{m.get('status')}] {m.get('description') or ''}".strip()
            for m in open_items
        )

    @chan.build.command(name="surface")
    async def surface_md() -> str:
        """Read the project SURFACE.md (L3 deliverables checklist)."""
        p = features_dir / "SURFACE.md"
        if not p.is_file():
            return "no SURFACE.md"
        return p.read_text(encoding="utf-8")

    # -- write verbs --------------------------------------------------------

    @chan.build.command()
    async def create(name: str) -> str:
        """Create a workstream from TEMPLATE.md (workstreams/<year>/<month>/<name>)."""
        try:
            path = features_core.create_feature(features_dir, name)
        except FileExistsError as e:
            return f"error: {e}"
        _note(f"created {name}")
        await _refresh()
        return f"workstream '{name}' created at {path}"

    @chan.build.command()
    async def set_status(name: str, status: str, note: str = "") -> str:
        """Set a workstream's status in place (frontmatter only, never moves the file)."""
        ok = features_core.update_feature_status(
            features_dir, name, status, status_note=note or None
        )
        if not ok:
            return f"workstream '{name}' not found"
        _note(f"set_status {name} -> {status}")
        await _refresh()
        return f"workstream '{name}' status -> {status}"

    return chan


def json_hint(frame: dict[str, Any]) -> str:
    """A compact one-line rendering of an action frame for the signal text."""
    return ", ".join(f"{k}={v}" for k, v in frame.items() if k not in ("type", "action"))
