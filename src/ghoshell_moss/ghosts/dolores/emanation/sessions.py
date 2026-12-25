"""The emanation session ledger — a durable record of every dsh session a kind minted.

Owned by each emanation module and stored one JSON file per session under
``{ghost_home}/.memento/{kind}/sessions/{session_id}.json``. It exists because a session that
is not archived when its loop ends (cancelled mid-turn while busy, a crash, a forced exit) is
invisible to the next boot: the new process mints a fresh session for the same emanation name
and the old conversation floats in dsh as an unmarked identity. The ledger is the durable
evidence; ``AbsEmanationModule`` reconciles it against dsh on enter/exit and reaps leftovers —
renaming each to its Ω title before archiving.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from ghoshell_moss.ghosts.dolores.constants import (
    ARCHIVED_EGO_SESSION_SYMBOL,
    NIRMANAKAYA_SESSION_SYMBOL,
)

__all__ = ["EmanationSessionLedger", "omega_title"]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def omega_title(title: str, *, at: datetime | None = None) -> str:
    """The Ω title an emanation session is archived under.

    The live title is ``Δ <kind>/<name>`` (or a kind-given title); closing replaces the Δ
    prefix with Ω and appends the closing minute, so multiple sessions of one emanation stay
    distinguishable and sort by when they ran.
    """
    base = (title or "").strip()
    if base.startswith(ARCHIVED_EGO_SESSION_SYMBOL):
        return base
    prefix = NIRMANAKAYA_SESSION_SYMBOL + " "
    if base.startswith(prefix):
        base = base[len(prefix):].strip()
    moment = (at or datetime.now()).astimezone()
    stem = base or "emanation"
    return f"{ARCHIVED_EGO_SESSION_SYMBOL} {stem} · {moment:%y-%m-%d %H:%M}"


class EmanationSessionLedger:
    """One directory of per-session JSON records; failures never break the session."""

    def __init__(self, root: Path | None) -> None:
        self._root = Path(root) if root is not None else None

    @property
    def root(self) -> Path | None:
        return self._root

    def _path(self, session_id: str) -> Path | None:
        if self._root is None or not session_id:
            return None
        return self._root / f"{session_id}.json"

    def _load(self, path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def _save(self, path: Path, data: dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass

    def record_open(
            self,
            *,
            session_id: str,
            kind: str,
            name: str,
            title: str,
            cwd: str = "",
    ) -> None:
        path = self._path(session_id)
        if path is None:
            return
        self._save(path, {
            "session_id": session_id,
            "kind": kind,
            "name": name,
            "title": title,
            "cwd": cwd,
            "created_at": _now_iso(),
            "closed_at": None,
            "archived_at": None,
        })

    def mark_closed(self, session_id: str) -> None:
        path = self._path(session_id)
        if path is None:
            return
        data = self._load(path) or {"session_id": session_id}
        data["closed_at"] = _now_iso()
        self._save(path, data)

    def mark_archived(self, session_id: str, *, omega: str = "") -> None:
        path = self._path(session_id)
        if path is None:
            return
        data = self._load(path) or {"session_id": session_id}
        data["archived_at"] = _now_iso()
        if omega:
            data["omega_title"] = omega
        self._save(path, data)

    def pending(self) -> list[dict[str, Any]]:
        """Every recorded session that has not been archived yet (oldest first)."""
        if self._root is None or not self._root.is_dir():
            return []
        rows: list[dict[str, Any]] = []
        try:
            paths = sorted(self._root.glob("*.json"))
        except OSError:
            return []
        for path in paths:
            data = self._load(path)
            if not data or data.get("archived_at"):
                continue
            rows.append(data)
        rows.sort(key=lambda r: str(r.get("created_at") or ""))
        return rows
