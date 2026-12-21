"""Read-only sqlite reader over one messagebox.db.

The viewer is an observer: it never writes the message plane. Every connection is
opened with ``file:<path>?mode=ro`` (URI) and ``PRAGMA query_only=ON``; a missing or
half-written db yields empty data instead of an error, so the page can show the
teaching empty state.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

__all__ = ["ReadOnlyMessageBox", "preview"]

PREVIEW_CHARS = 120


def _decode_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    try:
        value = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    return [str(x) for x in value]


def preview(body: str, limit: int = PREVIEW_CHARS) -> str:
    text = " ".join((body or "").split())
    return text[:limit] + ("…" if len(text) > limit else "")


class ReadOnlyMessageBox:
    """A read-only cursor factory over a messagebox.sqlite database."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    def _connect(self) -> sqlite3.Connection | None:
        if not self.exists:
            return None
        try:
            uri = f"file:{self.path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            return conn
        except sqlite3.Error:
            return None

    def _rows(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        conn = self._connect()
        if conn is None:
            return []
        try:
            return list(conn.execute(sql, params).fetchall())
        except sqlite3.Error:
            return []
        finally:
            conn.close()

    # -- shapes -------------------------------------------------------------

    @staticmethod
    def _account(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "address": row["address"],
            "description": row["description"] or "",
            "created_at": row["created_at"],
            "archived_at": row["archived_at"],
        }

    @staticmethod
    def _room(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "address": row["address"],
            "owner": row["owner"],
            "name": row["name"],
            "description": row["description"] or "",
            "announcement": row["announcement"] or "",
            "created_at": row["created_at"],
            "archived_at": row["archived_at"],
        }

    @staticmethod
    def _view(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "account": row["account"],
            "room": row["room"],
            "roles": _decode_list(row["roles"]),
            "alias": row["alias"] or "",
            "can_send": bool(row["can_send"]),
            "total": int(row["total"] or 0),
            "unread": int(row["unread"] or 0),
            "last_at": float(row["last_at"] or 0),
        }

    @staticmethod
    def _message(row: sqlite3.Row, *, full: bool = False) -> dict[str, Any]:
        body = row["body"] or ""
        item = {
            "seq": int(row["seq"]),
            "msg_id": row["msg_id"],
            "room": row["room"],
            "sender": row["sender"],
            "audience": _decode_list(row["audience"]),
            "mentions": _decode_list(row["mentions"]),
            "tags": _decode_list(row["tags"]),
            "message_type": row["message_type"] or "",
            "created_at": float(row["created_at"]),
            "body_preview": preview(body),
        }
        if full:
            item["body"] = body
        return item

    # -- queries ------------------------------------------------------------

    def snapshot(self, *, recent: int = 80) -> dict[str, Any]:
        """The whole graph seed + the newest messages for the ticker."""
        accounts = [self._account(r) for r in self._rows(
            "SELECT address, description, created_at, archived_at FROM accounts ORDER BY address"
        )]
        rooms = [self._room(r) for r in self._rows(
            "SELECT address, owner, name, description, announcement, created_at, archived_at "
            "FROM rooms ORDER BY address"
        )]
        views = [self._view(r) for r in self._rows(
            "SELECT account, room, roles, alias, can_send, total, unread, last_at FROM views"
        )]
        message_count = 0
        max_seq = 0
        rows = self._rows(
            "SELECT seq, msg_id, room, sender, audience, mentions, body, tags, message_type, created_at "
            "FROM messages ORDER BY seq DESC LIMIT ?",
            (max(0, recent),),
        )
        if rows:
            max_seq = int(rows[0]["seq"])
        count_rows = self._rows("SELECT COUNT(*) AS n, COALESCE(MAX(seq), 0) AS m FROM messages")
        if count_rows:
            message_count = int(count_rows[0]["n"] or 0)
            max_seq = max(max_seq, int(count_rows[0]["m"] or 0))
        recent_events = [self._message(r) for r in reversed(rows)]
        senders = {
            str(r["sender"]): int(r["n"] or 0)
            for r in self._rows("SELECT sender, COUNT(*) AS n FROM messages GROUP BY sender")
        }
        return {
            "exists": self.exists,
            "path": str(self.path),
            "accounts": accounts,
            "rooms": rooms,
            "views": views,
            "recent": recent_events,
            "senders": senders,
            "max_seq": max_seq,
            "counts": {
                "accounts": len(accounts),
                "rooms": len(rooms),
                "views": len(views),
                "messages": message_count,
            },
        }

    def room_detail(self, room: str, *, limit: int = 50) -> dict[str, Any]:
        """Header + members + the newest messages of one room (oldest first)."""
        info_rows = self._rows(
            "SELECT address, owner, name, description, announcement, created_at, archived_at "
            "FROM rooms WHERE address = ?",
            (room,),
        )
        info = self._room(info_rows[0]) if info_rows else None
        members = [self._view(r) for r in self._rows(
            "SELECT account, room, roles, alias, can_send, total, unread, last_at "
            "FROM views WHERE room = ? ORDER BY account",
            (room,),
        )]
        rows = self._rows(
            "SELECT seq, msg_id, room, sender, audience, mentions, body, tags, message_type, created_at "
            "FROM messages WHERE room = ? ORDER BY seq DESC LIMIT ?",
            (room, max(1, limit)),
        )
        messages = [self._message(r, full=True) for r in reversed(rows)]
        total_rows = self._rows("SELECT COUNT(*) AS n FROM messages WHERE room = ?", (room,))
        total = int(total_rows[0]["n"] or 0) if total_rows else len(messages)
        return {"room": room, "info": info, "members": members, "messages": messages, "total": total}

    def history(self, room: str, *, before_seq: int | None = None, limit: int = 50) -> dict[str, Any]:
        """A page of older messages (seq < before_seq), oldest first."""
        if before_seq is None:
            rows = self._rows(
                "SELECT seq, msg_id, room, sender, audience, mentions, body, tags, message_type, created_at "
                "FROM messages WHERE room = ? ORDER BY seq DESC LIMIT ?",
                (room, max(1, limit)),
            )
        else:
            rows = self._rows(
                "SELECT seq, msg_id, room, sender, audience, mentions, body, tags, message_type, created_at "
                "FROM messages WHERE room = ? AND seq < ? ORDER BY seq DESC LIMIT ?",
                (room, int(before_seq), max(1, limit)),
            )
        messages = [self._message(r, full=True) for r in reversed(rows)]
        return {"room": room, "messages": messages, "has_more": len(messages) >= limit}

    def account_detail(self, account: str) -> dict[str, Any]:
        """Views of one account, split into owned vs participated rooms."""
        rows = [self._view(r) for r in self._rows(
            "SELECT account, room, roles, alias, can_send, total, unread, last_at "
            "FROM views WHERE account = ? ORDER BY last_at DESC",
            (account,),
        )]
        room_rows = {r["address"]: self._room(r) for r in self._rows(
            "SELECT address, owner, name, description, announcement, created_at, archived_at FROM rooms"
        )}
        views = []
        for v in rows:
            r = room_rows.get(v["room"])
            v = dict(v)
            v["owned"] = bool(r and r["owner"] == account)
            v["room_info"] = r
            views.append(v)
        return {"account": account, "views": views}

    def messages_after(self, seq: int, *, limit: int = 200) -> list[dict[str, Any]]:
        """Messages with seq > ``seq`` (oldest first) — the DB-polling fallback."""
        rows = self._rows(
            "SELECT seq, msg_id, room, sender, audience, mentions, body, tags, message_type, created_at "
            "FROM messages WHERE seq > ? ORDER BY seq ASC LIMIT ?",
            (int(seq), max(1, limit)),
        )
        return [self._message(r) for r in rows]
