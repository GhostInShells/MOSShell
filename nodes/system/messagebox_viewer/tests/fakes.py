"""Test doubles for the viewer channel and surface."""

from __future__ import annotations

from typing import Any


class FakeSurface:
    url = "http://127.0.0.1:0"

    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.get_state = None
        self.on_action = None

    async def broadcast(self, frame: dict[str, Any]) -> None:
        self.frames.append(frame)


def make_db(path, rows: dict | None = None) -> None:
    """Create a messagebox.db with the minimal production schema and given rows."""
    import json
    import sqlite3

    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE accounts (
            address TEXT PRIMARY KEY, description TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL, archived_at REAL
        );
        CREATE TABLE rooms (
            address TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '', announcement TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL, archived_at REAL
        );
        CREATE TABLE views (
            account TEXT NOT NULL, room TEXT NOT NULL, roles TEXT NOT NULL DEFAULT '[]',
            alias TEXT NOT NULL DEFAULT '', can_send INTEGER NOT NULL DEFAULT 1,
            cursor INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0,
            unread INTEGER NOT NULL DEFAULT 0, mentioned INTEGER NOT NULL DEFAULT 0,
            notice_level TEXT NOT NULL DEFAULT 'hint', perceive TEXT NOT NULL DEFAULT 'all',
            priority TEXT NOT NULL DEFAULT 'background', last_at REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (account, room)
        );
        CREATE TABLE messages (
            seq INTEGER PRIMARY KEY AUTOINCREMENT, msg_id TEXT NOT NULL UNIQUE,
            room TEXT NOT NULL, sender TEXT NOT NULL, audience TEXT NOT NULL DEFAULT '[]',
            mentions TEXT NOT NULL DEFAULT '[]', body TEXT NOT NULL DEFAULT '',
            tags TEXT NOT NULL DEFAULT '[]', message_type TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        """
    )
    rows = rows or {}
    for a in rows.get("accounts", []):
        conn.execute(
            "INSERT INTO accounts(address, description, created_at) VALUES (?,?,?)",
            (a["address"], a.get("description", ""), a.get("created_at", 1000.0)),
        )
    for r in rows.get("rooms", []):
        owner, _, name = r["address"].partition(":")
        conn.execute(
            "INSERT INTO rooms(address, owner, name, description, announcement, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (r["address"], r.get("owner", owner), r.get("name", name),
             r.get("description", ""), r.get("announcement", ""), r.get("created_at", 1000.0)),
        )
    for v in rows.get("views", []):
        conn.execute(
            "INSERT INTO views(account, room, roles, alias, can_send, total, unread, last_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (v["account"], v["room"], json.dumps(v.get("roles", [])), v.get("alias", ""),
             int(v.get("can_send", 1)), int(v.get("total", 0)), int(v.get("unread", 0)),
             float(v.get("last_at", 0.0))),
        )
    for m in rows.get("messages", []):
        conn.execute(
            "INSERT INTO messages(msg_id, room, sender, audience, mentions, body, tags, message_type, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (m["msg_id"], m["room"], m["sender"], json.dumps(m.get("audience", [])),
             json.dumps(m.get("mentions", [])), m.get("body", ""),
             json.dumps(m.get("tags", [])), m.get("message_type", ""), m.get("created_at", 1000.0)),
        )
    conn.commit()
    conn.close()
