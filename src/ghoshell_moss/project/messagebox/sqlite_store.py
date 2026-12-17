"""Sqlite implementation of the message-plane store.

One file per ghost. The schema is deliberately small: accounts are addresses,
rooms are ``owner:name``, a view is one account's read model of one room, and
messages are appended once and read by ``seq``. WAL gives concurrent readers and
one serialized writer; ``busy_timeout`` absorbs short write bursts.

Durability posture: ``synchronous=NORMAL`` — a power loss may lose the last few
commits, but the database stays consistent. The pull path can re-read anything
already committed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.core.blueprint.message_bus import (
    INBOX_NAME,
    AccountInfo,
    Message,
    MessageStore,
    RoomInfo,
    View,
    inbox_address,
    make_room_address,
    parse_room_address,
    validate_address,
    validate_alias,
    validate_notice_level,
    validate_perceive,
    validate_priority,
    validate_role,
)

__all__ = ["SqliteMessageStore", "SCHEMA_VERSION"]

SCHEMA_VERSION = 5

_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    address       TEXT PRIMARY KEY,
    description   TEXT NOT NULL DEFAULT '',
    created_at    REAL NOT NULL,
    archived_at   REAL
);

CREATE TABLE IF NOT EXISTS rooms (
    address       TEXT PRIMARY KEY,
    owner         TEXT NOT NULL,
    name          TEXT NOT NULL,
    description   TEXT NOT NULL DEFAULT '',
    announcement  TEXT NOT NULL DEFAULT '',
    created_at    REAL NOT NULL,
    archived_at   REAL
);

CREATE TABLE IF NOT EXISTS views (
    account       TEXT NOT NULL,
    room          TEXT NOT NULL,
    roles         TEXT NOT NULL DEFAULT '[]',
    alias         TEXT NOT NULL DEFAULT '',
    can_send      INTEGER NOT NULL DEFAULT 1,
    cursor        INTEGER NOT NULL DEFAULT 0,
    total         INTEGER NOT NULL DEFAULT 0,
    unread        INTEGER NOT NULL DEFAULT 0,
    mentioned     INTEGER NOT NULL DEFAULT 0,
    notice_level  TEXT NOT NULL DEFAULT 'hint',
    perceive      TEXT NOT NULL DEFAULT 'all',
    priority      TEXT NOT NULL DEFAULT 'background',
    last_at       REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (account, room)
);

CREATE INDEX IF NOT EXISTS idx_views_room ON views (room);

CREATE TABLE IF NOT EXISTS messages (
    seq           INTEGER PRIMARY KEY AUTOINCREMENT,
    msg_id        TEXT NOT NULL UNIQUE,
    room          TEXT NOT NULL,
    sender        TEXT NOT NULL,
    audience      TEXT NOT NULL DEFAULT '[]',
    mentions      TEXT NOT NULL DEFAULT '[]',
    body          TEXT NOT NULL DEFAULT '',
    tags          TEXT NOT NULL DEFAULT '[]',
    message_type  TEXT NOT NULL DEFAULT '',
    created_at    REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_room_seq ON messages (room, seq);
"""


def _now() -> float:
    return round(time.time(), 4)


class SqliteMessageStore(MessageStore):
    """A sqlite-backed store safe to share between processes on one machine."""

    def __init__(self, path: str | Path, *, logger: LoggerItf | None = None):
        self._path = Path(path).expanduser().resolve()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logger or get_moss_logger()
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            str(self._path),
            timeout=5.0,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._migrate()

    @property
    def path(self) -> Path:
        return self._path

    def _migrate(self) -> None:
        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"messagebox schema v{version} is newer than this code (v{SCHEMA_VERSION})"
            )
        if version < 2:
            # v1 was the uncommitted group/cursor prototype; it was never
            # released, so the upgrade is a drop-and-recreate.
            self._conn.executescript(
                "DROP TABLE IF EXISTS messages;"
                "DROP TABLE IF EXISTS groups;"
                "DROP TABLE IF EXISTS cursors;"
            )
        elif version < 5:
            if version < 4:
                if version < 3:
                    # v2 -> v3: room description/announcement, view alias/last_at, message
                    # mentions, and notice levels folded into hint.
                    self._add_column("rooms", "description", "TEXT NOT NULL DEFAULT ''")
                    self._add_column("rooms", "announcement", "TEXT NOT NULL DEFAULT ''")
                    self._add_column("views", "alias", "TEXT NOT NULL DEFAULT ''")
                    self._add_column("views", "last_at", "REAL NOT NULL DEFAULT 0")
                    self._add_column("messages", "mentions", "TEXT NOT NULL DEFAULT '[]'")
                    self._conn.execute(
                        "UPDATE views SET notice_level = 'hint' "
                        "WHERE notice_level NOT IN ('hint', 'silent')"
                    )
                # v3 -> v4: the second notice tier is `archive` (was `silent`), and each
                # view carries its own impulse priority.
                self._add_column("views", "priority", "TEXT NOT NULL DEFAULT 'background'")
                self._conn.execute(
                    "UPDATE views SET notice_level = 'archive' WHERE notice_level = 'silent'"
                )
            # v4 -> v5: perceive axis (all|mention) and the unread-mention counter.
            self._add_column("views", "perceive", "TEXT NOT NULL DEFAULT 'all'")
            self._add_column("views", "mentioned", "INTEGER NOT NULL DEFAULT 0")
        self._conn.executescript(_SCHEMA)
        self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        if version < 3:
            # Every account that predates the inbox design gets one now.
            rows = self._conn.execute("SELECT address FROM accounts").fetchall()
            for row in rows:
                self._ensure_inbox(row["address"])

    def _add_column(self, table: str, column: str, ddl: str) -> None:
        columns = {
            row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")
        }
        if column not in columns:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    # -- row mappers --------------------------------------------------------

    @staticmethod
    def _row_to_account(row: sqlite3.Row) -> AccountInfo:
        return AccountInfo(
            address=row["address"],
            description=row["description"],
            created_at=row["created_at"],
            archived_at=row["archived_at"],
        )

    @staticmethod
    def _row_to_room(row: sqlite3.Row) -> RoomInfo:
        return RoomInfo(
            address=row["address"],
            owner=row["owner"],
            name=row["name"],
            description=row["description"] or "",
            announcement=row["announcement"] or "",
            created_at=row["created_at"],
            archived_at=row["archived_at"],
        )

    @staticmethod
    def _row_to_view(row: sqlite3.Row) -> View:
        return View(
            account=row["account"],
            room=row["room"],
            roles=tuple(json.loads(row["roles"] or "[]")),
            alias=row["alias"] or "",
            can_send=bool(row["can_send"]),
            cursor=int(row["cursor"]),
            total=int(row["total"]),
            unread=int(row["unread"]),
            mentioned=int(row["mentioned"] or 0),
            notice_level=row["notice_level"],
            perceive=row["perceive"] or "all",
            priority=row["priority"] or "background",
            last_at=float(row["last_at"] or 0),
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Message:
        return Message(
            msg_id=row["msg_id"],
            seq=int(row["seq"]),
            room=row["room"],
            sender=row["sender"],
            audience=tuple(json.loads(row["audience"] or "[]")),
            mentions=tuple(json.loads(row["mentions"] or "[]")),
            body=row["body"],
            tags=tuple(json.loads(row["tags"] or "[]")),
            message_type=row["message_type"],
            created_at=row["created_at"],
        )

    # -- accounts -----------------------------------------------------------

    def ensure_account(self, address: str, description: str = "") -> AccountInfo:
        address = validate_address(address)
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO accounts (address, description, created_at) "
                "VALUES (?, ?, ?)",
                (address, description, _now()),
            )
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE address = ?", (address,)
            ).fetchone()
            if row is None:  # pragma: no cover - insert-or-select can only miss on corruption
                raise RuntimeError(f"messagebox: account {address!r} vanished after insert")
            self._ensure_inbox(address)
            return self._row_to_account(row)

    def _ensure_inbox(self, address: str) -> None:
        """Create the account's default inbox room and its read-only owner view."""
        inbox = inbox_address(address)
        self._conn.execute(
            "INSERT OR IGNORE INTO rooms (address, owner, name, created_at) "
            "VALUES (?, ?, ?, ?)",
            (inbox, address, INBOX_NAME, _now()),
        )
        # The inbox is read-only for its owner: other accounts write into it.
        self._conn.execute(
            "INSERT OR IGNORE INTO views "
            "(account, room, roles, alias, can_send, cursor, total, unread, notice_level, last_at) "
            "VALUES (?, ?, ?, '', 0, 0, 0, 0, 'hint', 0)",
            (address, inbox, json.dumps(["owner"])),
        )

    def get_account(self, address: str) -> AccountInfo | None:
        address = validate_address(address)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE address = ?", (address,)
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    # -- rooms --------------------------------------------------------------

    def ensure_room(self, owner: str, name: str) -> RoomInfo:
        owner = validate_address(owner)
        address = make_room_address(owner, name)
        with self._lock:
            self.ensure_account(owner)
            self._conn.execute(
                "INSERT OR IGNORE INTO rooms (address, owner, name, created_at) "
                "VALUES (?, ?, ?, ?)",
                (address, owner, address.split(":", 1)[1], _now()),
            )
            row = self._conn.execute(
                "SELECT * FROM rooms WHERE address = ?", (address,)
            ).fetchone()
            if row is None:  # pragma: no cover
                raise RuntimeError(f"messagebox: room {address!r} vanished after insert")
            # The owner always has a view; otherwise ownership would be blind. An existing
            # inbox view (created read-only by ensure_account) is left untouched.
            self._conn.execute(
                "INSERT OR IGNORE INTO views "
                "(account, room, roles, alias, can_send, cursor, total, unread, notice_level, last_at) "
                "VALUES (?, ?, ?, '', 1, 0, 0, 0, 'hint', 0)",
                (owner, address, json.dumps(["owner"])),
            )
            return self._row_to_room(row)

    def get_room(self, address: str) -> RoomInfo | None:
        parse_room_address(address)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rooms WHERE address = ?", (address,)
            ).fetchone()
            return self._row_to_room(row) if row is not None else None

    def update_room(
        self,
        address: str,
        *,
        description: str | None = None,
        announcement: str | None = None,
    ) -> RoomInfo:
        parse_room_address(address)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rooms WHERE address = ?", (address,)
            ).fetchone()
            if row is None:
                raise ValueError(f"messagebox: room {address!r} does not exist")
            info = self._row_to_room(row)
            new_description = info.description if description is None else str(description)
            new_announcement = info.announcement if announcement is None else str(announcement)
            self._conn.execute(
                "UPDATE rooms SET description = ?, announcement = ? WHERE address = ?",
                (new_description, new_announcement, address),
            )
            updated = self._conn.execute(
                "SELECT * FROM rooms WHERE address = ?", (address,)
            ).fetchone()
            if updated is None:  # pragma: no cover
                raise RuntimeError(f"messagebox: room {address!r} vanished after update")
            return self._row_to_room(updated)

    # -- views --------------------------------------------------------------

    def add_view(
        self,
        account: str,
        room: str,
        roles=tuple(),
        alias: str = "",
        can_send: bool = True,
        notice_level: str = "hint",
        priority: str = "background",
        perceive: str = "all",
    ) -> View:
        account = validate_address(account)
        parse_room_address(room)
        roles = tuple(validate_role(role) for role in roles)
        alias = validate_alias(alias) if str(alias or "").strip() else ""
        notice_level = validate_notice_level(notice_level)
        perceive = validate_perceive(perceive)
        if perceive == "mention" and not alias:
            raise ValueError(
                "messagebox: perceive='mention' requires a non-empty alias on the view"
            )
        priority = validate_priority(priority)
        with self._lock:
            room_info = self.get_room(room)
            if room_info is None:
                raise ValueError(f"messagebox: room {room!r} does not exist")
            self.ensure_account(account)
            existing = self.get_view(account, room)
            self._conn.execute(
                "INSERT INTO views "
                "(account, room, roles, alias, can_send, cursor, total, unread, mentioned, "
                "notice_level, perceive, priority, last_at) "
                "VALUES (?, ?, ?, ?, ?, 0, 0, 0, 0, ?, ?, ?, 0) "
                "ON CONFLICT(account, room) DO UPDATE SET "
                "roles = excluded.roles, "
                "alias = excluded.alias, "
                "can_send = excluded.can_send, "
                "notice_level = excluded.notice_level, "
                "perceive = excluded.perceive, "
                "priority = excluded.priority",
                (
                    account,
                    room,
                    json.dumps(list(roles), ensure_ascii=False),
                    alias,
                    1 if can_send else 0,
                    notice_level,
                    perceive,
                    priority,
                ),
            )
            view = self.get_view(account, room)
            if view is None:  # pragma: no cover
                raise RuntimeError(f"messagebox: view {account!r}@{room!r} vanished")
            if existing is not None and (
                existing.perceive != view.perceive or existing.alias != view.alias
            ):
                # The unread projection changed: recompute from the preserved cursor
                # so mention-filtered counts stay exact.
                unread, mentioned = self._recount(
                    view, cursor=view.cursor, owner=room_info.owner
                )
                self._conn.execute(
                    "UPDATE views SET unread = ?, mentioned = ? WHERE account = ? AND room = ?",
                    (unread, mentioned, account, room),
                )
                view = self.get_view(account, room)
                assert view is not None
            return view

    def _recount(self, view: View, *, cursor: int, owner: str) -> tuple[int, int]:
        """Recompute (unread, mentioned) for a view from its cursor forward.

        Only visible, non-system messages from other senders count. Mention count is
        independent of perceive; unread honors perceive (all vs mention-only).
        """
        rows = self._conn.execute(
            "SELECT sender, audience, mentions, message_type FROM messages "
            "WHERE room = ? AND seq > ? ORDER BY seq",
            (view.room, int(cursor)),
        ).fetchall()
        roles = set(view.roles)
        unread = 0
        mentioned = 0
        for row in rows:
            if row["sender"] == view.account:
                continue
            message_type = str(row["message_type"] or "")
            if message_type.startswith("system/"):
                continue
            if view.account != owner:
                audience = set(json.loads(row["audience"] or "[]"))
                if audience and not (audience & roles):
                    continue
            mentions = json.loads(row["mentions"] or "[]")
            hit = bool(view.alias) and view.alias in mentions
            if hit:
                mentioned += 1
            if view.perceive != "mention" or hit:
                unread += 1
        return unread, mentioned

    def remove_view(self, account: str, room: str) -> None:
        account = validate_address(account)
        parse_room_address(room)
        with self._lock:
            self._conn.execute(
                "DELETE FROM views WHERE account = ? AND room = ?", (account, room)
            )

    def get_view(self, account: str, room: str) -> View | None:
        account = validate_address(account)
        parse_room_address(room)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM views WHERE account = ? AND room = ?", (account, room)
            ).fetchone()
            return self._row_to_view(row) if row is not None else None

    def list_views(self, account: str) -> list[View]:
        account = validate_address(account)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM views WHERE account = ? ORDER BY unread DESC, room ASC",
                (account,),
            ).fetchall()
            return [self._row_to_view(row) for row in rows]

    def room_views(self, room: str) -> list[View]:
        parse_room_address(room)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM views WHERE room = ? ORDER BY account ASC", (room,)
            ).fetchall()
            return [self._row_to_view(row) for row in rows]

    # -- messages -----------------------------------------------------------

    def append(self, message: Message) -> Message:
        with self._lock:
            room_info = self.get_room(message.room)
            if room_info is None:
                raise ValueError(f"messagebox: room {message.room!r} does not exist")
            # Idempotency check before INSERT: SQLite's AUTOINCREMENT allocates a seq
            # before the constraint is checked, so an ignored duplicate would burn one
            # and leave a gap in the room's sequence.
            existing = self._conn.execute(
                "SELECT * FROM messages WHERE msg_id = ?", (message.msg_id,)
            ).fetchone()
            if existing is not None:
                return self._row_to_message(existing)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    "INSERT OR IGNORE INTO messages "
                    "(msg_id, room, sender, audience, mentions, body, tags, message_type, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        message.msg_id,
                        message.room,
                        message.sender,
                        json.dumps(list(message.audience), ensure_ascii=False),
                        json.dumps(list(message.mentions), ensure_ascii=False),
                        message.body,
                        json.dumps(list(message.tags), ensure_ascii=False),
                        message.message_type,
                        message.created_at,
                    ),
                )
                if cursor.rowcount == 0:
                    row = self._conn.execute(
                        "SELECT * FROM messages WHERE msg_id = ?", (message.msg_id,)
                    ).fetchone()
                    if row is None:  # pragma: no cover
                        raise RuntimeError(
                            f"messagebox: message {message.msg_id!r} was ignored but not found"
                        )
                    self._conn.execute("COMMIT")
                    return self._row_to_message(row)

                seq = int(cursor.lastrowid)
                audience = set(message.audience)
                mentions = set(message.mentions)
                is_system = str(message.message_type or "").startswith("system/")
                rows = self._conn.execute(
                    "SELECT * FROM views WHERE room = ?", (message.room,)
                ).fetchall()
                for row in rows:
                    view = self._row_to_view(row)
                    visible = (
                        not audience
                        or bool(set(view.roles) & audience)
                        or view.account == room_info.owner
                    )
                    if not visible:
                        continue
                    if is_system:
                        # System messages never raise unread or bump last_at.
                        self._conn.execute(
                            "UPDATE views SET total = total + 1 "
                            "WHERE account = ? AND room = ?",
                            (view.account, message.room),
                        )
                        continue
                    hit = (
                        view.account != message.sender
                        and bool(view.alias)
                        and view.alias in mentions
                    )
                    mentioned = 1 if hit else 0
                    if view.account == message.sender:
                        unread = 0
                    elif view.perceive == "mention" and not hit:
                        unread = 0
                    else:
                        unread = 1
                    self._conn.execute(
                        "UPDATE views SET total = total + 1, unread = unread + ?, "
                        "mentioned = mentioned + ?, last_at = ? "
                        "WHERE account = ? AND room = ?",
                        (unread, mentioned, message.created_at, view.account, message.room),
                    )
                self._conn.execute("COMMIT")
                return message.model_copy(update={"seq": seq})
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def fetch(self, account: str, room: str, after: int, limit: int) -> list[Message]:
        if limit <= 0:
            return []
        account = validate_address(account)
        parse_room_address(room)
        with self._lock:
            view = self.get_view(account, room)
            if view is None:
                raise PermissionError(
                    f"messagebox: account {account!r} has no view in room {room!r}"
                )
            room_info = self.get_room(room)
            if room_info is None:
                return []
            clauses = ["m.room = ?", "m.seq > ?"]
            params: list[object] = [room, int(after)]
            if view.account != room_info.owner:
                if view.roles:
                    placeholders = ", ".join("?" for _ in view.roles)
                    clauses.append(
                        "(m.audience = '[]' OR EXISTS ("
                        "SELECT 1 FROM json_each(m.audience) "
                        f"WHERE json_each.value IN ({placeholders})))"
                    )
                    params.extend(view.roles)
                else:
                    clauses.append("m.audience = '[]'")
            params.append(int(limit))
            rows = self._conn.execute(
                "SELECT m.* FROM messages m WHERE "
                + " AND ".join(clauses)
                + " ORDER BY m.seq ASC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_message(row) for row in rows]

    def advance(self, account: str, room: str, seq: int, read: int = 0) -> View:
        account = validate_address(account)
        parse_room_address(room)
        with self._lock:
            view = self.get_view(account, room)
            if view is None:
                raise PermissionError(
                    f"messagebox: account {account!r} has no view in room {room!r}"
                )
            cursor = max(view.cursor, int(seq))
            room_info = self.get_room(room)
            if room_info is None:
                raise ValueError(f"messagebox: room {room!r} does not exist")
            unread, mentioned = self._recount(view, cursor=cursor, owner=room_info.owner)
            self._conn.execute(
                "UPDATE views SET cursor = ?, unread = ?, mentioned = ? "
                "WHERE account = ? AND room = ?",
                (cursor, unread, mentioned, account, room),
            )
            updated = self.get_view(account, room)
            if updated is None:  # pragma: no cover
                raise RuntimeError(f"messagebox: view {account!r}@{room!r} vanished")
            return updated

    def mark_read(self, account: str, room: str) -> View:
        account = validate_address(account)
        parse_room_address(room)
        with self._lock:
            view = self.get_view(account, room)
            if view is None:
                raise PermissionError(
                    f"messagebox: account {account!r} has no view in room {room!r}"
                )
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM messages WHERE room = ?", (room,)
            ).fetchone()
            return self.advance(account, room, int(row[0]), read=view.unread)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
