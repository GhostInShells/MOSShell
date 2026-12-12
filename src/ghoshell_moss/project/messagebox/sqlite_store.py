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
    AccountInfo,
    Message,
    MessageStore,
    RoomInfo,
    View,
    make_room_address,
    parse_room_address,
    validate_address,
    validate_notice_level,
    validate_role,
)

__all__ = ["SqliteMessageStore", "SCHEMA_VERSION"]

SCHEMA_VERSION = 2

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
    created_at    REAL NOT NULL,
    archived_at   REAL
);

CREATE TABLE IF NOT EXISTS views (
    account       TEXT NOT NULL,
    room          TEXT NOT NULL,
    roles         TEXT NOT NULL DEFAULT '[]',
    can_send      INTEGER NOT NULL DEFAULT 1,
    cursor        INTEGER NOT NULL DEFAULT 0,
    total         INTEGER NOT NULL DEFAULT 0,
    unread        INTEGER NOT NULL DEFAULT 0,
    notice_level  TEXT NOT NULL DEFAULT 'hint',
    PRIMARY KEY (account, room)
);

CREATE INDEX IF NOT EXISTS idx_views_room ON views (room);

CREATE TABLE IF NOT EXISTS messages (
    seq           INTEGER PRIMARY KEY AUTOINCREMENT,
    msg_id        TEXT NOT NULL UNIQUE,
    room          TEXT NOT NULL,
    sender        TEXT NOT NULL,
    audience      TEXT NOT NULL DEFAULT '[]',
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
        if version < SCHEMA_VERSION:
            # v1 was the uncommitted group/cursor prototype; it was never
            # released, so the upgrade is a drop-and-recreate.
            self._conn.executescript(
                "DROP TABLE IF EXISTS messages;"
                "DROP TABLE IF EXISTS groups;"
                "DROP TABLE IF EXISTS cursors;"
            )
        self._conn.executescript(_SCHEMA)
        self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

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
            created_at=row["created_at"],
            archived_at=row["archived_at"],
        )

    @staticmethod
    def _row_to_view(row: sqlite3.Row) -> View:
        return View(
            account=row["account"],
            room=row["room"],
            roles=tuple(json.loads(row["roles"] or "[]")),
            can_send=bool(row["can_send"]),
            cursor=int(row["cursor"]),
            total=int(row["total"]),
            unread=int(row["unread"]),
            notice_level=row["notice_level"],
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Message:
        return Message(
            msg_id=row["msg_id"],
            seq=int(row["seq"]),
            room=row["room"],
            sender=row["sender"],
            audience=tuple(json.loads(row["audience"] or "[]")),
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
            return self._row_to_account(row)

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
            # The owner always has a view; otherwise ownership would be blind.
            self._conn.execute(
                "INSERT OR IGNORE INTO views "
                "(account, room, roles, can_send, cursor, total, unread, notice_level) "
                "VALUES (?, ?, ?, 1, 0, 0, 0, 'state')",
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

    # -- views --------------------------------------------------------------

    def add_view(
        self,
        account: str,
        room: str,
        roles=tuple(),
        can_send: bool = True,
        notice_level: str = "hint",
    ) -> View:
        account = validate_address(account)
        parse_room_address(room)
        roles = tuple(validate_role(role) for role in roles)
        notice_level = validate_notice_level(notice_level)
        with self._lock:
            if self.get_room(room) is None:
                raise ValueError(f"messagebox: room {room!r} does not exist")
            self.ensure_account(account)
            self._conn.execute(
                "INSERT INTO views "
                "(account, room, roles, can_send, cursor, total, unread, notice_level) "
                "VALUES (?, ?, ?, ?, 0, 0, 0, ?) "
                "ON CONFLICT(account, room) DO UPDATE SET "
                "roles = excluded.roles, "
                "can_send = excluded.can_send, "
                "notice_level = excluded.notice_level",
                (
                    account,
                    room,
                    json.dumps(list(roles), ensure_ascii=False),
                    1 if can_send else 0,
                    notice_level,
                ),
            )
            view = self.get_view(account, room)
            if view is None:  # pragma: no cover
                raise RuntimeError(f"messagebox: view {account!r}@{room!r} vanished")
            return view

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
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    "INSERT OR IGNORE INTO messages "
                    "(msg_id, room, sender, audience, body, tags, message_type, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        message.msg_id,
                        message.room,
                        message.sender,
                        json.dumps(list(message.audience), ensure_ascii=False),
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
                    unread = 0 if view.account == message.sender else 1
                    self._conn.execute(
                        "UPDATE views SET total = total + 1, unread = unread + ? "
                        "WHERE account = ? AND room = ?",
                        (unread, view.account, message.room),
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
            unread = max(0, view.unread - max(0, int(read)))
            self._conn.execute(
                "UPDATE views SET cursor = ?, unread = ? WHERE account = ? AND room = ?",
                (cursor, unread, account, room),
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
