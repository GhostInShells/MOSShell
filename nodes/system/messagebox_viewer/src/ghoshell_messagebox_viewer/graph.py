"""The viewer's graph model — accounts, rooms, membership and a bounded event ring.

DB snapshot seeds the graph; topic events (or the DB-polling fallback) grow it.
Pure Python and UI-agnostic: ``state()`` is what the page draws, ``events`` is what
the ticker and animation replay.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Iterable

__all__ = ["GraphModel", "pulse_frame"]

MAX_EVENTS = 500
ACTIVE_WINDOW_SECONDS = 120.0
PREVIEW_CHARS = 120


def pulse_frame(event: dict[str, Any]) -> dict[str, Any]:
    """One wire-safe ``event`` frame: a preview, never the whole body."""
    body = str(event.get("body") or event.get("body_preview") or "")
    text = " ".join(body.split())
    return {
        "msg_id": str(event.get("msg_id") or ""),
        "seq": int(event.get("seq") or 0),
        "room": str(event.get("room") or ""),
        "sender": str(event.get("sender") or ""),
        "audience": list(event.get("audience") or []),
        "mentions": list(event.get("mentions") or []),
        "message_type": str(event.get("message_type") or ""),
        "sent_at": float(event.get("sent_at") or event.get("created_at") or 0.0),
        "body_preview": text[:PREVIEW_CHARS] + ("…" if len(text) > PREVIEW_CHARS else ""),
    }


class GraphModel:
    """The live graph state behind both the page and the channel notices."""

    def __init__(self, *, max_events: int = MAX_EVENTS):
        self.accounts: dict[str, dict[str, Any]] = {}
        self.rooms: dict[str, dict[str, Any]] = {}
        self.views: list[dict[str, Any]] = []
        self.events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self.max_seq: int = 0
        self.message_count: int = 0
        self.db_exists: bool = False
        self.db_path: str = ""
        self.topic_name: str = ""
        self._room_activity: dict[str, float] = {}
        self.senders: dict[str, int] = {}

    # -- seed / incremental growth -----------------------------------------

    def load_snapshot(self, snap: dict[str, Any]) -> None:
        self.db_exists = bool(snap.get("exists", False))
        self.db_path = str(snap.get("path") or "")
        self.accounts = {
            a["address"]: {
                "address": a["address"],
                "description": a.get("description") or "",
                "kind": account_kind(a["address"]),
            }
            for a in snap.get("accounts") or []
        }
        self.rooms = {
            r["address"]: {
                "address": r["address"],
                "owner": r["owner"],
                "name": r["name"],
                "description": r.get("description") or "",
                "announcement": r.get("announcement") or "",
                "kind": "inbox" if r["name"] == "inbox" else "room",
                "last_at": 0.0,
            }
            for r in snap.get("rooms") or []
        }
        self.views = [
            {
                "account": v["account"],
                "room": v["room"],
                "roles": list(v.get("roles") or []),
                "alias": v.get("alias") or "",
                "can_send": bool(v.get("can_send", True)),
                "total": int(v.get("total") or 0),
                "unread": int(v.get("unread") or 0),
                "last_at": float(v.get("last_at") or 0),
            }
            for v in snap.get("views") or []
        ]
        counts = snap.get("counts") or {}
        self.message_count = int(counts.get("messages") or 0)
        self.max_seq = int(snap.get("max_seq") or 0)
        self.senders = {str(k): int(v) for k, v in (snap.get("senders") or {}).items()}
        self._room_activity.clear()
        for ev in snap.get("recent") or []:
            self._touch(ev, remember=False)
        self.events.clear()
        for ev in snap.get("recent") or []:
            self.events.append(pulse_frame(ev))

    def _ensure_account(self, address: str) -> None:
        if not address or address in self.accounts:
            return
        self.accounts[address] = {
            "address": address,
            "description": "",
            "kind": account_kind(address),
        }

    def _ensure_room(self, address: str) -> None:
        if not address or address in self.rooms:
            return
        owner, _, name = address.partition(":")
        # A bare account address used as a room is that account's inbox.
        if not name:
            owner, name = address, "inbox"
        self._ensure_account(owner)
        self.rooms[address] = {
            "address": address,
            "owner": owner,
            "name": name,
            "description": "",
            "announcement": "",
            "kind": "inbox" if name == "inbox" else "room",
            "last_at": 0.0,
        }

    def _touch(self, event: dict[str, Any], *, remember: bool = True) -> dict[str, Any]:
        """Apply one incoming message to the graph; return the event frame."""
        frame = pulse_frame(event)
        sender = frame["sender"]
        room = frame["room"]
        if sender:
            self._ensure_account(sender)
        if room:
            self._ensure_room(room)
            self.rooms[room]["last_at"] = max(
                float(self.rooms[room].get("last_at") or 0.0), frame["sent_at"]
            )
            self._room_activity[room] = max(
                self._room_activity.get(room, 0.0), frame["sent_at"]
            )
        seq = frame["seq"]
        if seq > self.max_seq:
            self.message_count += seq - self.max_seq
            self.max_seq = seq
        if remember:
            if sender:
                self.senders[sender] = self.senders.get(sender, 0) + 1
            self.events.append(frame)
        return frame

    def ingest_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Ingest one topic/DB message; returns the normalized event frame."""
        return self._touch(event, remember=True)

    # -- queries ------------------------------------------------------------

    def is_active(self, room_address: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        last = self._room_activity.get(room_address, 0.0)
        return bool(last and now - last <= ACTIVE_WINDOW_SECONDS)

    def state(self, *, selected: dict[str, Any] | None = None, animation: bool = True) -> dict[str, Any]:
        now = time.time()
        accounts = list(self.accounts.values())
        rooms = []
        for room in self.rooms.values():
            item = dict(room)
            item["active"] = self.is_active(room["address"], now)
            rooms.append(item)
        counts = {
            "accounts": len(self.accounts),
            "rooms": len(self.rooms),
            "views": len(self.views),
            "messages": self.message_count,
        }
        return {
            "exists": self.db_exists,
            "db_path": self.db_path,
            "topic_name": self.topic_name,
            "accounts": accounts,
            "rooms": rooms,
            "views": self.views,
            "counts": counts,
            "events": list(self.events)[-120:],
            "selected": selected or {},
            "animation": animation,
            "senders": dict(self.senders),
        }

    def recent_lines(self, limit: int = 3) -> Iterable[str]:
        for ev in list(self.events)[-limit:]:
            ts = time.strftime("%H:%M", time.localtime(ev.get("sent_at") or 0))
            yield f"{ts} {ev.get('sender')} → {ev.get('room')}: {ev.get('body_preview')}"


def account_kind(address: str) -> str:
    """Colour/kind of an account, derived from the address's first segment."""
    head = (address or "").split("/", 1)[0].strip()
    known = ("ghost", "emanation", "agent", "assistant", "system")
    if head in known:
        return head
    if head.startswith("work"):
        return "work"
    return "other"
