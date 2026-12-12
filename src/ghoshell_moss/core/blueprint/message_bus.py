"""MessageBus — an address-addressed room plane.

An **address** is the identity: a non-empty, ``/``-separated string, unique in the
store and immutable after creation. A **room** is ``owner:name`` — the owner is the
address before the colon. Every account holds a **view** per room: the roles it
carries there, a cursor, and unread/total counters. A **message** is stored once
in the room and broadcast; a view sees it when the message's ``audience`` roles
intersect the view's roles, or when the view belongs to the room owner.

There is no workspace, no policy table, and no role definition: roles are tags,
assigned by the room owner when a view is added. The store is the truth; the
broadcast is only a hint that something new landed.

Synchronous by design: every store/bus call performs blocking IO (sqlite or a
transport) and never creates a task. In an asyncio context, call it from
``asyncio.to_thread`` or a dedicated worker thread — never directly on the loop.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from pydantic import BaseModel, Field, field_validator

from ghoshell_moss.message import unique_id

__all__ = [
    "AccountInfo",
    "Message",
    "MessageBox",
    "MessageBus",
    "MessageStore",
    "Room",
    "RoomInfo",
    "View",
    "make_room_address",
    "parse_room_address",
    "validate_address",
    "validate_notice_level",
    "validate_role",
    "validate_room_name",
]

_ROOM_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ROLE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_NOTICE_LEVELS = frozenset({"state", "hint", "silent"})


def _text(value: str, *, what: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{what} must be a non-empty string")
    return text


def validate_address(value: str) -> str:
    """Validate one account address and return its canonical form.

    The convention is ``kind/name[/id]``, but it is not enforced: the only
    invariants are non-empty ``/``-separated segments and no ``:`` (which
    separates a room from its owner). Addresses are identities, so they are
    immutable once created.
    """
    text = _text(value, what="address")
    if ":" in text:
        raise ValueError(
            f"invalid address {value!r}: ':' is reserved for the room separator"
        )
    parts = text.split("/")
    if any(not part or part != part.strip() for part in parts):
        raise ValueError(
            f"invalid address {value!r}: use non-empty segments separated by '/', "
            "with no leading/trailing whitespace"
        )
    if len(text) > 256:
        raise ValueError(f"invalid address {value!r}: too long (max 256 characters)")
    return "/".join(parts)


def validate_role(value: str) -> str:
    """Validate one role tag — a classification label, not an address."""
    text = _text(value, what="role")
    if not _ROLE.match(text):
        raise ValueError(
            f"invalid role {value!r}: use letters, digits, '_', '.', ':' and '-', "
            "start with a letter or digit, at most 64 characters"
        )
    return text


def validate_notice_level(value: str) -> str:
    text = _text(value, what="notice_level")
    if text not in _NOTICE_LEVELS:
        raise ValueError(
            f"invalid notice_level {value!r}: use one of {', '.join(sorted(_NOTICE_LEVELS))}"
        )
    return text


def parse_room_address(value: str) -> tuple[str, str]:
    """Split ``owner:name`` and validate both parts; return ``(owner, name)``."""
    text = _text(value, what="room address")
    if text.count(":") != 1:
        raise ValueError(
            f"invalid room address {value!r}: expected exactly one ':' separating "
            "the owner address and the room name"
        )
    owner, name = text.split(":", 1)
    validate_address(owner)
    if not _ROOM_NAME.match(name):
        raise ValueError(
            f"invalid room name {name!r}: use lowercase letters, digits, '_' and '-', "
            "start with a letter or digit, at most 64 characters"
        )
    return owner, name


def validate_room_name(name: str) -> str:
    text = _text(name, what="room name")
    if not _ROOM_NAME.match(text):
        raise ValueError(
            f"invalid room name {name!r}: use lowercase letters, digits, '_' and '-', "
            "start with a letter or digit, at most 64 characters"
        )
    return text


def make_room_address(owner: str, name: str) -> str:
    """Build a canonical room address from its owner and name."""
    return f"{validate_address(owner)}:{validate_room_name(name)}"


class Message(BaseModel):
    """One stored message — the same envelope the broadcast carries."""

    msg_id: str = Field(
        default_factory=unique_id,
        description="writer-minted identity; the idempotency key for append",
    )
    seq: int = Field(default=0, description="assigned by the store on append; 0 before storage")
    room: str = Field(description="room address, e.g. `ghost/moss:general`")
    sender: str = Field(description="sender account address")
    audience: tuple[str, ...] = Field(
        default_factory=tuple,
        description="role tags that may see it; empty = every view in the room",
    )
    body: str = Field(default="", description="the payload, always a string")
    tags: tuple[str, ...] = Field(default_factory=tuple, description="classification labels")
    message_type: str = Field(default="", description="serialization convention; empty = text")
    created_at: float = Field(
        default_factory=lambda: round(time.time(), 4),
        description="writer clock, epoch seconds",
    )

    @field_validator("msg_id")
    @classmethod
    def _msg_id(cls, value: str) -> str:
        return _text(value, what="msg_id")

    @field_validator("room")
    @classmethod
    def _room(cls, value: str) -> str:
        owner, name = parse_room_address(value)
        return f"{owner}:{name}"

    @field_validator("sender")
    @classmethod
    def _sender(cls, value: str) -> str:
        return validate_address(value)

    @field_validator("audience")
    @classmethod
    def _audience(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(validate_role(role) for role in value)

    @field_validator("tags")
    @classmethod
    def _tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(validate_role(tag) for tag in value)

    @field_validator("message_type")
    @classmethod
    def _message_type(cls, value: str) -> str:
        text = str(value or "").strip()
        if text and not re.match(r"^[a-z0-9][a-z0-9._/-]{0,63}$", text):
            raise ValueError(
                f"invalid message_type {value!r}: use lowercase letters, digits, "
                "'.', '_', '-' and '/'"
            )
        return text


class AccountInfo(BaseModel):
    """One account in the store — the address is its identity."""

    address: str
    description: str = ""
    created_at: float
    archived_at: float | None = None

    @field_validator("address")
    @classmethod
    def _address(cls, value: str) -> str:
        return validate_address(value)


class RoomInfo(BaseModel):
    """One room — ``owner:name``; the owner is the address prefix."""

    address: str
    owner: str
    name: str
    created_at: float
    archived_at: float | None = None

    @field_validator("address")
    @classmethod
    def _address(cls, value: str) -> str:
        owner, name = parse_room_address(value)
        return f"{owner}:{name}"

    @field_validator("owner")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_address(value)


class View(BaseModel):
    """One account's read model of one room.

    ``roles`` decides what the account may see; ``can_send`` decides whether it
    may post; ``cursor`` / ``total`` / ``unread`` are the read state. Having a
    view is what "being in the room" means.
    """

    account: str
    room: str
    roles: tuple[str, ...] = ()
    can_send: bool = True
    cursor: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)
    unread: int = Field(default=0, ge=0)
    notice_level: str = "hint"

    @field_validator("account")
    @classmethod
    def _account(cls, value: str) -> str:
        return validate_address(value)

    @field_validator("room")
    @classmethod
    def _room(cls, value: str) -> str:
        owner, name = parse_room_address(value)
        return f"{owner}:{name}"

    @field_validator("roles")
    @classmethod
    def _roles(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(validate_role(role) for role in value)

    @field_validator("notice_level")
    @classmethod
    def _notice_level(cls, value: str) -> str:
        return validate_notice_level(value)


class MessageStore(ABC):
    """Durable storage: accounts, rooms, views, messages.

    Every method is **blocking IO** and synchronous on purpose; the caller owns
    the thread/loop discipline (in asyncio, offload with ``asyncio.to_thread``).
    An implementation must be safe to call from several processes at once (sqlite
    does this with WAL), and must return the stored form of a message.
    """

    @abstractmethod
    def ensure_account(self, address: str, description: str = "") -> AccountInfo:
        """Create the account if absent; return the existing one unchanged."""
        ...

    @abstractmethod
    def get_account(self, address: str) -> AccountInfo | None:
        ...

    @abstractmethod
    def ensure_room(self, owner: str, name: str) -> RoomInfo:
        """Create the room if absent; ensure the owner has an owner-role view."""
        ...

    @abstractmethod
    def get_room(self, address: str) -> RoomInfo | None:
        ...

    @abstractmethod
    def add_view(
        self,
        account: str,
        room: str,
        roles: Sequence[str] = (),
        can_send: bool = True,
        notice_level: str = "hint",
    ) -> View:
        """Add or update one member's view; an existing cursor is preserved."""
        ...

    @abstractmethod
    def remove_view(self, account: str, room: str) -> None:
        """Remove one member's view. Messages are not deleted."""
        ...

    @abstractmethod
    def get_view(self, account: str, room: str) -> View | None:
        ...

    @abstractmethod
    def list_views(self, account: str) -> list[View]:
        """The account's views, most-unread first."""
        ...

    @abstractmethod
    def room_views(self, room: str) -> list[View]:
        """Every view in one room — the member list."""
        ...

    @abstractmethod
    def append(self, message: Message) -> Message:
        """Store one message, assign ``seq``, and bump the matching views' counters.

        Appending an already-stored ``msg_id`` is idempotent: the existing row is
        returned and no second row is written.
        """
        ...

    @abstractmethod
    def fetch(self, account: str, room: str, after: int, limit: int) -> list[Message]:
        """Messages visible to ``account``'s view with ``seq > after``, oldest first."""
        ...

    @abstractmethod
    def advance(self, account: str, room: str, seq: int, read: int = 0) -> View:
        """Advance a cursor; ``read`` messages are removed from the unread count."""
        ...

    @abstractmethod
    def mark_read(self, account: str, room: str) -> View:
        """Move the cursor to the room's latest seq and clear unread."""
        ...

    @abstractmethod
    def close(self) -> None:
        ...


class MessageBox(ABC):
    """One account's handle on the plane — what ``Matrix.message_box()`` returns.

    A box can open its own rooms (``room(name)``), inspect the rooms it has views
    in (``views()`` / ``view(room)``), read them (``read``), and post
    (``send``). Management verbs on a room (``add`` / ``remove``) are only legal
    for the room owner.
    """

    @property
    @abstractmethod
    def address(self) -> str:
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        ...

    @abstractmethod
    def room(self, name: str) -> "Room":
        """Open (or create) a room under this account's address."""
        ...

    @abstractmethod
    def room_at(self, address: str) -> "Room":
        """Open a handle to an existing room (a member may hold one; management is owner-only)."""
        ...

    @abstractmethod
    def views(self) -> list[View]:
        """Every room this account has a view in, most-unread first."""
        ...

    @abstractmethod
    def view(self, room: str) -> View | None:
        """The view for one room address, or None when not a member."""
        ...

    @abstractmethod
    def read(self, room: str, limit: int = 10) -> list[Message]:
        """Read visible messages after the view's cursor and advance it."""
        ...

    @abstractmethod
    def mark_read(self, room: str) -> View:
        """Mark the whole room read."""
        ...

    @abstractmethod
    def set_notice(self, room: str, level: str) -> View:
        """Change this account's own notice level in one room.

        ``state`` is the persistent state face, ``hint`` shows only while the
        room has unread messages, and ``silent`` only adds to the aggregate
        unread count. The cursor and counters are preserved.
        """
        ...

    @abstractmethod
    def on_update(self, callback: Callable[[Message], None]) -> Callable[[], None]:
        """Register a local callback for messages visible to this account.

        The callback is a **hint**, not the body: it runs on the thread that
        stored the message (the sender's thread, or the topic window's executor
        thread). It must be fast and **thread-safe**: use the project's
        ``ThreadSafeEvent.set()`` (or another thread-safe primitive), never an
        ``asyncio.Event``/``asyncio.Queue`` directly from that thread. The body is
        read through ``read``; the callback only says "something new is here".
        Returns an unsubscribe function.
        """
        ...

    @abstractmethod
    def send(
        self,
        room: str,
        body: str,
        *,
        audience: Sequence[str] = (),
        tags: Sequence[str] = (),
        message_type: str = "",
    ) -> Message:
        """Post one message to a room this account is a member of."""
        ...


class Room(ABC):
    """One room handle — management for the owner, posting for a member."""

    @property
    @abstractmethod
    def address(self) -> str:
        ...

    @property
    @abstractmethod
    def owner(self) -> str:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def add(
        self,
        account: str,
        *,
        roles: Sequence[str] = (),
        can_send: bool = True,
        notice_level: str = "hint",
    ) -> View:
        """Owner only: add or update a member's view."""
        ...

    @abstractmethod
    def remove(self, account: str) -> None:
        """Owner only: remove a member's view; the log stays."""
        ...

    @abstractmethod
    def members(self) -> list[View]:
        """The room's views (the member list)."""
        ...

    @abstractmethod
    def send(
        self,
        body: str,
        *,
        audience: Sequence[str] = (),
        tags: Sequence[str] = (),
        message_type: str = "",
    ) -> Message:
        """Post as the room owner (the handle is opened through the owner box)."""
        ...


class MessageBus(ABC):
    """The process-wide message plane: one store, one broadcaster, many accounts.

    The bus is synchronous and blocking. It is safe to call from several threads,
    but an asyncio consumer must offload it to a worker thread.
    """

    @abstractmethod
    def account(self, address: str | None = None) -> MessageBox:
        """Resolve an account (get-or-create). ``None`` = the default ghost account."""
        ...

    @abstractmethod
    def close(self) -> None:
        ...
