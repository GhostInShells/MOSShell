"""Concrete message-plane bus over the sqlite store.

The bus is the orchestration layer: it resolves accounts, opens rooms, checks
``can_send``, appends messages, and publishes the broadcast hint. The store is
the truth; the broadcaster is best-effort.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Sequence

from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.core.blueprint.message_bus import (
    ANNOUNCEMENT_MESSAGE_TYPE,
    INBOX_NAME,
    Message,
    MessageBox,
    MessageBus,
    MessageStore,
    Room,
    RoomInfo,
    View,
    inbox_address,
    normalize_mail_body,
    resolve_room_address,
    validate_address,
)
from ghoshell_moss.core.helpers.asyncio_utils import ThreadSafeEvent

__all__ = ["LocalMessageBus"]


class LocalMessageBus(MessageBus):
    """One process's message plane — a store, a broadcaster, a default account."""

    def __init__(
        self,
        store: MessageStore,
        *,
        default_account: str | None = None,
        logger: LoggerItf | None = None,
    ):
        self._store = store
        self._publish: Callable[[Message], None] | None = None
        self._default_account = (
            validate_address(default_account) if default_account else None
        )
        self._logger = logger or get_moss_logger()
        self._closed = False
        self._listeners: dict[str, list[Callable[[Message], None]]] = {}
        self._listener_lock = threading.RLock()
        self._seen: dict[str, deque[str]] = {}
        self._seen_sets: dict[str, set[str]] = {}

    @property
    def store(self) -> MessageStore:
        return self._store

    @property
    def default_account(self) -> str | None:
        return self._default_account

    def attach_publisher(self, publish: Callable[[Message], None] | None) -> None:
        """Attach the concrete transport's publish hook after construction.

        The transport needs this bus's ``dispatch`` to hand remote messages back
        to the local listeners, so it cannot be built before the bus exists.
        """
        self._publish = publish

    def register_listener(
        self, account: str, callback: Callable[[Message], None]
    ) -> Callable[[], None]:
        """Register one account-scoped callback; returns an unsubscribe function."""
        account = validate_address(account)
        with self._listener_lock:
            self._listeners.setdefault(account, []).append(callback)

        def _unsubscribe() -> None:
            with self._listener_lock:
                callbacks = self._listeners.get(account)
                if callbacks is None:
                    return
                try:
                    callbacks.remove(callback)
                except ValueError:
                    return
                if not callbacks:
                    self._listeners.pop(account, None)

        return _unsubscribe

    def dispatch(self, message: Message) -> None:
        """Deliver one stored message to local account listeners.

        Public-internal: the local send path calls this after storing, and the
        transport calls it after appending a remote message. Visibility is
        checked against the room owner and the account's view; the sender is
        never woken by its own message. Callbacks run on the calling thread
        (sender thread or topic executor), so they must be thread-safe.
        """
        room = self._store.get_room(message.room)
        if room is None:
            return
        with self._listener_lock:
            snapshot = [
                (account, tuple(callbacks))
                for account, callbacks in self._listeners.items()
                if callbacks
            ]
        audience = set(message.audience)
        for account, callbacks in snapshot:
            if account == message.sender:
                continue
            if account != room.owner:
                view = self._store.get_view(account, message.room)
                if view is None:
                    continue
                if audience and not set(view.roles) & audience:
                    continue
            with self._listener_lock:
                seen = self._seen_sets.get(account)
                if seen is not None and message.msg_id in seen:
                    continue
                self._remember(account, message.msg_id)
            for callback in callbacks:
                try:
                    callback(message)
                except Exception:
                    self._logger.exception(
                        "messagebox: update callback failed for %s", message.msg_id
                    )

    def _remember(self, account: str, msg_id: str) -> None:
        seen = self._seen.get(account)
        if seen is None:
            seen = deque(maxlen=2048)
            self._seen[account] = seen
            self._seen_sets[account] = set()
        if len(seen) == seen.maxlen:
            self._seen_sets[account].discard(seen[0])
        seen.append(msg_id)
        self._seen_sets[account].add(msg_id)

    def account(self, address: str | None = None) -> MessageBox:
        if self._closed:
            raise RuntimeError("messagebox: bus is closed")
        if address is None:
            if self._default_account is None:
                raise RuntimeError(
                    "messagebox: no default account; pass an explicit address "
                    "(no ghost is running in this environment)"
                )
            address = self._default_account
        info = self._store.ensure_account(address)
        return SqliteMessageBox(self, info)

    def _send(
        self,
        sender: str,
        room: str,
        body: str,
        *,
        audience: Sequence[str] = (),
        mentions: Sequence[str] = (),
        tags: Sequence[str] = (),
        message_type: str = "",
    ) -> Message:
        room = resolve_room_address(room)
        view = self._store.get_view(sender, room)
        if view is None:
            info = self._store.get_room(room)
            if info is None:
                raise ValueError(f"messagebox: room {room!r} does not exist")
            if info.name == INBOX_NAME:
                # An inbox is open to every sender; a sender view records the write.
                view = self._store.add_view(sender, room, notice_level="hint")
            else:
                raise PermissionError(
                    f"messagebox: account {sender!r} has no view in room {room!r}"
                )
        if not view.can_send:
            raise PermissionError(
                f"messagebox: account {sender!r} is read-only in room {room!r}"
            )
        if mentions:
            aliases = {
                member.alias for member in self._store.room_views(room) if member.alias
            }
            unknown = [mention for mention in mentions if mention not in aliases]
            if unknown:
                raise ValueError(
                    f"messagebox: unknown mention(s) in room {room!r}: "
                    + ", ".join(unknown)
                )
        message = Message(
            room=room,
            sender=sender,
            body=body,
            audience=tuple(audience),
            mentions=tuple(mentions),
            tags=tuple(tags),
            message_type=message_type,
        )
        return self._append(message)

    def _append(self, message: Message) -> Message:
        """Store one message and broadcast its hint — the shared write path."""
        stored = self._store.append(message)
        self.dispatch(stored)
        if self._publish is not None:
            try:
                self._publish(stored)
            except Exception:
                self._logger.exception(
                    "messagebox: broadcast failed for %s", stored.msg_id
                )
        return stored

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._listener_lock:
            self._listeners.clear()
            self._seen.clear()
            self._seen_sets.clear()
        self._store.close()


class SqliteMessageBox(MessageBox):
    """One account's handle on the bus."""

    def __init__(self, bus: LocalMessageBus, info):
        self._bus = bus
        self._info = info

    @property
    def address(self) -> str:
        return self._info.address

    @property
    def description(self) -> str:
        return self._info.description

    def room(self, name: str) -> Room:
        info = self._bus.store.ensure_room(self._info.address, name)
        return SqliteRoom(self._bus, info, self._info.address)

    def room_at(self, address: str) -> Room:
        address = resolve_room_address(address)
        info = self._bus.store.get_room(address)
        if info is None:
            raise ValueError(f"messagebox: room {address!r} does not exist")
        return SqliteRoom(self._bus, info, self._info.address)

    def views(self) -> list[View]:
        return self._bus.store.list_views(self._info.address)

    def view(self, room: str) -> View | None:
        return self._bus.store.get_view(self._info.address, resolve_room_address(room))

    def read(self, room: str, limit: int = 10, offset: int | None = None) -> list[Message]:
        room = resolve_room_address(room)
        view = self.view(room)
        if view is None:
            raise PermissionError(
                f"messagebox: account {self._info.address!r} has no view in room {room!r}"
            )
        if offset is not None:
            return self._bus.store.fetch(
                self._info.address, room, int(offset), limit,
            )
        messages = self._bus.store.fetch(self._info.address, room, view.cursor, limit)
        if messages:
            # Only messages from other senders count toward unread: a page may contain
            # this account's own messages, which never raised unread in the first place.
            read = sum(1 for m in messages if m.sender != self._info.address)
            self._bus.store.advance(
                self._info.address,
                room,
                messages[-1].seq,
                read=read,
            )
        return messages

    def mark_read(self, room: str) -> View:
        return self._bus.store.mark_read(self._info.address, resolve_room_address(room))

    def set_notice(self, room: str, level: str) -> View:
        room = resolve_room_address(room)
        view = self._view_or_error(room)
        return self._bus.store.add_view(
            self._info.address,
            room,
            roles=view.roles,
            alias=view.alias,
            can_send=view.can_send,
            notice_level=level,
            priority=view.priority,
            perceive=view.perceive,
        )

    def set_perceive(self, room: str, mode: str) -> View:
        room = resolve_room_address(room)
        view = self._view_or_error(room)
        return self._bus.store.add_view(
            self._info.address,
            room,
            roles=view.roles,
            alias=view.alias,
            can_send=view.can_send,
            notice_level=view.notice_level,
            priority=view.priority,
            perceive=mode,
        )

    def _view_or_error(self, room: str) -> View:
        view = self._bus.store.get_view(self._info.address, room)
        if view is None:
            raise PermissionError(
                f"messagebox: account {self._info.address!r} has no view in room {room!r}"
            )
        return view

    def set_priority(self, room: str, priority: str) -> View:
        room = resolve_room_address(room)
        view = self._view_or_error(room)
        return self._bus.store.add_view(
            self._info.address,
            room,
            roles=view.roles,
            alias=view.alias,
            can_send=view.can_send,
            notice_level=view.notice_level,
            priority=priority,
            perceive=view.perceive,
        )

    def on_update(self, callback: Callable[[Message], None]) -> Callable[[], None]:
        return self._bus.register_listener(self._info.address, callback)

    async def wait(self, room: str = "", timeout: float = 10.0) -> Message | None:
        account = self._info.address
        resolved = resolve_room_address(room) if room else inbox_address(account)
        # An account without a view never gets update callbacks — fail early.
        self._view_or_error(resolved)
        event = ThreadSafeEvent()

        def _on_update(message: Message) -> None:
            if message.room == resolved and message.sender != account:
                event.set()

        discard = self.on_update(_on_update)
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        try:
            while True:
                view = self._bus.store.get_view(account, resolved)
                if view is None:
                    raise PermissionError(
                        f"messagebox: account {account!r} has no view in room {resolved!r}"
                    )
                for message in self._bus.store.fetch(account, resolved, view.cursor, 20):
                    if message.sender != account:
                        return message
                if deadline is None:
                    await event.wait()
                else:
                    left = deadline - time.monotonic()
                    if left <= 0.0:
                        return None
                    try:
                        await asyncio.wait_for(event.wait(), timeout=left)
                    except asyncio.TimeoutError:
                        return None
                event.clear()
        finally:
            discard()

    def send(
        self,
        room: str,
        body: str | MossMessage | Sequence[MossMessage],
        *,
        audience: Sequence[str] = (),
        mentions: Sequence[str] = (),
        tags: Sequence[str] = (),
        message_type: str = "",
    ) -> Message:
        text, message_type = normalize_mail_body(body, message_type)
        return self._bus._send(
            self._info.address,
            room,
            text,
            audience=audience,
            mentions=mentions,
            tags=tags,
            message_type=message_type,
        )


class SqliteRoom(Room):
    """One room handle — management for the owner, posting for a member."""

    def __init__(self, bus: LocalMessageBus, info, sender: str):
        self._bus = bus
        self._info = info
        self._sender = sender

    @property
    def address(self) -> str:
        return self._info.address

    @property
    def owner(self) -> str:
        return self._info.owner

    @property
    def name(self) -> str:
        return self._info.name

    @property
    def description(self) -> str:
        return self._info.description

    @property
    def announcement(self) -> str:
        return self._info.announcement

    def _check_owner(self) -> None:
        if self._info.owner != self._sender:
            raise PermissionError(
                f"messagebox: only the room owner may manage {self._info.address!r}"
            )

    def set_description(self, text: str) -> RoomInfo:
        self._check_owner()
        self._info = self._bus.store.update_room(self._info.address, description=text)
        return self._info

    def set_announcement(self, text: str) -> RoomInfo:
        self._check_owner()
        self._info = self._bus.store.update_room(self._info.address, announcement=text)
        self._bus._append(Message(
            room=self._info.address,
            sender=self._info.owner,
            body=text,
            message_type=ANNOUNCEMENT_MESSAGE_TYPE,
        ))
        return self._info

    def add(
        self,
        account: str,
        *,
        roles: Sequence[str] = (),
        alias: str | None = None,
        can_send: bool = True,
        notice_level: str = "hint",
        priority: str | None = None,
        perceive: str | None = None,
    ) -> View:
        self._check_owner()
        existing = self._bus.store.get_view(account, self._info.address)
        if alias is None:
            alias = existing.alias if existing is not None else ""
        if priority is None:
            priority = existing.priority if existing is not None else "background"
        if perceive is None:
            perceive = existing.perceive if existing is not None else "all"
        return self._bus.store.add_view(
            account,
            self._info.address,
            roles=roles,
            alias=alias,
            can_send=can_send,
            notice_level=notice_level,
            priority=priority,
            perceive=perceive,
        )

    def remove(self, account: str) -> None:
        self._check_owner()
        if account == self._info.owner:
            raise PermissionError("messagebox: the owner's own view cannot be removed")
        self._bus.store.remove_view(account, self._info.address)

    def members(self) -> list[View]:
        if (
            self._sender != self._info.owner
            and self._bus.store.get_view(self._sender, self._info.address) is None
        ):
            raise PermissionError(
                f"messagebox: account {self._sender!r} is not in room {self._info.address!r}"
            )
        return self._bus.store.room_views(self._info.address)

    def send(
        self,
        body: str | MossMessage | Sequence[MossMessage],
        *,
        audience: Sequence[str] = (),
        mentions: Sequence[str] = (),
        tags: Sequence[str] = (),
        message_type: str = "",
    ) -> Message:
        text, message_type = normalize_mail_body(body, message_type)
        return self._bus._send(
            self._sender,
            self._info.address,
            text,
            audience=audience,
            mentions=mentions,
            tags=tags,
            message_type=message_type,
        )
