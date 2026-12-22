"""A pull-only message box channel for one account's views | system-management | beta

The channel is one **account's** face on the message plane: its ``uid`` is the account
address, and every channel instance reads, marks, archives and sends as that account. The
plane itself is one sqlite store behind ``MessageBus``; the account handle is resolved
from the runtime's IoC when it is first used, so the same channel definition serves the
ego, every emanation, and any script that has a channel context. If no ``MessageBus`` is
registered, the channel says so and does nothing else — mounting is a composition-root
decision, not a boot crash.

The command face is the flat read surface plus the simple room actions: ``rooms`` /
``read`` / ``send`` / ``mark_read`` / ``notice`` / ``archive`` / ``unarchive`` /
``perceive`` / ``priority`` / ``members``. The warm face is three named notices:
``rooms`` (the aggregate), ``unread`` (the newest three unread rooms, with their mention
counts), and one short-keyed hint-index entry per unread hint room whose value is the
full room address.

Account and room management — creating rooms, adding or removing views, assigning roles
and aliases, the description and announcement, a send with roles — is the **gated object
channel** ``admin`` hanging below this channel: ``mount_child("admin")`` opens it, and its
``call(self)`` code is written against the ``MessageBox`` interface.

Example::

    from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel

    main.import_channels(new_messagebox_channel("ghost/moss"))
    body.import_channels(new_messagebox_channel("emanation/explorer/topic"))
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import threading
import time
from collections.abc import Callable
from datetime import datetime

from ghoshell_moss.channels.object_channel import new_object_channel
from ghoshell_moss.core.blueprint.message_bus import (
    MOSS_MESSAGE_TYPE,
    Message,
    MessageBox,
    MessageBus,
    View,
    decode_moss_messages,
    resolve_room_address,
)
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel, new_prime_channel
from ghoshell_moss.core.concepts.command import Observe
from ghoshell_moss.message import Message as MossMessage

__all__ = ["new_messagebox_channel"]


def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def _stamp(value: float) -> str:
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")


def _age(seconds: float) -> str:
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m"
    if total < 86400:
        return f"{total // 3600}h"
    return f"{total // 86400}d"


def _notice_name(room: str) -> str:
    """A short stable key for one room's hint-index entry — a tag token, not the address."""
    return "room_" + hashlib.sha1(room.encode("utf-8")).hexdigest()[:8]


def _render_view(view: View, *, show_account: bool = False) -> str:
    roles = ", ".join(view.roles) or "-"
    writable = "send" if view.can_send else "read-only"
    who = f"{view.account} · " if show_account else ""
    alias = f" · alias: {view.alias}" if view.alias else ""
    mentions = f" · mentions: {view.mentioned}" if view.mentioned else ""
    return (
        f"{who}{view.room} · roles: {roles}{alias} · unread {view.unread}/{view.total}"
        f"{mentions} · {writable} · notice: {view.notice_level} · "
        f"perceive: {view.perceive} · priority: {view.priority}"
    )


def _render_member(view: View, *, viewer: str, owner: str) -> str:
    roles = ", ".join(view.roles) or "-"
    alias = view.alias or "-"
    if viewer == owner:
        writable = "send" if view.can_send else "read-only"
        return f"{view.account} · alias: {alias} · roles: {roles} · {writable}"
    return f"{alias} · roles: {roles}"


def _message_header(message: Message) -> str:
    bits = [f"#{message.seq}", message.sender, _stamp(message.created_at)]
    if message.audience:
        bits.append(f"roles: {', '.join(message.audience)}")
    if message.mentions:
        bits.append(f"at: {', '.join(message.mentions)}")
    if message.message_type:
        bits.append(message.message_type)
    return " · ".join(bits)


def _render_message(message: Message) -> str:
    body = message.body or "(empty)"
    return "\n".join(
        [_message_header(message), *("  " + line for line in body.splitlines())]
    )


def _message_to_moss(message: Message) -> list[MossMessage]:
    """One stored message → the moss Messages the model reads.

    A body whose ``message_type`` is the moss-message serialization convention is decoded
    into its moss Messages (content blocks — images included) right after a header line;
    a plain message is rendered as header + indented text.
    """
    header = _message_header(message)
    if message.message_type == MOSS_MESSAGE_TYPE:
        try:
            decoded = decode_moss_messages(message.body)
        except Exception:
            decoded = None
        if decoded:
            return [
                MossMessage.new(tag="messagebox").with_content(header),
                *decoded,
            ]
    body = message.body or "(empty)"
    text = "\n".join([header, *("  " + line for line in body.splitlines())])
    return [MossMessage.new(tag="messagebox").with_content(text)]


def _render_named_notices(views: list[View], *, now: float | None = None) -> dict[str, str | None]:
    """The named-notice face: ``rooms`` (aggregate), ``unread`` (newest 3), hint index.

    ``hint`` rooms appear in the stable index (short key -> full room address) while
    unread, and are eligible for the ``unread`` notice. ``silent`` rooms never get a
    named index entry; they appear in the ``unread`` list and aggregate, carrying their
    mention count. ``archive`` rooms are hidden from the index and the unread notice;
    only the aggregate counts them. Mentions are tracked for every view, so a silent
    room still reports how many mentions are waiting.
    """
    hint = [view for view in views if view.notice_level == "hint"]
    silent = [view for view in views if view.notice_level == "silent"]
    archived = [view for view in views if view.notice_level == "archive"]
    unread = [view for view in hint + silent if view.unread > 0]
    aggregate = f"{len(views)} rooms · {len(unread)} unread · {len(archived)} archived"
    if silent:
        aggregate += f" · {len(silent)} silent"
    notices: dict[str, str | None] = {"rooms": aggregate}
    stamp = time.time() if now is None else now
    newest = sorted(unread, key=lambda view: view.last_at, reverse=True)[:3]
    if newest:
        lines = []
        for view in newest:
            line = f"[{view.room}] · {view.unread} unread"
            if view.mentioned:
                line += f" · mentions {view.mentioned}"
            if view.notice_level == "silent":
                line += " · silent"
            line += f" · {_age(stamp - view.last_at)}"
            lines.append(line)
        notices["unread"] = "\n".join(lines)
    else:
        notices["unread"] = "none"
    for view in hint:
        if view.unread > 0:
            notices[_notice_name(view.room)] = view.room
    return notices


def _render_room_detail(box: MessageBox, room: str) -> str:
    view = box.view(room)
    if view is None:
        return f"{room}: no view"
    handle = box.room_at(view.room)
    lines = [
        f"room: {handle.address}",
        f"owner: {handle.owner}",
        f"description: {handle.description or '(none)'}",
        f"announcement: {handle.announcement or '(none)'}",
        f"roles: {', '.join(view.roles) or '-'}",
        f"unread: {view.unread}/{view.total}",
        f"mentioned: {view.mentioned}",
        f"notice: {view.notice_level}",
        f"perceive: {view.perceive}",
        f"priority: {view.priority}",
        f"can_send: {view.can_send}",
        "members:",
    ]
    for member in handle.members():
        lines.append("  " + _render_member(member, viewer=box.address, owner=handle.owner))
    return "\n".join(lines)


def _render_read_state(view: View) -> str:
    """The post-read view state, in the warm notice's vocabulary.

    ``read`` clears the unread counter at the moment it returns the messages. The receipt
    carries the updated state itself — unread/total and the newest message's timestamp — so
    the reader learns "unread is now zero" (or "N unread remain") from the answer it just got,
    instead of waiting a frame for the notice to catch up.
    """
    last = _stamp(view.last_at) if view.last_at else "-"
    return f"unread {view.unread}/{view.total} · last {last}"


class _ViewSnapshot:
    """The channel's read model of its own account views — notices read it, never the store.

    Meta refresh can run many times per turn (every interpreter call, every observe) while
    ``MessageBox.views()`` is SQLite behind a lock. Rendering the named notice from a fresh
    query on every call turned the read path into I/O. So the two rhythms are separate:

    - ``invalidate()`` — the box's ``on_update`` callback (a message from another account),
      every mutating command of this channel, and the admin object channel set it dirty;
    - ``needs_refresh()`` — also due after a short TTL, catching view changes that never raised
      an event (e.g. administration from another process);
    - ``update(views)`` — the async ``refresh_meta`` hook stores the fresh snapshot;
    - ``notices()`` — the named-notice callback only renders from memory.
    """

    def __init__(self, *, ttl: float = 2.0) -> None:
        self._ttl = max(0.0, float(ttl))
        self._lock = threading.Lock()
        self._views: list[View] | None = None
        self._dirty = True
        self._refreshed_at = 0.0

    def invalidate(self) -> None:
        with self._lock:
            self._dirty = True

    def needs_refresh(self) -> bool:
        with self._lock:
            if self._views is None or self._dirty:
                return True
            return (time.monotonic() - self._refreshed_at) >= self._ttl

    def update(self, views: list[View]) -> None:
        with self._lock:
            self._views = list(views)
            self._dirty = False
            self._refreshed_at = time.monotonic()

    def notices(self, *, now: float | None = None) -> dict[str, str | None] | None:
        with self._lock:
            views = self._views
        if views is None:
            return None
        return _render_named_notices(views, now=now)


class _LazyBox:
    """The account handle resolved at use time — the bus may be registered after the channel.

    The gated ``admin`` object channel binds this proxy as ``self``; attribute access on it
    is forwarded to the live ``MessageBox`` handle of this channel's account. Every access
    also invalidates the notice snapshot: the management code runs arbitrary mutating verbs
    through this proxy and raises no event for the view changes it makes.
    """

    def __init__(
        self,
        resolve: Callable[[], MessageBox | None],
        on_access: Callable[[], None] | None = None,
    ):
        self._resolve = resolve
        self._on_access = on_access

    def __getattr__(self, item: str):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        if self._on_access is not None:
            self._on_access()
        box = self._resolve()
        if box is None:
            raise RuntimeError(
                "message box is not mounted: no MessageBus is registered in this runtime"
            )
        return getattr(box, item)


def new_messagebox_channel(
    address: str = "",
    *,
    name: str = "messagebox",
    description: str | None = None,
    instruction: str | None = None,
    box: MessageBox | None = None,
    notice_ttl: float = 2.0,
) -> PrimeChannel:
    """Build the message box channel for one account.

    :param address: the account address; empty = the bus's default ghost account. The
        handle is resolved from the runtime's ``MessageBus`` when the channel is first
        used; ``box`` is the explicit injection for tests or callers that already hold a
        handle. The channel's ``uid`` is the account address.
    :param name: the channel name.
    :param description: override the static description.
    :param instruction: override the generated instruction.
    :param box: an explicit account handle; when given, its address is used when
        ``address`` is empty.
    :param notice_ttl: how long the notice snapshot may serve without a fresh store read
        (its update rhythm is independent of the meta-refresh read rhythm).
    """
    if description is None:
        description = (
            "MessageBox — a pull-only room plane for one account: views, cursors, and "
            "role-tagged messages."
        )
    uid = address or (box.address if box is not None else "")
    chan = new_prime_channel(name=name, description=description, gate=True, uid=uid)
    cache = _ViewSnapshot(ttl=notice_ttl)

    # The resolved handle is cached for one runtime bracket: resolving it (``bus.account``)
    # touches the store, and the instruction/notice paths are evaluated on every meta refresh.
    # ``close`` drops it so a later runtime resolves against whatever bus it actually holds.
    _resolved: list[MessageBox | None] = [None]

    def _box() -> MessageBox | None:
        if box is not None:
            return box
        if _resolved[0] is not None:
            return _resolved[0]
        try:
            from ghoshell_moss.core.blueprint.channel_builder import CommandUtil

            bus = CommandUtil.get_contract(MessageBus)
        except Exception:
            return None
        if bus is None:
            return None
        try:
            handle = bus.account(address or None)
        except Exception:
            return None
        _resolved[0] = handle
        return handle

    def _missing() -> str:
        return "message box is not mounted: no MessageBus is registered in this runtime"

    _disposers: list[Callable[[], None]] = []
    _listening = False
    _listen_lock = threading.Lock()

    def _listen(current: MessageBox) -> None:
        """Subscribe to this account's message updates — the event marks the snapshot dirty."""
        nonlocal _listening
        with _listen_lock:
            if _listening:
                return
            try:
                _disposers.append(current.on_update(lambda _message: cache.invalidate()))
                _listening = True
            except Exception:
                return

    @chan.build.startup
    async def _watch_updates() -> None:
        current = _box()
        if current is not None:
            _listen(current)

    @chan.build.close
    async def _stop_watch() -> None:
        nonlocal _listening
        with _listen_lock:
            while _disposers:
                dispose = _disposers.pop()
                with contextlib.suppress(Exception):
                    dispose()
            _listening = False
        if box is None:
            _resolved[0] = None

    @chan.build.refresh_meta
    async def _refresh_views() -> None:
        """The update rhythm: refresh the snapshot off the read path, only when due."""
        if not cache.needs_refresh():
            return
        current = _box()
        if current is None:
            return
        _listen(current)
        try:
            views = await asyncio.to_thread(current.views)
        except Exception:
            return
        cache.update(views)

    @chan.build.instruction
    async def _instruction() -> str:
        if instruction is not None:
            return instruction
        current = _box()
        if current is None:
            return "## MessageBox\nNot mounted in this runtime: no MessageBus is registered."
        lines = [
            "## MessageBox (pull-only)",
            f"Your address is `{current.address}`. A room is `owner:name`; a bare account "
            "address means that account's inbox. `rooms` lists the rooms you have views in "
            "(roles, unread/total, writability); `read` pulls messages after your cursor "
            "(or backfills from `offset`, or returns the room detail with `room_detail=True`); "
            "`send` posts to a room, or to a bare account address for that account's inbox "
            "(any sender may write to an inbox); `mark_read` clears one room's unread; "
            "`notice` sets a room's notice level (`hint` named index + unread list + reminder; "
            "`silent` unread list only, with its mention count, no reminder; `archive` hidden); "
            "`archive`/`unarchive` are the hide/bring-back shortcuts; `perceive` sets what "
            "counts as unread (`all` every message, `mention` mentions only — `read` and "
            "`total` are unaffected); `priority` sets how strongly a room's unread reminder may "
            "challenge attention (default `background`); `members` lists who is in a room.",
            "Nothing is pushed: call `read` when you want the news. The warm notices carry the "
            "aggregate (`rooms`), the newest three unread rooms (`unread`, with mention counts) "
            "and one hint-index key per unread hint room (its value is the full room address). "
            "Mentions are always tracked per view; system messages never raise unread.",
            "`send` with an empty `roles` is visible to every view in the room; a non-empty "
            "`roles` is visible only to views holding one of those role tags (the owner always "
            "sees all). `at` mentions member aliases.",
            "Management — create rooms, add/remove views, roles and aliases, description and "
            "announcement, a send with roles — is the gated `admin` object channel: "
            "`mount_child(\"admin\")`, then write `call(self)` against the `MessageBox` "
            "interface.",
        ]
        return "\n\n".join(lines)

    @chan.build.named_notices
    def _named_notices() -> dict[str, str | None]:
        # Memory only: the snapshot is refreshed by ``refresh_meta`` on its own rhythm.
        rendered = cache.notices()
        return rendered if rendered is not None else {}

    @chan.build.command(name="rooms", always_observe=True)
    async def rooms(unread: bool = False, limit: int | None = None) -> str:
        """List the rooms you have views in — roles, unread/total, writability.

        :param unread: only rooms with unread messages.
        :param limit: at most how many rooms to list.
        """
        current = _box()
        if current is None:
            return _missing()
        rows = current.views()
        if unread:
            rows = [view for view in rows if view.unread > 0]
        if limit is not None:
            rows = rows[: max(0, limit)]
        if not rows:
            return f"{current.address}: no views"
        return "\n".join(
            [
                f"{current.address} · {len(rows)} view(s):",
                *(_render_view(view) for view in rows),
            ]
        )

    @chan.build.command(name="read", always_observe=True)
    async def read(
        room: str,
        offset: int | None = None,
        limit: int | None = None,
        room_detail: bool = False,
    ):
        """Read a room's visible messages, or its detail.

        A message whose `message_type` carries the moss-message serialization convention
        (`moss/message-jsonl`) is decoded into its moss Messages (rich content blocks)
        right after its header line; a plain message reads as header + text.

        :param room: the full room address (`owner:name`), or a bare account address for its inbox.
        :param offset: backfill messages with seq > offset and leave the cursor untouched.
        :param limit: at most how many messages to take.
        :param room_detail: return the room detail (description, announcement, roles,
            members, unread) instead of messages.
        :return: messages
        """
        current = _box()
        if current is None:
            return Observe.new(_missing())
        if room_detail:
            try:
                return Observe.new(_render_room_detail(current, room))
            except Exception as error:
                return Observe.new(f"error: {error}")
        try:
            messages = current.read(
                room,
                limit=limit if limit is not None else 10,
                offset=offset,
            )
        except Exception as error:
            return Observe.new(f"error: {error}")
        if offset is not None:
            # Backfill leaves the cursor untouched — there is no view change to report.
            if not messages:
                return Observe.new(f"{room}: no messages after #{offset}")
            out = [MossMessage.new(tag="messagebox").with_content(
                f"{room} · {len(messages)} message(s):"
            )]
            for message in messages:
                out.extend(_message_to_moss(message))
            return Observe(messages=out)
        cache.invalidate()
        view = current.view(resolve_room_address(room))
        state = f" · {_render_read_state(view)}" if view is not None else ""
        if not messages:
            return Observe.new(f"{room}: nothing unread{state}")
        out = [MossMessage.new(tag="messagebox").with_content(
            f"{room} · {len(messages)} message(s){state}:"
        )]
        for message in messages:
            out.extend(_message_to_moss(message))
        return Observe(messages=out)

    @chan.build.command(name="wait", always_observe=True)
    async def wait(room: str = "", timeout: float = 10.0):
        """Wait until a room has a message you have not read yet.

        Returns the message (the read cursor is not advanced — `read` does that), or a
        timeout note. An empty room waits on your own inbox.

        :param room: the full room address (`owner:name`), or a bare account address for its inbox.
        :param timeout: seconds to wait before giving up.
        :return: messages
        """
        current = _box()
        if current is None:
            return Observe.new(_missing())
        try:
            message = await current.wait(room, timeout=timeout)
        except Exception as error:
            return Observe.new(f"error: {error}")
        if message is None:
            return Observe.new(f"{room or current.address}: no new message after {timeout}s")
        cache.invalidate()
        return Observe(messages=_message_to_moss(message))

    @chan.build.command(name="send", always_observe=False)
    async def send(
        room: str,
        roles: str = "",
        at: str = "",
        text__: str = "",
    ) -> str:
        """Post one message to a room, or to an account's inbox.

        A room is visible to its members; a bare account address (e.g.
        `emanation/explorer/<name>`) means that account's inbox — any sender may write there,
        and a sender view is created for you on the first message.

        :param room: the full room address (`owner:name`), or a bare account address for
            that account's inbox.
        :param roles: comma-separated role tags; empty = every view in the room.
        :param at: comma-separated member aliases to mention.
        :param text__: the message body (the tag's own text).
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            message = current.send(
                room,
                text__,
                audience=_csv(roles),
                mentions=_csv(at),
            )
        except Exception as error:
            return f"error: {error}"
        cache.invalidate()
        scope = f"roles: {', '.join(message.audience)}" if message.audience else "all views"
        if message.mentions:
            scope += f" · at: {', '.join(message.mentions)}"
        return f"sent #{message.seq} to {message.room} · {scope}"

    @chan.build.command(name="mark_read", always_observe=False)
    async def mark_read(room: str) -> str:
        """Mark one room read.

        :param room: the full room address, or a bare account address for its inbox.
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            view = current.mark_read(room)
        except Exception as error:
            return f"error: {error}"
        cache.invalidate()
        return f"marked {view.room} read · {_render_read_state(view)}"

    @chan.build.command(name="notice", always_observe=False)
    async def notice(room: str, level: str) -> str:
        """Set one room's notice level: hint, silent or archive.

        hint — named index entry, unread list and unread reminder; silent — unread list /
        aggregate only (mention count is still shown), no reminder; archive — hidden from
        both, messages stay.

        :param room: the full room address, or a bare account address for its inbox.
        :param level: hint | silent | archive
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            view = current.set_notice(room, level)
        except Exception as error:
            return f"error: {error}"
        cache.invalidate()
        return f"{view.room} · notice: {view.notice_level}"

    @chan.build.command(name="perceive", always_observe=False)
    async def perceive(room: str, mode: str) -> str:
        """Set what counts as unread in one room: all or mention.

        With `mention` only messages whose `at` names your alias raise unread; reading
        and total are unaffected. Setting `mention` requires the view to carry an alias.

        :param room: the full room address, or a bare account address for its inbox.
        :param mode: all | mention
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            view = current.set_perceive(room, mode)
        except Exception as error:
            return f"error: {error}"
        cache.invalidate()
        return (
            f"{view.room} · perceive: {view.perceive} · "
            f"{_render_read_state(view)}"
        )

    @chan.build.command(name="archive", always_observe=False)
    async def archive(room: str) -> str:
        """Archive one room — hide it from the notice index and the unread reminder.

        Its messages stay; `unarchive` brings it back.

        :param room: the full room address, or a bare account address for its inbox.
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            view = current.set_notice(room, "archive")
        except Exception as error:
            return f"error: {error}"
        cache.invalidate()
        return f"{view.room} · notice: {view.notice_level}"

    @chan.build.command(name="unarchive", always_observe=False)
    async def unarchive(room: str) -> str:
        """Bring one archived room back to the hint index and the unread reminder.

        :param room: the full room address, or a bare account address for its inbox.
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            view = current.set_notice(room, "hint")
        except Exception as error:
            return f"error: {error}"
        cache.invalidate()
        return f"{view.room} · notice: {view.notice_level}"

    @chan.build.command(name="priority", always_observe=False)
    async def priority(room: str, level: str) -> str:
        """Set this account's impulse priority for one room's unread reminder.

        :param room: the full room address, or a bare account address for its inbox.
        :param level: background | info | notice | warning | error | critical | fatal
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            view = current.set_priority(room, level)
        except Exception as error:
            return f"error: {error}"
        cache.invalidate()
        return f"{view.room} · priority: {view.priority}"

    @chan.build.command(name="members", always_observe=True)
    async def members(room: str) -> str:
        """List the views in one room — who is in it and which roles they hold.

        A non-owner sees aliases only; the owner sees accounts and aliases.

        :param room: the full room address, or a bare account address for its inbox.
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            handle = current.room_at(resolve_room_address(room))
            rows = handle.members()
        except Exception as error:
            return f"error: {error}"
        if not rows:
            return f"{room}: no members"
        return "\n".join(
            [
                f"{handle.address} · {len(rows)} member(s):",
                *(
                    _render_member(view, viewer=current.address, owner=handle.owner)
                    for view in rows
                ),
            ]
        )

    # The gated management object channel: `self` is this account's MessageBox handle.
    admin = new_object_channel(
        "admin",
        "MessageBox account management — create rooms, add/remove views, roles and "
        "aliases, description and announcement, filtered send (owner only).",
        _LazyBox(_box, cache.invalidate),
        interface_cls=MessageBox,
    )
    chan.build.virtual_children(lambda: {"admin": admin})

    return chan
