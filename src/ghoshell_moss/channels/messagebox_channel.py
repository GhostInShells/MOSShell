"""A pull-only message box channel over one account's views | system-management | beta

The channel is the **read face** of the per-ghost message plane. The plane itself is one
sqlite store behind ``MessageBus``; this channel resolves an account handle from the runtime's
IoC when it is first used, so the same channel definition serves the ego, every emanation, and
any script that has a channel context. If no ``MessageBus`` is registered, the channel says so
and does nothing else — mounting is a composition-root decision, not a boot crash.

Example::

    from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel

    main.import_channels(new_messagebox_channel("ghost/moss", manage=True))
    body.import_channels(new_messagebox_channel("emanation/explorer/topic"))

The read face is ``views`` / ``read`` / ``send`` / ``mark_read`` / ``set_notice`` / ``members``
plus ``room``: every account may open its own room. ``manage`` adds the owner-only member
management (``add`` / ``remove``) — the ego gets it, an emanation's read face does not.
"""

from __future__ import annotations

from datetime import datetime

from ghoshell_moss.core.blueprint.channel_builder import MutableChannel, new_channel
from ghoshell_moss.core.blueprint.message_bus import (
    Message,
    MessageBox,
    MessageBus,
    View,
)

__all__ = ["new_messagebox_channel"]


def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def _stamp(value: float) -> str:
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")


def _render_view(view: View, *, show_account: bool = False) -> str:
    roles = ", ".join(view.roles) or "-"
    writable = "send" if view.can_send else "read-only"
    who = f"{view.account} · " if show_account else ""
    return (
        f"{who}{view.room} · roles: {roles} · unread {view.unread}/{view.total} · "
        f"{writable} · notice: {view.notice_level}"
    )


def _render_message(message: Message) -> str:
    audience = f" · audience: {', '.join(message.audience)}" if message.audience else ""
    head = f"#{message.seq} · {message.sender} · {_stamp(message.created_at)}{audience}"
    body = message.body or "(empty)"
    return "\n".join([head, *("  " + line for line in body.splitlines())])


def _notice_name(room: str) -> str:
    """A named-notice key is an XML tag token: no whitespace, `<`, `>` or `/`."""
    return room.replace("/", ".").replace(":", "-").replace(" ", "_")


def _render_notice(address: str, views: list[View]) -> str:
    """The unnamed warm notice: the aggregate, plus tier-2 hints.

    Tier 1 (`state`) lives in named notices; tier 2 (`hint`) speaks here only
    while the room has unread messages; tier 3 (`silent`) only contributes to
    the aggregate count.
    """
    if not views:
        return f"[messagebox] {address} · no views"
    unread = sum(view.unread for view in views)
    lines = [f"[messagebox] {address} · {len(views)} view(s) · {unread} unread"]
    for view in views:
        if view.notice_level == "hint" and view.unread > 0:
            roles = ", ".join(view.roles) or "-"
            lines.append(f"  hint: {view.room} · {view.unread} unread · roles: {roles}")
    return "\n".join(lines)


def _render_named_notices(views: list[View]) -> dict[str, str | None]:
    """Tier-1 rooms as persistent named fragments; every other tier is cleared."""
    notices: dict[str, str | None] = {}
    for view in views:
        key = _notice_name(view.room)
        if view.notice_level != "state":
            notices[key] = None
            continue
        roles = ", ".join(view.roles) or "-"
        notices[key] = f"{view.unread}/{view.total} · roles: {roles}"
    return notices


def new_messagebox_channel(
    address: str = "",
    *,
    manage: bool = False,
    name: str = "messagebox",
    description: str | None = None,
    instruction: str | None = None,
    box: MessageBox | None = None,
) -> MutableChannel:
    """Build a pull-only message box channel for one account.

    :param address: the account address; empty = the bus's default ghost account. The handle
        is resolved from the runtime's ``MessageBus`` when the channel is first used; ``box``
        is the explicit injection for tests or callers that already hold a handle.
    :param manage: expose the owner-only member management (`add` / `remove`). `room` is on
        the read face: every account may open its own room.
    :param name: the channel name.
    :param description: override the static description.
    :param instruction: override the generated instruction.
    :param box: an explicit account handle; when given, ``address`` is ignored.
    """
    if description is None:
        description = (
            "MessageBox — a pull-only room plane: views, cursors, and role-tagged messages."
        )
    chan = new_channel(name=name, description=description)

    def _box() -> MessageBox | None:
        if box is not None:
            return box
        try:
            from ghoshell_moss.core.blueprint.channel_builder import CommandUtil

            bus = CommandUtil.get_contract(MessageBus)
        except Exception:
            return None
        if bus is None:
            return None
        try:
            return bus.account(address or None)
        except Exception:
            return None

    def _missing() -> str:
        return "message box is not mounted: no MessageBus is registered in this runtime"

    @chan.build.instruction
    async def _instruction() -> str:
        if instruction is not None:
            return instruction
        current = _box()
        if current is None:
            return "## MessageBox\nNot mounted in this runtime: no MessageBus is registered."
        lines = [
            "## MessageBox (pull-only)",
            f"Your address is `{current.address}`. A room is `owner:name`; `views` lists the "
            "rooms you belong to, with your roles and unread/total.",
            "`read` pulls messages after your cursor; `send` posts. An empty audience is visible "
            "to every view in the room; a non-empty audience is visible only to views holding "
            "one of those role tags. The room owner always sees all.",
            "`room` opens a room under your own address — any account may keep its own rooms. "
            "`set_notice` changes your own three-tier notice: `state` (always in the state "
            "face), `hint` (only while unread), `silent` (only the aggregate count).",
            "Nothing is pushed: call `read` when you want the news.",
        ]
        if manage:
            lines.append(
                "Management (owner only): `add` / `remove` change another account's view."
            )
        return "\n\n".join(lines)

    @chan.build.notice
    def _notice() -> str:
        current = _box()
        if current is None:
            return ""
        return _render_notice(current.address, current.views())

    @chan.build.named_notices
    def _named_notices() -> dict[str, str | None]:
        current = _box()
        if current is None:
            return {}
        return _render_named_notices(current.views())

    @chan.build.command(name="views", always_observe=True)
    async def views() -> str:
        """List every room you have a view in — roles, unread/total, writability."""
        current = _box()
        if current is None:
            return _missing()
        rows = current.views()
        if not rows:
            return f"{current.address}: no views"
        return "\n".join(
            [
                f"{current.address} · {len(rows)} view(s):",
                *(_render_view(view) for view in rows),
            ]
        )

    @chan.build.command(name="read", always_observe=True)
    async def read(room: str, limit: int = 10) -> str:
        """Read visible messages after your cursor and advance it.

        :param room: the full room address, e.g. `ghost/moss:general`.
        :param limit: at most how many messages to take.
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            messages = current.read(room, limit=limit)
        except Exception as error:
            return f"error: {error}"
        if not messages:
            return f"{room}: nothing unread"
        return "\n".join(
            [f"{room} · {len(messages)} message(s):", *(_render_message(m) for m in messages)]
        )

    @chan.build.command(name="send", always_observe=False)
    async def send(
        room: str,
        audience: str = "",
        tags: str = "",
        message_type: str = "",
        text__: str = "",
    ) -> str:
        """Post one message to a room you are a member of.

        :param room: the full room address.
        :param audience: comma-separated role tags; empty = every view in the room.
        :param tags: comma-separated classification tags.
        :param message_type: serialization convention; empty = text.
        :param text__: the message body (the tag's own text).
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            message = current.send(
                room,
                text__,
                audience=_csv(audience),
                tags=_csv(tags),
                message_type=message_type,
            )
        except Exception as error:
            return f"error: {error}"
        scope = f"audience: {', '.join(message.audience)}" if message.audience else "all views"
        return f"sent #{message.seq} to {message.room} · {scope}"

    @chan.build.command(name="mark_read", always_observe=False)
    async def mark_read(room: str = "") -> str:
        """Mark one room (or every view) read.

        :param room: a full room address; empty means every view.
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            if room:
                view = current.mark_read(room)
                return f"marked {view.room} read ({view.total} total)"
            rows = current.views()
            for view in rows:
                current.mark_read(view.room)
            return f"marked {len(rows)} view(s) read"
        except Exception as error:
            return f"error: {error}"

    @chan.build.command(name="set_notice", always_observe=False)
    async def set_notice(room: str, level: str = "hint") -> str:
        """Change your own notice level in one room: state | hint | silent.

        :param room: the full room address.
        :param level: `state` = always in the state face; `hint` = only while
            the room has unread messages; `silent` = only the aggregate count.
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            view = current.set_notice(room, level)
        except Exception as error:
            return f"error: {error}"
        return f"{view.room} · notice: {view.notice_level}"

    @chan.build.command(name="members", always_observe=True)
    async def members(room: str) -> str:
        """List the views in one room — who is in it and which roles they hold.

        :param room: the full room address.
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            rows = current.room_at(room).members()
        except Exception as error:
            return f"error: {error}"
        if not rows:
            return f"{room}: no members"
        return "\n".join(
            [
                f"{room} · {len(rows)} member(s):",
                *(_render_view(view, show_account=True) for view in rows),
            ]
        )

    @chan.build.command(name="room", always_observe=False)
    async def room(name: str) -> str:
        """Open (or create) a room under your address — the read face may keep its own rooms.

        :param name: the room name (lowercase slug).
        """
        current = _box()
        if current is None:
            return _missing()
        try:
            created = current.room(name)
        except Exception as error:
            return f"error: {error}"
        return f"room {created.address} · owner {created.owner}"

    if manage:

        @chan.build.command(name="add", always_observe=False)
        async def add(
            room: str,
            account: str,
            roles: str = "",
            can_send: bool = True,
            notice: str = "hint",
        ) -> str:
            """Owner only: add or update a member's view.

            :param room: the full room address.
            :param account: the member's account address.
            :param roles: comma-separated role tags.
            :param can_send: whether the member may post.
            :param notice: `state` | `hint` | `silent` — the old three tiers.
            """
            current = _box()
            if current is None:
                return _missing()
            try:
                view = current.room_at(room).add(
                    account,
                    roles=_csv(roles),
                    can_send=can_send,
                    notice_level=notice,
                )
            except Exception as error:
                return f"error: {error}"
            roles_text = ", ".join(view.roles) or "-"
            return (
                f"added {view.account} to {view.room} · roles: {roles_text} · "
                f"notice: {view.notice_level}"
            )

        @chan.build.command(name="remove", always_observe=False)
        async def remove(room: str, account: str) -> str:
            """Owner only: remove a member's view; the message log stays.

            :param room: the full room address.
            :param account: the member's account address.
            """
            current = _box()
            if current is None:
                return _missing()
            try:
                current.room_at(room).remove(account)
            except Exception as error:
                return f"error: {error}"
            return f"removed {account} from {room}"

    return chan
