"""A pull-only message box channel over one account's views | system-management | beta

Example:
    from ghoshell_moss import new_shell_main_channel
    from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel
    from ghoshell_moss.core.blueprint.matrix import Matrix

    async with Matrix.new("...") as matrix:
        box = matrix.message_box()
        main = new_shell_main_channel()
        main.import_channels(new_messagebox_channel(box, manage=True))
"""

from __future__ import annotations

from datetime import datetime

from ghoshell_moss.core.blueprint.channel_builder import MutableChannel, new_channel
from ghoshell_moss.core.blueprint.message_bus import Message, MessageBox, View

__all__ = ["new_messagebox_channel"]


def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def _stamp(value: float) -> str:
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")


def _render_view(view: View, *, show_account: bool = False) -> str:
    roles = ", ".join(view.roles) or "-"
    writable = "send" if view.can_send else "read-only"
    who = f"{view.account} · " if show_account else ""
    return f"{who}{view.room} · roles: {roles} · unread {view.unread}/{view.total} · {writable}"


def _render_message(message: Message) -> str:
    audience = f" · audience: {', '.join(message.audience)}" if message.audience else ""
    head = f"#{message.seq} · {message.sender} · {_stamp(message.created_at)}{audience}"
    body = message.body or "(empty)"
    return "\n".join([head, *("  " + line for line in body.splitlines())])


def _notice_name(room: str) -> str:
    """A named-notice key is an XML tag token: no whitespace, `<`, `>` or `/`."""
    return room.replace("/", ".").replace(":", "-").replace(" ", "_")


def new_messagebox_channel(
    box: MessageBox,
    *,
    manage: bool = False,
    name: str = "messagebox",
    description: str | None = None,
    instruction: str | None = None,
) -> MutableChannel:
    """Build a pull-only message box channel for one account.

    The channel is a *pull* surface: `read` takes messages after the account's
    cursor; nothing is pushed. `send` posts with an optional audience of role
    tags; an empty audience is visible to every view in the room, and the room
    owner always sees all.

    :param box: the account handle returned by ``Matrix.message_box(...)``.
    :param manage: expose the owner-only management verbs (`room` / `add` /
        `remove`). The ego gets them; an emanation or a peer gets a read/write
        surface without them.
    :param name: the channel name.
    :param description: override the static description.
    :param instruction: override the generated instruction.
    """
    if description is None:
        description = (
            "MessageBox — a pull-only room plane: views, cursors, and role-tagged messages."
        )
    chan = new_channel(name=name, description=description)

    @chan.build.instruction
    async def _instruction() -> str:
        if instruction is not None:
            return instruction
        lines = [
            "## MessageBox (pull-only)",
            f"Your address is `{box.address}`. A room is `owner:name`; `views` lists the rooms "
            "you belong to, with your roles and unread/total.",
            "`read` pulls messages after your cursor; `send` posts. An empty audience is visible "
            "to every view in the room; a non-empty audience is visible only to views holding "
            "one of those role tags. The room owner always sees all.",
            "Nothing is pushed: call `read` when you want the news.",
        ]
        if manage:
            lines.append(
                "Management (owner only): `room` opens a room under your address; `add` / "
                "`remove` change members."
            )
        return "\n\n".join(lines)

    @chan.build.notice
    def _notice() -> str:
        rows = box.views()
        if not rows:
            return f"[messagebox] {box.address} · no views"
        unread = sum(view.unread for view in rows)
        return f"[messagebox] {box.address} · {len(rows)} view(s) · {unread} unread"

    @chan.build.named_notices
    def _named_notices() -> dict[str, str | None]:
        notices: dict[str, str | None] = {}
        for view in box.views():
            key = _notice_name(view.room)
            if view.unread <= 0:
                notices[key] = None
                continue
            roles = ", ".join(view.roles) or "-"
            notices[key] = f"{view.unread} unread · roles: {roles}"
        return notices

    @chan.build.command(name="views", always_observe=True)
    async def views() -> str:
        """List every room you have a view in — roles, unread/total, writability."""
        rows = box.views()
        if not rows:
            return f"{box.address}: no views"
        return "\n".join(
            [f"{box.address} · {len(rows)} view(s):", *(_render_view(view) for view in rows)]
        )

    @chan.build.command(name="read", always_observe=True)
    async def read(room: str, limit: int = 10) -> str:
        """Read visible messages after your cursor and advance it.

        :param room: the full room address, e.g. `ghost/moss:general`.
        :param limit: at most how many messages to take.
        """
        try:
            messages = box.read(room, limit=limit)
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
        try:
            message = box.send(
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
        try:
            if room:
                view = box.mark_read(room)
                return f"marked {view.room} read ({view.total} total)"
            rows = box.views()
            for view in rows:
                box.mark_read(view.room)
            return f"marked {len(rows)} view(s) read"
        except Exception as error:
            return f"error: {error}"

    @chan.build.command(name="members", always_observe=True)
    async def members(room: str) -> str:
        """List the views in one room — who is in it and which roles they hold.

        :param room: the full room address.
        """
        try:
            rows = box.room_at(room).members()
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

    if manage:

        @chan.build.command(name="room", always_observe=False)
        async def room(name: str) -> str:
            """Open (or create) a room under your address.

            :param name: the room name (lowercase slug).
            """
            try:
                created = box.room(name)
            except Exception as error:
                return f"error: {error}"
            return f"room {created.address} · owner {created.owner}"

        @chan.build.command(name="add", always_observe=False)
        async def add(
            room: str,
            account: str,
            roles: str = "",
            can_send: bool = True,
        ) -> str:
            """Owner only: add or update a member's view.

            :param room: the full room address.
            :param account: the member's account address.
            :param roles: comma-separated role tags.
            :param can_send: whether the member may post.
            """
            try:
                view = box.room_at(room).add(
                    account,
                    roles=_csv(roles),
                    can_send=can_send,
                )
            except Exception as error:
                return f"error: {error}"
            roles_text = ", ".join(view.roles) or "-"
            return f"added {view.account} to {view.room} · roles: {roles_text}"

        @chan.build.command(name="remove", always_observe=False)
        async def remove(room: str, account: str) -> str:
            """Owner only: remove a member's view; the message log stays.

            :param room: the full room address.
            :param account: the member's account address.
            """
            try:
                box.room_at(room).remove(account)
            except Exception as error:
                return f"error: {error}"
            return f"removed {account} from {room}"

    return chan
