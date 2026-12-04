"""The inbox channel — the pull surface and the address book.

The channel is deliberately small: it holds no state of its own, asks the nucleus for
everything, and renders text a model can act on. Two commands are easy to confuse and are
kept apart on purpose:

- ``read`` returns **unread** messages and moves the cursor;
- ``peek`` returns the **latest** messages and never moves it.

A mode flag would hide that the two have different side effects. A caller that wants one
behaviour should have to name it.

The channel's unnamed notice carries the aggregate (``m unread of n groups``); tier-1
groups additionally appear as named notice fragments, so their disappearance is announced
when they are read.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from ghoshell_moss.core.blueprint.channel_builder import Channel, new_channel

from .models import InboxMessage

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .nucleus import InboxNucleus

__all__ = ["build_inbox_channel"]


def _stamp(value: datetime | None) -> str:
    return value.astimezone().strftime("%Y-%m-%d %H:%M") if value else "—"


def _render_message(message: InboxMessage) -> str:
    head = f"#{message.seq} · {message.sender or 'unknown'} · {_stamp(message.created)} · {message.priority}"
    body = message.title
    if message.content:
        body = f"{body}\n{message.content}"
    return "\n".join([head, *("  " + line for line in body.splitlines())])


def build_inbox_channel(nucleus: InboxNucleus) -> Channel:
    chan = new_channel(name=nucleus.name(), description=nucleus.description())

    @chan.build.instruction
    async def _instruction() -> str:
        return (
            "## Inbox (a mailbox with addresses)\n"
            "A group is an address: a name, a description, and a visibility policy. Anyone\n"
            "who knows the address can post a message into it; nothing is pushed at you\n"
            "except a hint (group + title) — the body is always pulled.\n\n"
            "`groups` reads the address book (cold, sorted by weight then recency). `read`\n"
            "takes unread messages and moves the cursor; `peek` shows the latest without\n"
            "moving it; `mark_read` clears the red dot. An unknown group is created by the\n"
            "first delivery, with tier 2 and no priority bars.\n\n"
            "Tiers are governance, not urgency: tier 1 shows in the state face, tier 2 only\n"
            "hints, tier 3 only adds to the count. `min_priority` / `max_priority` bound the\n"
            "hint a delivery may raise; both default to none.\n"
        )

    @chan.build.notice
    def _notice() -> str:
        return nucleus.aggregate()

    @chan.build.named_notices
    def _pinned() -> dict[str, str | None]:
        return nucleus.pinned()

    @chan.build.command(name="groups")
    async def _groups(flag: str = "all") -> str:
        """Read the address book — every group, or only the ones with unread messages.

        :param flag: `all` (default) or `unread`.
        """
        rows = await nucleus.list_groups(flag)
        if not rows:
            return "no groups yet"
        lines = [f"inbox groups ({len(rows)}):"]
        for group, state in rows:
            last = (
                f"{state.last_title} ({_stamp(state.last_at)})"
                if state.last_title else "nothing yet"
            )
            lines.append(
                f"  {group.name} · tier {group.tier} · weight {group.weight} · "
                f"{state.unread} unread · last: {last}"
            )
            if group.description:
                lines.append(f"      {group.description}")
            bars = []
            if group.min_priority:
                bars.append(f"min {group.min_priority}")
            if group.max_priority:
                bars.append(f"max {group.max_priority}")
            if bars:
                lines.append(f"      hint bars: {', '.join(bars)}")
        return "\n".join(lines)

    @chan.build.command(name="read")
    async def _read(group: str, limit: int = 10) -> str:
        """Take unread messages from a group, oldest first — the cursor moves.

        The body leaves the store only here (and through `peek`); a hint never carries it.

        :param group: the address, e.g. `journal`.
        :param limit: at most how many unread messages to take.
        """
        if not nucleus.has_group(group):
            return f"no group {group!r} — an unknown address is not created by a read"
        messages, unread = await nucleus.read_messages(group, limit)
        if not messages:
            return f"{group}: nothing unread"
        header = f"inbox · {group} · read {len(messages)} of {unread} unread:"
        return "\n".join([header, *(_render_message(message) for message in messages)])

    @chan.build.command(name="peek")
    async def _peek(group: str, limit: int = 10) -> str:
        """Show the latest messages in a group without moving the cursor.

        Use it to remember where a thread ended; use `read` to consume it.

        :param group: the address.
        :param limit: how many of the most recent messages to show.
        """
        if not nucleus.has_group(group):
            return f"no group {group!r}"
        messages = await nucleus.peek_messages(group, limit)
        if not messages:
            return f"{group}: no messages yet"
        header = f"inbox · {group} · latest {len(messages)} (cursor untouched):"
        return "\n".join([header, *(_render_message(message) for message in messages)])

    @chan.build.command(name="mark_read")
    async def _mark_read(group: str = "") -> str:
        """Clear the red dot: move the cursor to the end.

        :param group: one address; empty means every group.
        """
        count = await nucleus.mark_read(group)
        if count == 0:
            return f"{group}: nothing unread" if group else "nothing unread anywhere"
        return f"marked {count} group(s) read" + (f" · {group}" if group else "")

    @chan.build.command(name="create")
    async def _create(
            name: str,
            description: str = "",
            tier: int = 2,
            weight: int = 0,
    ) -> str:
        """Create an address before anyone posts to it.

        A delivery to an unknown group creates one anyway (tier 2); create explicitly when
        the address should be visible and described before its first message.

        :param name: lowercase letters, digits, `-` and `_`; also the directory name.
        :param description: why this group exists — the sender is told this string.
        :param tier: 1 = state face, 2 = hint (default), 3 = silent count.
        :param weight: ordering weight in `groups`; higher first.
        """
        try:
            group = await nucleus.create_group(name, description, tier, weight)
        except ValueError as error:
            return f"error: {error}"
        return (
            f"created {group.name} · tier {group.tier} · weight {group.weight}"
            + (f" · {group.description}" if group.description else "")
        )

    @chan.build.command(name="update")
    async def _update(
            name: str,
            description: str | None = None,
            tier: int | None = None,
            weight: int | None = None,
            min_priority: str | None = None,
            max_priority: str | None = None,
    ) -> str:
        """Change a group's policy. Only the arguments you pass change.

        :param name: the address to change.
        :param description: a new description.
        :param tier: 1 = state face, 2 = hint, 3 = silent count.
        :param weight: ordering weight.
        :param min_priority: deliveries below this priority raise no hint; `none` clears it.
        :param max_priority: cap on the hint priority; `none` clears it.
        """
        try:
            group = await nucleus.update_group(
                name,
                description=description,
                tier=tier,
                weight=weight,
                min_priority=min_priority,
                max_priority=max_priority,
            )
        except ValueError as error:
            return f"error: {error}"
        bars = [
            f"min {group.min_priority}" if group.min_priority else "",
            f"max {group.max_priority}" if group.max_priority else "",
        ]
        bars = [bar for bar in bars if bar]
        return (
            f"updated {group.name} · tier {group.tier} · weight {group.weight}"
            + (f" · hint bars: {', '.join(bars)}" if bars else " · no hint bars")
        )

    @chan.build.command(name="remove")
    async def _remove(name: str) -> str:
        """Remove an empty address. A group that holds messages is refused.

        :param name: the address to remove.
        """
        try:
            await nucleus.remove_group(name)
        except ValueError as error:
            return f"error: {error}"
        return f"removed group {name!r}"

    return chan
