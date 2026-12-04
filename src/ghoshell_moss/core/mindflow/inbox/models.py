"""Inbox data shapes — a group is an address, a message is one delivery, a state is a cursor.

These three models are the whole storage contract: one ``group.json``, one line per
delivery in ``messages.jsonl``, and one ``state.json`` per group directory. Nothing else
is authoritative about anything.

Three reading rules that downstream code depends on:

- **``unread`` is derived** (``last_seq - cursor``), never stored. A stored counter is a
  second truth that drifts.
- **``tier`` is visibility governance**, not urgency: 1 = state face, 2 = hint, 3 = silent
  count. The sender never chooses it; the group's policy does.
- **``min_priority`` / ``max_priority``** bound the impulse a delivery may raise. Both
  default to ``None`` = the sender's own priority passes through untouched.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ghoshell_moss.core.blueprint.mindflow import Priority, Signal, SignalMeta, SignalName
from ghoshell_moss.message import unique_id

__all__ = [
    "GROUP_NAME_PATTERN",
    "INBOX_SIGNAL",
    "InboxGroup",
    "InboxMessage",
    "InboxSignalMeta",
    "InboxState",
    "new_inbox_signal",
    "parse_priority",
    "priority_name",
    "validate_group_name",
]

INBOX_SIGNAL = "inbox"
"""The one signal name a delivery rides on."""

GROUP_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
"""A group name is an address *and* a directory name *and* a notice-fragment suffix.

Lowercase slugs only: it keeps the store path portable, keeps the pinned named notice a
legal XML tag token, and makes a typo'd address visibly different from a real one.
"""

Tier = Literal[1, 2, 3]
"""1 = state face, 2 = hint, 3 = silent. Governance, not priority."""


def validate_group_name(name: str) -> str:
    """Normalize and validate one address. Raises ``ValueError`` with the rule."""
    value = str(name or "").strip()
    if not GROUP_NAME_PATTERN.match(value):
        raise ValueError(
            f"invalid group name {name!r}: use lowercase letters, digits, `-` and `_`, "
            "start with a letter or digit, at most 64 characters"
        )
    return value


def priority_name(value: Priority | int | str | None) -> str:
    """Normalize a priority to its ladder name — the form stored in a message line."""
    if value is None or value == "":
        return Priority.INFO.name
    if isinstance(value, str):
        text = value.strip().upper()
        # A stored name (or a name handed in by a model) wins; an integer is read as the ladder value.
        if text in Priority.__members__:
            return text
        try:
            return Priority(int(text)).name
        except (ValueError, KeyError):
            raise ValueError(f"unknown priority {value!r}") from None
    try:
        return Priority(int(value)).name
    except (ValueError, KeyError):
        raise ValueError(f"unknown priority {value!r}") from None


def parse_priority(value: Priority | int | str | None) -> Priority:
    """Read a priority from a name, a ladder value, or a model-provided string."""
    return Priority[priority_name(value)]


class InboxGroup(BaseModel):
    """One address and its visibility policy.

    ``tier`` says what an arrival may do to the ghost's surface; it is deliberately *not*
    a priority and not a sender-side choice. ``weight`` only orders the `groups` listing.
    """

    name: str
    description: str = ""
    tier: int = 2
    weight: int = 0
    min_priority: str | None = None
    max_priority: str | None = None
    created: datetime = Field(default_factory=lambda: datetime.now().astimezone())
    updated: datetime = Field(default_factory=lambda: datetime.now().astimezone())

    @field_validator("tier", mode="before")
    @classmethod
    def _coerce_tier(cls, value: object) -> int:
        """An unknown tier is the default one — a bad file must not cost the group."""
        try:
            tier = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 2
        return tier if tier in (1, 2, 3) else 2

    @field_validator("min_priority", "max_priority", mode="before")
    @classmethod
    def _norm_bar(cls, value: object) -> str | None:
        if value is None or value == "":
            return None
        return priority_name(value)  # type: ignore[arg-type]


class InboxMessage(BaseModel):
    """One stored delivery.

    ``seq`` is 1-based and per group: the cursor is a seq, and ``unread`` is the distance
    from the cursor to ``last_seq``. ``priority`` is the sender's own claim, preserved as
    the ladder name so a file stays readable.
    """

    seq: int
    id: str = Field(default_factory=unique_id)
    group: str = ""
    sender: str = ""
    title: str = ""
    content: str = ""
    priority: str = Priority.INFO.name
    created: datetime = Field(default_factory=lambda: datetime.now().astimezone())


class InboxState(BaseModel):
    """One group's reading position and its last-seen headline.

    ``last_title`` / ``last_priority`` / ``last_at`` exist so the state face is a cheap
    read: the pinned line and the aggregate need no message scan. ``unread`` stays derived.
    """

    cursor: int = 0
    last_seq: int = 0
    last_title: str = ""
    last_priority: str = Priority.INFO.name
    last_at: datetime | None = None
    updated: datetime = Field(default_factory=lambda: datetime.now().astimezone())

    @property
    def unread(self) -> int:
        return max(0, self.last_seq - self.cursor)


class InboxSignalMeta(SignalMeta):
    """Signal meta for ``inbox`` — one delivery, carried entirely in metadata.

    ``Signal.messages`` stays empty: an inbox message is pulled, never pushed through the
    message protocol. The signal's own ``priority`` is the sender's claim; the group's
    policy bounds it later, in the nucleus.
    """

    group: str = ""
    owner: str = ""
    title: str = ""
    content: str = ""

    @classmethod
    def signal_name(cls) -> SignalName:
        return INBOX_SIGNAL

    @classmethod
    def priority(cls) -> Priority:
        # A delivery is not, by itself, a reason to challenge attention.
        return Priority.INFO


def new_inbox_signal(
        *,
        group: str,
        owner: str,
        title: str,
        content: str = "",
        priority: Priority | int | None = None,
) -> Signal:
    """Build the meta-only delivery signal. Nothing rides the message protocol."""
    meta = InboxSignalMeta(group=group, owner=owner, title=title, content=content)
    signal = meta.to_signal(priority=None if priority is None else int(priority))
    return signal
