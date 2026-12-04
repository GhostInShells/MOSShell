"""Inbox — a mailbox with addresses, and the nucleus that governs it.

One primitive for everything that wants to hand the ghost a message later: an emanation's
callback, a node's result, an async call's answer, a note to a line you are not on. The
sender only needs an address; the ghost pulls when it is ready.

Surface:

- ``InboxNucleus`` / ``InboxNucleusMeta`` — the sensing unit and its registration;
- ``InboxStore`` — the storage contract (injectable); ``LocalInboxStorage`` is the default
  filesystem tree, one directory per group;
- ``InboxSignalMeta`` / ``new_inbox_signal`` — the delivery signal (metadata only);
- ``build_inbox_channel`` — the pull surface (``groups`` / ``read`` / ``peek`` / …).
"""

from .channel import build_inbox_channel
from .models import (
    GROUP_NAME_PATTERN,
    INBOX_SIGNAL,
    InboxGroup,
    InboxMessage,
    InboxSignalMeta,
    InboxState,
    new_inbox_signal,
    parse_priority,
    priority_name,
    validate_group_name,
)
from .nucleus import InboxNucleus, InboxNucleusMeta, InboxRecord, inbox_root
from .store import InboxStore, InboxStoreError, LocalInboxStorage

__all__ = [
    "GROUP_NAME_PATTERN",
    "INBOX_SIGNAL",
    "InboxGroup",
    "InboxMessage",
    "InboxNucleus",
    "InboxNucleusMeta",
    "InboxRecord",
    "InboxSignalMeta",
    "InboxState",
    "InboxStore",
    "InboxStoreError",
    "LocalInboxStorage",
    "build_inbox_channel",
    "inbox_root",
    "new_inbox_signal",
    "parse_priority",
    "priority_name",
    "validate_group_name",
]
