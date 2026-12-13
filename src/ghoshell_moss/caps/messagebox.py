"""MessageBoxGroup — one ghost's message-box family: address convention + channel builders.

The message plane is address-addressed on its own; this module only fixes the convention the
ghost and its emanations share, and builds the pull-only channel for each account. It is
concrete sugar, not a new protocol: every channel is the same ``new_messagebox_channel``; only
the account and the management verbs differ.

Addresses::

    ghost/<name>                 the ghost's account — the bus default account
    emanation/<kind>/<name>      one emanation's account

The ghost owns rooms; an emanation joins the rooms it is added to. The group does not create
rooms or members — that is the ghost's ``messagebox`` channel, where the management verbs live.

An emanation's channel is built with ``manage=False``: it can read, send, mark read and set its
own notice, but it cannot open rooms or move other accounts. That is the governance boundary,
not a missing feature.
"""

from __future__ import annotations

from ghoshell_moss.core.blueprint.channel_builder import MutableChannel
from ghoshell_moss.core.blueprint.message_bus import MessageBox, MessageBus

__all__ = ["MessageBoxGroup"]


class MessageBoxGroup:
    """A ghost's message-box family: one bus, one address convention, channel builders."""

    GHOST_PREFIX = "ghost"
    EMANATION_PREFIX = "emanation"

    def __init__(self, bus: MessageBus, *, ghost: str | None = None) -> None:
        self._bus = bus
        self._ghost = ghost

    @classmethod
    def for_default(cls, bus: MessageBus) -> "MessageBoxGroup":
        """The group for the bus's default account — the ghost that owns this process."""
        return cls(bus, ghost=bus.account().address)

    @classmethod
    def ghost_address(cls, name: str) -> str:
        return f"{cls.GHOST_PREFIX}/{name}"

    @classmethod
    def emanation_address(cls, kind: str, name: str) -> str:
        return f"{cls.EMANATION_PREFIX}/{kind}/{name}"

    @property
    def bus(self) -> MessageBus:
        return self._bus

    @property
    def ghost(self) -> str | None:
        return self._ghost

    def box(self, address: str | None = None) -> MessageBox:
        """One account handle; empty means the ghost's account."""
        return self._bus.account(address or self._ghost)

    def ghost_channel(
            self,
            *,
            channel_name: str = "messagebox",
            manage: bool = True,
    ) -> MutableChannel:
        """The ghost's channel — management verbs included by default."""
        from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel

        if self._ghost is None:
            raise ValueError("this message-box group has no ghost account")
        return new_messagebox_channel(
            self.box(self._ghost),
            manage=manage,
            name=channel_name,
        )

    def emanation_channel(
            self,
            kind: str,
            name: str,
            *,
            channel_name: str = "messagebox",
            manage: bool = False,
    ) -> MutableChannel:
        """One emanation's channel — read/write, no room management by default."""
        from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel

        return new_messagebox_channel(
            self.box(self.emanation_address(kind, name)),
            manage=manage,
            name=channel_name,
        )
