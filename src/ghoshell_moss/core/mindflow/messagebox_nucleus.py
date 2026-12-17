"""MessageBoxNucleus — a knock-style pull reminder for one account's message box.

The message box is pull-only: the store is the truth and the ``messagebox`` channel
reads it on demand. This nucleus supplies the one missing edge — awareness that
something is waiting to be pulled. It never carries message bodies.

Two triggers, one impulse:

- ``MessageBox.on_update`` wakes the nucleus when a message visible to this account
  lands (from another account, local or through the topic);
- a periodic scan of ``views()`` catches anything the wake missed.

Only ``hint`` rooms raise a knock; ``silent`` rooms ride the channel's unread list and
``archive`` rooms are hidden. The fingerprint is the perceived unread state
``(room, unread)`` — a system message that only bumps ``total`` never re-knocks.

One unread state knocks once: the fingerprint is recorded when the impulse fires, so a
suppressed or ignored knock does not repeat on later scans. A new message changes the
fingerprint and may knock again; reading the box clears it entirely.

The impulse is shaped like ``knock``: default mode, no logos/effort. Its priority is
the highest ``View.priority`` among the unread hint rooms — ``BACKGROUND`` unless the
account configured a room's projection higher. While the ghost is busy a knock is
dropped (the channel's named notice still shows the unread rooms); when the ghost is
idle it wins and turns attention to the box. The named notice is the perception; the
impulse only says "come pull".

Numbness is account-global: once an impulse is attended, the nucleus goes numb for
``numb_seconds`` and will not knock again while unread keeps changing; the next knock
after the window summarizes whatever accumulated. A scan that sees the unread cleared
ends the numbness early.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Iterable
from typing import Self

from ghoshell_container import IoCContainer

from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.core.blueprint.message_bus import MessageBox, MessageBus, View
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
    SignalName,
)
from ghoshell_moss.message import Message

__all__ = ["NAME", "MESSAGEBOX_TAG", "MessageBoxNucleus", "MessageBoxNucleusMeta"]

NAME = "messagebox_nucleus"
MESSAGEBOX_TAG = "messagebox"


def _priority_of(view: View) -> Priority:
    try:
        return Priority[view.priority.upper()]
    except KeyError:
        return Priority.BACKGROUND


class MessageBoxNucleus(Nucleus):
    """Watch one account's message box and knock when hint rooms have unread messages.

    The account (identity) is the ``MessageBox`` handle's address. The nucleus never
    reads message bodies itself; it only counts unread views by notice level and
    asks the ghost to pull.
    """

    _DESCRIPTION = "messagebox — a knock-style pull reminder for one account's unread rooms"

    def __init__(
        self,
        box: MessageBox,
        *,
        name: str = NAME,
        poll_interval: float = 30.0,
        numb_seconds: float = 60.0,
        logger: LoggerItf | None = None,
    ):
        self._box = box
        self._name = name
        self._poll_interval = max(0.05, float(poll_interval))
        self._numb_seconds = max(0.0, float(numb_seconds))
        self._logger = logger or get_moss_logger()

        self._running = False
        self._impulse: Impulse | None = None
        self._impulse_fp: tuple[tuple[str, int, int], ...] | None = None
        self._notified_fp: tuple[tuple[str, int, int], ...] | None = None
        self._numb_until: float = 0.0
        self._status = ""

        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._task: asyncio.Task | None = None
        self._dispose: Callable[[], None] | None = None
        self._fire_impulse: Callable[[Impulse], None] | None = None
        self._signal_broadcast: Callable[[Signal], None] | None = None

    @property
    def identity(self) -> str:
        """The account address this nucleus watches."""
        return self._box.address

    # ── what the nucleus is ──────────────────────────────────────────────────

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._DESCRIPTION

    def status(self) -> str:
        return self._status

    def signals(self) -> list[SignalName]:
        return []

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def __aenter__(self) -> Self:
        if self._running:
            return self
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        try:
            self._dispose = self._box.on_update(self._on_update)
        except Exception:
            self._logger.exception(
                "messagebox nucleus: on_update subscription failed for %s", self.identity
            )
            self._dispose = None
        self._running = True
        self._task = asyncio.create_task(
            self._run(), name=f"messagebox-nucleus:{self.identity}"
        )
        # Existing unread at boot is worth a knock without waiting a full interval.
        self._wake.set()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._running = False
        if self._dispose is not None:
            try:
                self._dispose()
            except Exception:
                self._logger.debug("messagebox nucleus: dispose failed", exc_info=True)
            self._dispose = None
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._wake = None
        self._loop = None
        self._impulse = None
        self._impulse_fp = None
        self._notified_fp = None
        self._numb_until = 0.0
        self._status = ""

    # ── sensing ──────────────────────────────────────────────────────────────

    def _on_update(self, message: object) -> None:
        """A visible message landed — wake the loop. Runs on the sender's thread.

        The callback is a hint only: no store access, no impulse here. The wake is
        marshalled onto the nucleus loop with ``call_soon_threadsafe``.
        """
        loop = self._loop
        wake = self._wake
        if not self._running or loop is None or wake is None:
            return
        try:
            loop.call_soon_threadsafe(wake.set)
        except RuntimeError:
            # Loop already closed during shutdown — nothing to wake.
            pass

    async def _run(self) -> None:
        wake = self._wake
        assert wake is not None
        while self._running:
            try:
                await asyncio.wait_for(wake.wait(), timeout=self._poll_interval)
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                raise
            wake.clear()
            try:
                await self._scan()
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception(
                    "messagebox nucleus: scan failed for %s", self.identity
                )

    async def _scan(self) -> None:
        # MessageBox is blocking by contract — keep sqlite off the event loop.
        views = await asyncio.to_thread(self._box.views)
        self.observe(views)

    def observe(self, views: Iterable[View]) -> Impulse | None:
        """Fold a views snapshot into the pull reminder; return an impulse if one fires."""
        hint = [
            view for view in views if view.notice_level == "hint" and view.unread > 0
        ]
        hint.sort(key=lambda view: (-view.last_at, view.room))
        if not hint:
            self._status = ""
            self._notified_fp = None
            self._numb_until = 0.0
            return None

        total = sum(view.unread for view in hint)
        self._status = f"{len(hint)} hint room(s), {total} unread"
        if time.monotonic() < self._numb_until:
            # Account-global numbness: a recent knock was attended; let unread pile
            # up until the window ends instead of knocking on every change.
            return None
        fingerprint = tuple((view.room, view.unread) for view in hint)
        if self._impulse is not None or fingerprint == self._notified_fp:
            return None

        impulse = self._build_impulse(hint, total)
        self._impulse = impulse
        self._impulse_fp = fingerprint
        # Claim the fingerprint at fire time, not at attended: a knock that is lost
        # because the ghost is busy must not be re-knocked by the next poll for the
        # very same unread state. The channel notice still carries the unread until
        # something changes or the box is read.
        self._notified_fp = fingerprint
        self._fire(impulse)
        return impulse

    def _build_impulse(self, views: list[View], total: int) -> Impulse:
        rooms = ", ".join(f"{view.room} ({view.unread})" for view in views[:3])
        if len(views) > 3:
            rooms += f", +{len(views) - 3} more"
        description = f"messagebox: {total} unread in {len(views)} room(s): {rooms}"
        priority = max(
            (_priority_of(view) for view in views), default=Priority.BACKGROUND
        )
        # One address per message, nothing else: the channel notice already carries the
        # aggregate, and the tag explains itself. No prose body, no repeated hint.
        messages = []
        for view in views:
            attributes = {"room": view.room, "unread": str(view.unread)}
            if view.mentioned:
                attributes["mentioned"] = str(view.mentioned)
            messages.append(
                Message.new(tag=MESSAGEBOX_TAG, attributes=attributes, timestamp=True)
            )
        return Impulse(
            source=self._name,
            priority=priority,
            description=description,
            messages=messages,
        )

    def _fire(self, impulse: Impulse) -> None:
        fire = self._fire_impulse
        if fire is None:
            self._logger.debug(
                "messagebox nucleus: impulse built but no bus (%s)", impulse.description
            )
            return
        try:
            fire(impulse)
        except Exception:
            self._logger.exception(
                "messagebox nucleus: fire failed for %s", impulse.id
            )

    # ── nucleus bus / arbitration ────────────────────────────────────────────

    def with_bus(
        self,
        signal_broadcast: Callable[[Signal], None],
        fire_impulse: Callable[[Impulse], None],
    ) -> None:
        self._signal_broadcast = signal_broadcast
        self._fire_impulse = fire_impulse

    def add_signal(self, signal: Signal) -> None:
        """Output-only: nothing is addressed to this nucleus as a signal."""
        return None

    def suppress(self, suppress_by: Impulse, suppressed: Impulse | None = None) -> None:
        # Like knock: a lost challenge is dropped. The fingerprint was already claimed
        # at fire time, so the same unread state will not be knocked again; a new
        # message changes the fingerprint and may knock.
        self._impulse = None
        self._impulse_fp = None

    def attended(self, impulse: Impulse) -> Impulse | None:
        if self._impulse is impulse:
            # Same unread state does not knock twice; a new message changes the
            # fingerprint, and the account-global numb window keeps that from knocking
            # immediately.
            self._notified_fp = self._impulse_fp
            self._impulse = None
            self._impulse_fp = None
            self._numb_until = max(
                self._numb_until, time.monotonic() + self._numb_seconds
            )
        return None

    def ignored(self, impulse: Impulse) -> None:
        if self._impulse is impulse:
            self._impulse = None
            self._impulse_fp = None

    def clear(self) -> None:
        self._impulse = None
        self._impulse_fp = None
        self._notified_fp = None
        self._numb_until = 0.0
        self._status = ""

    def peek(self, no_stale: bool = True) -> Impulse | None:
        if self._impulse is None:
            return None
        if no_stale and self._impulse.is_stale():
            self._impulse = None
            self._impulse_fp = None
            return None
        return self._impulse

    def is_running(self) -> bool:
        return self._running


class MessageBoxNucleusMeta(NucleusMeta):
    """Factory meta — lets ``moss manifests nuclei`` discover MessageBoxNucleus."""

    def name(self) -> str:
        return NAME

    def description(self) -> str:
        return MessageBoxNucleus._DESCRIPTION

    def signals(self) -> Iterable[type[SignalMeta]]:
        return ()

    def factory(self, container: IoCContainer) -> Nucleus:
        logger = container.get(LoggerItf)
        bus = container.force_fetch(MessageBus)
        return MessageBoxNucleus(bus.account(None), logger=logger)
