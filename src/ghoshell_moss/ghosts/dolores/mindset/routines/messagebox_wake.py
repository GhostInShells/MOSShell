"""MessageboxWake — the reference Routine: wake the ego when a box has unread hint rooms.

Pure code, no nucleus: it subscribes to one message-box account, scans the hint-level unread
views (offloading the blocking store read to a worker thread), and rings a knock signal
through ``Matrix.send_signal_to_ghost`` — the same monitored path a nucleus walk takes. It is
the routine-shaped equivalent of ``MessageBoxNucleus``, written entirely in the ghost's code
space::

    from ghoshell_moss.ghosts.dolores.mindset.routine import Routine

    class MessageboxWake(Routine): ...

Mount it with ``ghost.routines``::

    <ghost.routines:load>ghoshell_moss.ghosts.dolores.mindset.routines:MessageboxWake(
        account="ghost/moss", priority="info")</ghost.routines:load>

``unload MessageboxWake`` disposes the subscription, drops the lifecycle listener and cancels
the scan task. The routine is in-process only, like every routine.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any

from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.ghosts.dolores.mindset.routine import Routine
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_container import IoCContainer

    from ghoshell_moss.core.blueprint.matrix import Matrix
    from ghoshell_moss.core.blueprint.message_bus import MessageBox
    from ghoshell_moss.ghosts.dolores.mindset.ego_lifecycle import EgoLifecycle

__all__ = ["MessageboxWake"]

_logger = logging.getLogger("moss.routine.messagebox_wake")


def _priority_of(value: str) -> Priority:
    try:
        return Priority[value.strip().upper()]
    except KeyError:
        allowed = ", ".join(p.name.lower() for p in Priority)
        raise ValueError(f"priority must be one of: {allowed}") from None


class MessageboxWake(Routine):
    """Wake the ego when this account has unread hint-level rooms.

    Knock-style: only hint-level views count; background/silent/archive rooms never ring.
    The unread snapshot is folded into the routine's named notice. ``numb_seconds`` keeps
    unread churn from knocking on every change (the same account-global numbness as the
    nucleus sample).
    """

    def __init__(
            self,
            account: str = "",
            *,
            priority: str = "info",
            numb_seconds: float = 60.0,
    ) -> None:
        self._account = (account or "").strip()
        self._address = self._account
        self._priority = _priority_of(priority)
        self._numb_seconds = max(0.0, float(numb_seconds))
        self._box: MessageBox | None = None
        self._matrix: Matrix | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self._dispose_update = None
        self._discard_lifecycle = None
        self._unread = 0
        self._rooms = 0
        self._last_fp: tuple[tuple[str, int, int], ...] | None = None
        self._numb_until = 0.0

    # ── contract ──────────────────────────────────────────────────────────

    async def mount(self, ioc: IoCContainer, lifecycle: EgoLifecycle) -> None:
        from ghoshell_moss.core.blueprint.matrix import Matrix
        from ghoshell_moss.core.blueprint.message_bus import MessageBus

        bus = ioc.force_fetch(MessageBus)
        self._matrix = ioc.force_fetch(Matrix)
        self._box = bus.account(self._account or None)
        self._address = self._box.address
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._dispose_update = self._box.on_update(self._on_update)
        self._discard_lifecycle = lifecycle.on_thinking_exit(self._on_thinking_exit)
        self._task = asyncio.create_task(
            self._run(), name=f"routine:messagebox-wake:{self._address}",
        )
        # Existing unread at mount is worth a first scan without waiting for a change.
        self._wake.set()

    async def unmount(self) -> None:
        dispose, self._dispose_update = self._dispose_update, None
        if dispose is not None:
            with contextlib.suppress(Exception):
                dispose()
        discard, self._discard_lifecycle = self._discard_lifecycle, None
        if discard is not None:
            with contextlib.suppress(Exception):
                discard()
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._wake = None
        self._loop = None
        self._box = None
        self._matrix = None
        self._unread = 0
        self._rooms = 0
        self._last_fp = None
        self._numb_until = 0.0

    def notice(self) -> str | None:
        if self._unread <= 0:
            return None
        return f"{self._address}: {self._unread} unread in {self._rooms} room(s)"

    def description(self) -> str:
        return f"wake on messagebox unread ({self._account or 'default account'})"

    # ── the scan loop ─────────────────────────────────────────────────────

    def _on_update(self, _message: object) -> None:
        """A visible message landed — runs on the sender's thread; marshal onto the loop."""
        loop, wake = self._loop, self._wake
        if loop is None or wake is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(wake.set)
        except RuntimeError:
            pass

    def _on_thinking_exit(self, _event: object) -> None:
        wake = self._wake
        if wake is not None:
            wake.set()

    async def _run(self) -> None:
        wake = self._wake
        if wake is None:
            return
        while True:
            await wake.wait()
            wake.clear()
            try:
                await self._scan()
            except asyncio.CancelledError:
                raise
            except Exception:
                _logger.exception("messagebox wake scan failed (%s)", self._address)

    async def _scan(self) -> None:
        box, matrix = self._box, self._matrix
        if box is None or matrix is None:
            return
        views = await asyncio.to_thread(box.views)
        hint = [
            view for view in views
            if getattr(view, "notice_level", "hint") == "hint"
            and getattr(view, "unread", 0) > 0
        ]
        hint.sort(key=lambda v: (-getattr(v, "last_at", 0.0), getattr(v, "room", "")))
        total = sum(getattr(v, "unread", 0) for v in hint)
        self._unread = total
        self._rooms = len(hint)
        now = time.monotonic()
        if total == 0:
            self._last_fp = None
            return
        if now < self._numb_until:
            return
        fingerprint = tuple(
            (getattr(v, "room", ""), getattr(v, "unread", 0), getattr(v, "total", 0))
            for v in hint
        )
        if fingerprint == self._last_fp:
            return
        self._last_fp = fingerprint
        self._numb_until = now + self._numb_seconds
        self._fire(matrix, hint, total)

    def _fire(self, matrix: Matrix, hint: list[Any], total: int) -> None:
        from ghoshell_moss.core.mindflow.knock_nucleus import new_knock_signal

        rooms = ", ".join(
            f"{getattr(v, 'room', '?')} ({getattr(v, 'unread', 0)})" for v in hint[:3]
        )
        if len(hint) > 3:
            rooms += f", +{len(hint) - 3} more"
        message = Message.new(
            tag="messagebox",
            attributes={"rooms": str(len(hint)), "unread": str(total)},
            timestamp=True,
        ).with_content(
            f"The message box has {total} unread message(s): {rooms}. "
            "Read them through the `messagebox` channel (`rooms` then `read`)."
        )
        signal = new_knock_signal(
            message,
            priority=self._priority,
            description=f"messagebox wake: {total} unread in {len(hint)} room(s): {rooms}",
            hint=(
                "The message box is pull-only. This is a reminder to pull, not the message "
                "itself: open the `messagebox` channel and `read` the rooms."
            ),
        )
        matrix.send_signal_to_ghost(signal)
