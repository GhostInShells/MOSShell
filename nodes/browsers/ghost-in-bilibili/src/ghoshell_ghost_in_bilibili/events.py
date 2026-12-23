"""Ghost events from the shared topic bus, for the browser page.

The same ``GhostEventTopic`` feed the screen consumes: thinking, idle, tool
calls, output. This node only needs the one-line summary — it forwards each
event over the extension WS so the page's ball can show that the ghost is
alive, without the model having to say anything.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

from ghoshell_moss.types.topics.ghost import GhostEventTopic

__all__ = ["GhostEventFeed"]


class GhostEventFeed:
    def __init__(
        self,
        topics: Any,
        *,
        on_event: Callable[[Any], Awaitable[None]] | None = None,
    ) -> None:
        self._topics = topics
        self._on_event = on_event
        self._task: asyncio.Task | None = None
        self._seen = 0

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="gib-ghost-events")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def _run(self) -> None:
        subscriber = self._topics.subscribe_model(GhostEventTopic, maxsize=64)
        async with subscriber:
            while True:
                try:
                    event = await subscriber.poll_model(timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if event is None:
                    continue
                self._seen += 1
                if self._on_event is not None:
                    with contextlib.suppress(BaseException):
                        await self._on_event(event)
