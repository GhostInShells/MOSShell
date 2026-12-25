"""Bridge: webview services on the mesh → items in the screen store.

The screen consumes the ``webview`` service kind (matrix-operator's reference
kind). It does not invent a protocol: ``WebViewClient`` already does discovery,
snapshot and stream, and reports change by callback. This module is the thin
translation from "the set of live views changed" to "materialize / release items".

Two rules the model relies on:

* **Adopt onto the desktop, never into a group.** Choosing where things go is the
  model's job; a discoverer that quietly arranged would be stealing that move.
* **A destroy is a tombstone.** When the model/human destroys an adopted window,
  the store records its address so the next change event does not resurrect it;
  the bridge only adopts what the store reports it lacks.

The bridge starts and stops with the screen node. If no webview provider ever
appears, it simply holds an empty set.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from ghoshell_moss.services.webview import WebViewClient

from . import projection as P
from .model import Awaiting, ScreenModel

__all__ = ["WebViewBridge"]

FrameSink = Callable[[dict[str, Any]], Awaitable[None]]


def _awaiting(state: Any) -> Awaiting | None:
    """The webview condition's awaiting → the screen model's own gate record."""
    waiting = getattr(state, "awaiting", None)
    if waiting is None:
        return None
    return Awaiting(
        description=getattr(waiting, "description", ""),
        url=getattr(waiting, "url", None),
    )


class WebViewBridge:
    """Keeps the store in step with the live web views on the mesh.

    Construct with a connected ``WebViewClient`` (via ``matrix.connect_service``);
    call ``start`` to subscribe. Every change re-reads the client's ``items()`` and
    reconciles: new addresses materialize onto the desktop, gone addresses release.
    """

    def __init__(self, model: ScreenModel, client: WebViewClient, *, emit: FrameSink) -> None:
        self._model = model
        self._client = client
        self._emit = emit
        self._handle: Any = None
        self._quiet_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Subscribe to the client's changes. Idempotent."""
        if self._handle is not None:
            return
        self._handle = self._client.on_change(self._on_change)
        await self._on_change()

    def stop(self) -> None:
        if self._quiet_task is not None and not self._quiet_task.done():
            self._quiet_task.cancel()
        self._quiet_task = None
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def _schedule_watch_quiet(self) -> None:
        """Arm a one-shot state push for when the next watched tile goes quiet."""
        delay = self._model.watch_next_expiry()
        if delay is None:
            return
        if self._quiet_task is not None and not self._quiet_task.done():
            self._quiet_task.cancel()
        self._quiet_task = asyncio.create_task(self._watch_quiet_after(delay))

    async def _watch_quiet_after(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay + 0.05)
            if self._model.watch_on():
                await self._emit(P.state_frame(self._model))
                self._schedule_watch_quiet()
        except asyncio.CancelledError:
            pass

    # -- reconcile ---------------------------------------------------------

    async def _on_change(self) -> None:

        inbox_before = self._model.inbox_rev
        live = {item.address: item for item in self._client.items()}
        changed = False
        status_changed = False
        for address, item in live.items():
            existing = self._model.item_of_service(address)
            if existing is not None:
                # Already here: the only thing a change can carry now is its face
                # and its doing (action/awaiting). Faces change on their own clock,
                # so they travel as their own delta instead of dragging the whole
                # arrangement along.
                faced = self._model.set_face(
                    existing.id, item.state.face_line, item.state.face_art
                )

                statused = self._model.set_status(
                    existing.id, item.state.action, _awaiting(item.state)
                )
                if statused is not None:
                    status_changed = True
                if faced is not None or statused is not None:
                    await self._emit(P.face_frame(faced or statused))
                continue
            adopted = self._model.adopt(
                address,
                item.declaration.url,
                label=item.declaration.title,
                icon=item.declaration.icon,
                description=getattr(item.declaration, "description", "") or "",
            )
            if adopted is not None:
                face = self._model.set_face(
                    adopted.id, item.state.face_line, item.state.face_art
                ) or adopted

                if self._model.set_status(
                    face.id, item.state.action, _awaiting(item.state)
                ) is not None:
                    status_changed = True
                await self._emit(P.open_frame(face))
                changed = True

        known = self._model.adopted()
        for address in [a for a in known if a not in live]:
            item_id = known[address]
            if self._model.release(address) is not None:
                await self._emit(P.close_frame(item_id))
                changed = True


        if self._model.inbox_rev != inbox_before:
            await self._emit({"type": "inbox", "entries": self._model.inbox()})
        if changed or (self._model.watch_on() and status_changed):
            await self._emit(P.state_frame(self._model))
            if self._model.watch_on():
                self._schedule_watch_quiet()