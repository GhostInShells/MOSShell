"""The messagebox viewer channel — a read-only observation surface.

The node only watches: it never opens a MessageBus, never sends, never writes
``messagebox.db``. Verbs are two observation moves (``show``, ``animation``);
human moves on the page are passive (named notices) and never raise signals.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from ghoshell_moss.core.blueprint.channel_builder import new_channel

from .graph import GraphModel
from .reader import ReadOnlyMessageBox, preview

__all__ = ["build_messagebox_viewer_channel"]


def build_messagebox_viewer_channel(
    reader: ReadOnlyMessageBox,
    *,
    surface: Any = None,
    graph: GraphModel | None = None,
    namespace: str = "",
) -> Any:
    graph = graph or GraphModel()
    graph.topic_name = f"messagebox/{namespace}" if namespace else ""
    selected: dict[str, str] = {"kind": "", "room": "", "account": ""}
    animation_state = {"on": True}
    recent: deque[str] = deque(maxlen=8)

    try:
        graph.load_snapshot(reader.snapshot())
    except Exception:  # read-only reader already swallows sqlite errors; guard anyway
        pass

    chan = new_channel(
        name="messagebox_viewer",
        description=(
            "a read-only visualization of this ghost's messagebox — accounts, rooms, "
            "membership and live message flow. It observes only: no send, no write. "
            "The human-facing page is the point; the channel is just two observation "
            "verbs plus notices."
        ),
    )

    @chan.build.instruction
    def instruction() -> str:
        return (
            "## messagebox_viewer (read-only)\n"
            "This node draws the message plane for a human: account/room graph, "
            "membership, chat history and message-flow animation. It is a pure "
            "observer — it never sends messages and never writes messagebox.db; "
            "use the `messagebox` channel for reads/writes.\n"
            "- `show(room='', account='')` — point the page at a room or account.\n"
            "- `animation(on=True)` — switch the message-flow animation; returns its state.\n"
            "Human moves on the page are passive: the `selected` named notice says what "
            "the human is looking at (no signal per click).\n"
            "A live web surface is in the `url` notice."
        )

    def _note(text: str) -> None:
        recent.append(f"[{time.strftime('%H:%M:%S')}] {text}")

    def _state() -> dict[str, Any]:
        return graph.state(selected=selected, animation=animation_state["on"])

    # -- surface bridging ---------------------------------------------------

    async def _on_action(frame: dict[str, Any]) -> None:
        action = str(frame.get("action") or "")
        if action == "select_room":
            room = str(frame.get("room") or "")
            if room:
                selected.update(kind="room", room=room, account="")
                _note(f"human selected room {room}")
                detail = await _detail_frame(room)
                if surface is not None:
                    await surface.broadcast(detail)
        elif action == "select_account":
            account = str(frame.get("account") or "")
            if account:
                selected.update(kind="account", room="", account=account)
                _note(f"human selected account {account}")
                if surface is not None:
                    await surface.broadcast(reader.account_detail(account) | {"type": "account"})
        elif action == "load_history":
            room = str(frame.get("room") or selected.get("room") or "")
            if room:
                before = frame.get("before_seq")
                page = reader.history(
                    room,
                    before_seq=int(before) if before is not None else None,
                    limit=int(frame.get("limit") or 50),
                )
                if surface is not None:
                    await surface.broadcast({"type": "history", **page})
        elif action == "toggle_animation":
            animation_state["on"] = bool(frame.get("on", not animation_state["on"]))
            _note(f"animation {'on' if animation_state['on'] else 'off'}")
            if surface is not None:
                await surface.broadcast({"type": "animation", "on": animation_state["on"]})

    async def _detail_frame(room: str) -> dict[str, Any]:
        detail = reader.room_detail(room)
        return {"type": "room", "room": room, **detail}

    if surface is not None:
        surface.get_state = _state
        surface.on_action = _on_action

    # -- ingest (called by main.py on each topic / DB message) -------------

    async def ingest_event(event: dict[str, Any]) -> dict[str, Any]:
        frame = graph.ingest_event(event)
        ts = time.strftime("%H:%M:%S", time.localtime(frame.get("sent_at") or time.time()))
        _note(
            f"{frame.get('sender')} → {frame.get('room')}: "
            f"{preview(frame.get('body_preview') or '', 60)}"
        )
        if surface is not None:
            await surface.broadcast({"type": "event", "event": frame})
        return frame

    # -- public surface helpers for main.py ---------------------------------

    chan.ingest_event = ingest_event  # type: ignore[attr-defined]
    chan.graph_state = _state  # type: ignore[attr-defined]

    # -- notices ------------------------------------------------------------

    @chan.build.named_notices
    def named_notices() -> dict[str, str]:
        notices: dict[str, str] = {}
        if surface is not None:
            notices["url"] = surface.url
        if selected.get("kind") == "room" and selected.get("room"):
            notices["selected"] = f"room: {selected['room']} — what the human is looking at on the page"
        elif selected.get("kind") == "account" and selected.get("account"):
            notices["selected"] = f"account: {selected['account']} — what the human is looking at on the page"
        visible = list(recent)[-3:]
        if visible:
            notices["activity"] = "\n".join(visible)
        notices["animation"] = "on" if animation_state["on"] else "off"
        return notices

    @chan.build.notice
    def notice() -> str:
        counts = graph.state(animation=animation_state["on"])["counts"]
        lines = []
        if surface is not None:
            lines.append(f"url: {surface.url}")
        lines.append(
            f"data: {graph.db_path or '(no db)'} · topic {graph.topic_name or '(db poll)'}"
        )
        lines.append(
            f"accounts: {counts['accounts']} | rooms: {counts['rooms']} | events: {counts['messages']}"
        )
        lines.append(f"animation: {'on' if animation_state['on'] else 'off'}")
        return "\n".join(lines)

    # -- verbs (observation only) -------------------------------------------

    @chan.build.command()
    async def show(room: str = "", account: str = "") -> str:
        """Point the page at one room or account (observation only)."""
        target = (room or account or "").strip()
        if not target:
            return "show needs a room or an account"
        if account and not room:
            selected.update(kind="account", room="", account=account)
            if surface is not None:
                await surface.broadcast(reader.account_detail(account) | {"type": "account"})
            return f"showing account {account}"
        selected.update(kind="room", room=room, account="")
        if surface is not None:
            await surface.broadcast(await _detail_frame(room))
        return f"showing room {room}"

    @chan.build.command()
    async def animation(on: bool = True) -> str:
        """Switch the message-flow animation on/off; returns its state."""
        animation_state["on"] = bool(on)
        if surface is not None:
            await surface.broadcast({"type": "animation", "on": animation_state["on"]})
        return f"animation {'on' if animation_state['on'] else 'off'}"

    # Test/diagnostic accessors (the channel's own notice functions are local to
    # the builder; attaching them makes them readable without booting a shell).
    chan.viewer_notice = notice  # type: ignore[attr-defined]
    chan.viewer_named_notices = named_notices  # type: ignore[attr-defined]

    return chan
