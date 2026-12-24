"""HTTP + WebSocket surface for the web research page.

One port: `/` serves index.html, `/api/state` returns the read model, `/ws` pushes
state frames and takes human selection frames. The page is a pure projection —
all data lives in SQLite via the store.
"""

from __future__ import annotations

import asyncio
import json
from http import HTTPStatus
from pathlib import Path
from typing import Any

from websockets.asyncio.server import ServerConnection, serve

from .store import RETENTION_DAYS


class ResearchSurface:
    def __init__(
            self,
            *,
            host: str,
            port: int,
            html_path: Path,
            get_state: Any,
            room: str = "",
            on_send: Any = None,
            on_translate: Any = None,
            on_poi: Any = None,
            on_todo: Any = None,
            on_poi_create: Any = None,
            on_activity: Any = None,
    ) -> None:
        self._host = host
        self.port = port
        self._html_path = Path(html_path)
        self._get_state = get_state
        self._room = room or ""
        """The MessageBox room the page's text input posts to (default: ghost inbox)."""
        self._on_send = on_send
        self._on_translate = on_translate
        self._on_poi = on_poi
        self._on_todo = on_todo
        self._on_poi_create = on_poi_create
        self._on_activity = on_activity
        self._days: int | None = RETENTION_DAYS
        self._topic = ""
        self._selected = ""
        self._selection = ""
        self._clients: set[ServerConnection] = set()
        self._server: Any = None
        self._state: dict[str, Any] = {}
        self._state_lock = asyncio.Lock()

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.port}"

    # -- view state -------------------------------------------------------

    def days(self) -> int | None:
        return self._days

    def topic(self) -> str:
        return self._topic

    def selected(self) -> str:
        return self._selected

    def viewing(self) -> str:
        if self._selected:
            return self._selected
        return self._topic

    def selection(self) -> str:
        """The text currently selected in the right panel (named notice, like file_editor)."""
        return self._selection

    def room(self) -> str:
        """The MessageBox room the page's input box posts to."""
        return self._room

    def set_days(self, days: int | None) -> None:
        self._days = days

    def set_topic(self, topic: str) -> None:
        if topic and topic != self._topic:
            self._topic = topic
            self._selected = ""
        elif topic:
            self._topic = topic

    def set_selected(self, addr: str) -> None:
        self._selected = addr or ""

    def remember(self, state: dict[str, Any]) -> None:
        self._state = state
        self._state = self._enrich(state)

    def _enrich(self, state: dict[str, Any]) -> dict[str, Any]:
        out = dict(state)
        out.setdefault("selected", self._selected)
        out.setdefault("topic", self._topic)
        out.setdefault("room", self._room)
        out.setdefault("type", "state")
        return out

    def snapshot(self) -> dict[str, Any]:
        return self._enrich(self._get_state(days=self._days, topic=self._topic, selected=self._selected))

    def push_state(self, state: dict[str, Any]) -> None:
        """Remember a store-built state and broadcast it to every connected page."""
        if state.get("topic"):
            self._topic = str(state["topic"])
        if "selected" in state:
            self._selected = str(state.get("selected") or "")
        self._state = self._enrich(state)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self._broadcast(self._state))

    # -- activity log -----------------------------------------------------

    def _note(self, kind: str, addr: str = "", text: str = "") -> None:
        """Tell the node's channel one page interaction happened (activity stream)."""
        if self._on_activity is None:
            return
        try:
            self._on_activity(kind, addr, text)
        except Exception:  # noqa: BLE001 — an activity log failure must not break the page
            pass

    # -- server -----------------------------------------------------------

    def _process_request(self, connection: ServerConnection, request: Any):
        path = request.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                html = self._html_path.read_text(encoding="utf-8")
            except OSError:
                return connection.respond(HTTPStatus.INTERNAL_SERVER_ERROR, "index.html not found")
            response = connection.respond(HTTPStatus.OK, html)
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "text/html; charset=utf-8"
            response.headers["Cache-Control"] = "no-store, max-age=0"
            return response
        if path == "/api/state":
            # query: days, topic, selected
            raw = request.path.split("?", 1)[1] if "?" in request.path else ""
            query: dict[str, str] = {}
            for part in raw.split("&"):
                k, _, v = part.partition("=")
                if k:
                    query[k] = v
            old = self._days
            if "days" in query:
                try:
                    v = int(query["days"])
                    self._days = v if v > 0 else None
                except ValueError:
                    pass
            try:
                state = self._get_state(days=self._days, topic=self._topic, selected=self._selected)
            finally:
                self._days = old
            return connection.respond(HTTPStatus.OK, json.dumps(self._enrich(state), ensure_ascii=False))
        if path == "/ws":
            return None
        return connection.respond(HTTPStatus.NOT_FOUND, "not found")

    async def _handler(self, connection: ServerConnection) -> None:
        self._clients.add(connection)
        try:
            await connection.send(json.dumps(self.snapshot(), ensure_ascii=False))
            async for message in connection:
                try:
                    frame = json.loads(message)
                except (TypeError, ValueError):
                    continue
                kind = frame.get("type")
                if kind == "select":
                    addr = str(frame.get("addr", "") or "")
                    if addr:
                        self.set_selected(addr)
                        if "/" not in addr and addr.startswith("#"):
                            self.set_topic(addr)
                    self._note("select", addr, "topic" if ("/" not in addr) else "node")
                    await self._broadcast(self.snapshot())
                elif kind == "topic":
                    addr = str(frame.get("addr", "") or "")
                    self.set_topic(addr)
                    self._note("topic", addr)
                    await self._broadcast(self.snapshot())
                elif kind == "selection":
                    text = str(frame.get("text", "") or "").strip()
                    self._selection = text[:1200] if text else ""
                    if text:
                        self._note("selection", self._selected or self._topic, text[:100])
                    else:
                        self._note("selection", self._selected or self._topic, "(cleared)")
                elif kind == "days":
                    try:
                        v = int(frame.get("days", RETENTION_DAYS))
                    except (TypeError, ValueError):
                        v = RETENTION_DAYS
                    self.set_days(v if v > 0 else None)
                    self._note("days", "", str(v))
                    await self._broadcast(self.snapshot())
                elif kind == "send":
                    text = str(frame.get("text", "") or "").strip()
                    if not text:
                        continue
                    await self._note_async("send", "", text[:200])
                    await self._handle_send(text)
                elif kind == "translate":
                    addr = str(frame.get("addr", "") or "")
                    lang = str(frame.get("lang", "") or "zh").strip().lower() or "zh"
                    if addr:
                        self._note("translate", addr, lang)
                    if addr and self._on_translate is not None:
                        asyncio.create_task(self._handle_translate(addr, lang))
                elif kind == "poi":
                    addr = str(frame.get("addr", "") or "")
                    try:
                        poi_id = int(frame.get("poi_id", 0))
                    except (TypeError, ValueError):
                        continue
                    if addr and poi_id and self._on_poi is not None:
                        try:
                            msg = await asyncio.to_thread(self._on_poi, addr, poi_id)
                        except Exception as exc:  # noqa: BLE001 — report, do not kill the socket
                            await self._broadcast({"type": "poi_result", "ok": False, "error": str(exc)})
                        else:
                            self._note("poi", addr, str(msg or ""))
                            await self._broadcast(self.snapshot())
                elif kind == "poi_create":
                    label = str(frame.get("label", "") or "").strip()
                    color = str(frame.get("color", "") or "").strip()
                    desc = str(frame.get("desc", "") or "").strip()
                    addr = str(frame.get("addr", "") or "").strip()
                    if not label or self._on_poi_create is None:
                        continue
                    try:
                        out = await asyncio.to_thread(self._on_poi_create, label, color, desc, addr)
                    except Exception as exc:  # noqa: BLE001
                        await self._broadcast({"type": "poi_create_result", "ok": False, "error": str(exc)})
                    else:
                        poi = out.get("poi", {}) if isinstance(out, dict) else {}
                        attached = str(out.get("attached", "") or "") if isinstance(out, dict) else ""
                        self._note("poi_create", addr, f"{label} ({poi.get('color', color)}) {attached}".strip())
                        await self._broadcast({"type": "poi_create_result", "ok": True, "poi": poi,
                                               "attached": attached})
                        await self._broadcast(self.snapshot())
                elif kind == "todo":
                    try:
                        todo_id = int(frame.get("id", 0))
                    except (TypeError, ValueError):
                        continue
                    done = bool(frame.get("done", True))
                    if todo_id and self._on_todo is not None:
                        try:
                            item = await asyncio.to_thread(self._on_todo, todo_id, done)
                        except Exception as exc:  # noqa: BLE001 — report, do not kill the socket
                            await self._broadcast({"type": "todo_result", "ok": False, "error": str(exc)})
                        else:
                            addr = str((item or {}).get("addr", "")) if isinstance(item, dict) else ""
                            self._note("todo", addr, "done" if done else "open")
                            await self._broadcast(self.snapshot())
                elif kind == "refresh":
                    self._note("refresh")
                    await self._broadcast(self.snapshot())
        finally:
            self._clients.discard(connection)

    async def _note_async(self, kind: str, addr: str = "", text: str = "") -> None:
        await asyncio.to_thread(self._note, kind, addr, text)

    async def _handle_send(self, text: str) -> None:
        if self._on_send is None:
            await self._broadcast({"type": "sent", "ok": False, "error": "no message room wired on this node"})
            return
        try:
            out = await asyncio.to_thread(self._on_send, text)
        except Exception as exc:  # noqa: BLE001
            await self._broadcast({"type": "sent", "ok": False, "error": str(exc), "room": self._room})
            return
        room = ""
        if isinstance(out, dict):
            room = str(out.get("room", "") or "")
        await self._broadcast({"type": "sent", "ok": True, "room": room or self._room,
                              "text": text[:200]})

    async def _handle_translate(self, addr: str, lang: str = "zh") -> None:
        lang = (lang or "zh").strip().lower() or "zh"
        await self._broadcast({"type": "translation", "addr": addr, "lang": lang, "state": "loading"})
        try:
            out = await self._on_translate(addr, lang)  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001
            await self._broadcast({"type": "translation", "addr": addr, "lang": lang,
                                   "state": "error", "error": str(exc)})
            return
        if isinstance(out, dict):
            text = str(out.get("text", "") or "")
            cached = bool(out.get("cached", False))
        else:
            text = str(out or "")
            cached = False
        await self._broadcast({"type": "translation", "addr": addr, "lang": lang, "state": "ok",
                               "text": text, "cached": cached})
        # the translation was saved to SQLite — push state so a reload keeps it
        await self._broadcast(self.snapshot())

    async def _broadcast(self, frame: dict[str, Any]) -> None:
        if not self._clients:
            return
        payload = json.dumps(frame, ensure_ascii=False)
        for ws in list(self._clients):
            try:
                await ws.send(payload)
            except Exception:  # noqa: BLE001 — one dead client must not stop the rest
                self._clients.discard(ws)

    async def start(self) -> None:
        self._server = await serve(self._handler, self._host, self.port, process_request=self._process_request)
        sockets = getattr(self._server, "sockets", None)
        if sockets:
            self.port = sockets[0].getsockname()[1]

    async def stop(self) -> None:
        for ws in list(self._clients):
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
        self._clients.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
