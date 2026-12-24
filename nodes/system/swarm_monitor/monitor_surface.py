"""The monitor's human-facing web surface — one page, one WebSocket, read-only.

``GET /`` serves the page, ``GET /api/state`` the current snapshot, ``/ws`` pushes a
``{"type": "state", ...snapshot}`` frame on connect and whenever the landscape changes.
Uplink is ignored: the monitor never drives anything.

Two optional detail endpoints feed the drawer; both are read-only and best-effort:

- ``GET /api/hive?name=<hive>`` — the hive's own declaration (workspaces, presets),
  queried through the matrix service operator by the node.
- ``GET /api/ground?path=<absolute path>`` — the nearest ``GROUND.md`` at or above a
  directory (the same convention the terminal node uses: a position's cognitive field).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import ServerConnection, serve

__all__ = ["MonitorSurface"]


class MonitorSurface:
    def __init__(
            self,
            *,
            host: str,
            port: int,
            html_path: Path,
            get_state: Callable[[], dict[str, Any]],
            get_hive_detail: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None,
            get_ground: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._html_path = html_path
        self._get_state = get_state
        self._get_hive_detail = get_hive_detail
        self._get_ground = get_ground
        self._clients: set[ServerConnection] = set()
        self._server: Any = None
        self.port = port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.port}"

    @staticmethod
    def _json(connection: ServerConnection, status: int, payload: dict[str, Any]):
        body = json.dumps(payload, ensure_ascii=False, default=str)
        response = connection.respond(status, body)
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = "application/json; charset=utf-8"
        return response

    async def _process_request(self, connection: ServerConnection, request: Any):
        parsed = urlsplit(request.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path in ("/", "/index.html"):
            try:
                html = self._html_path.read_text(encoding="utf-8")
            except OSError:
                return connection.respond(500, "index.html not found")
            response = connection.respond(200, html)
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "text/html; charset=utf-8"
            return response
        if path == "/api/state":
            payload = json.dumps(self._get_state(), ensure_ascii=False, default=str)
            response = connection.respond(200, payload)
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json; charset=utf-8"
            return response
        if path == "/api/hive":
            if self._get_hive_detail is None:
                return self._json(connection, 404, {"found": False, "error": "hive detail unavailable"})
            name = (query.get("name") or [""])[0]
            try:
                detail = await self._get_hive_detail(name)
            except Exception as e:  # noqa: BLE001 — a failed probe is a result, not a crash
                return self._json(connection, 200, {"found": False, "error": str(e)})
            if detail is None:
                return self._json(connection, 404, {"found": False, "error": f"no hive {name!r}"})
            return self._json(connection, 200, {"found": True, **detail})
        if path == "/api/ground":
            if self._get_ground is None:
                return self._json(connection, 404, {"found": False, "error": "ground unavailable"})
            target = (query.get("path") or [""])[0]
            try:
                result = await self._get_ground(target)
            except Exception as e:  # noqa: BLE001
                return self._json(connection, 200, {"found": False, "error": str(e)})
            return self._json(connection, 200, result)
        if path == "/ws":
            return None
        return connection.respond(404, "not found")

    async def _handler(self, connection: ServerConnection) -> None:
        self._clients.add(connection)
        try:
            state = await asyncio.to_thread(self._get_state)
            await connection.send(self._encode({"type": "state", **state}))
            async for _ in connection:
                pass  # read-only surface: uplink is ignored
        finally:
            self._clients.discard(connection)

    @staticmethod
    def _encode(frame: dict[str, Any]) -> str:
        return json.dumps(frame, ensure_ascii=False, default=str)

    async def broadcast(self, frame: dict[str, Any]) -> None:
        if not self._clients:
            return
        payload = self._encode(frame)
        await asyncio.gather(*(self._send(c, payload) for c in list(self._clients)))

    async def _send(self, connection: ServerConnection, payload: str) -> None:
        try:
            await connection.send(payload)
        except Exception:  # noqa: BLE001 — a dead client must not stop the broadcast
            self._clients.discard(connection)

    async def start(self) -> None:
        self._server = await serve(
            self._handler, self._host, self._port, process_request=self._process_request,
        )
        sockets = getattr(self._server, "sockets", None)
        if sockets:
            self.port = sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
