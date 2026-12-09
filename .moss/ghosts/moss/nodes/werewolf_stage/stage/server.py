"""HTTP + WebSocket for the table — one port, no extra dependencies.

A plain GET returns a file from ``web/``; ``/ws`` is the live channel. The server never
holds game state: every message it sends is ``stage.state()``, and every message it
accepts is a control frame the stage understands.
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
from pathlib import Path
from typing import Any

from websockets.asyncio.server import ServerConnection, serve

__all__ = ["StageServer"]

logger = logging.getLogger("werewolf.server")


class StageServer:
    def __init__(self, stage, web_dir: Path, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.stage = stage
        self.web_dir = web_dir
        self.host = host
        self.port = port
        self._clients: set[ServerConnection] = set()
        self._server: Any = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    # -- lifecycle ------------------------------------------------------- #

    async def start(self) -> None:
        self._server = await serve(
            self._handler,
            self.host,
            self.port,
            process_request=self._process_request,
            max_size=2**20,
        )
        sockets = getattr(self._server, "sockets", None)
        if sockets:
            self.port = sockets[0].getsockname()[1]
        self.stage.url = self.url
        self.stage.subscribe(self.broadcast)
        logger.info("werewolf: stage at %s", self.url)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self._clients.clear()

    # -- static files ---------------------------------------------------- #

    def _process_request(self, connection: ServerConnection, request: Any):
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            return None
        if path == "/favicon.ico":
            return connection.respond(204, "")
        if path == "/state":
            body = json.dumps(self.stage.state(), ensure_ascii=False)
            response = connection.respond(200, body)
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json; charset=utf-8"
            return response
        name = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
        target = (self.web_dir / name).resolve()
        if not target.is_relative_to(self.web_dir.resolve()) or not target.is_file():
            return connection.respond(404, "not found")
        try:
            body = target.read_text(encoding="utf-8")
        except OSError:
            return connection.respond(500, "read failed")
        content_type = mimetypes.guess_type(str(target))[0] or "text/plain"
        if content_type.startswith("text/") or content_type in ("application/javascript",):
            content_type += "; charset=utf-8"
        response = connection.respond(200, body)
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = content_type
        return response

    # -- websocket ------------------------------------------------------- #

    async def _handler(self, connection: ServerConnection) -> None:
        self._clients.add(connection)
        try:
            await connection.send(self._encode({"type": "state", "state": self.stage.state()}))
            async for raw in connection:
                try:
                    frame = json.loads(raw)
                except (TypeError, ValueError):
                    await connection.send(self._encode({"type": "notice", "text": "无法解析的消息"}))
                    continue
                try:
                    text = await self.stage.handle_command(frame)
                except Exception as exc:
                    logger.exception("werewolf: command failed")
                    text = f"指令失败：{type(exc).__name__}: {exc}"
                await connection.send(self._encode({"type": "notice", "text": text}))
        except Exception:
            logger.debug("werewolf: client dropped", exc_info=True)
        finally:
            self._clients.discard(connection)

    @staticmethod
    def _encode(frame: dict) -> str:
        return json.dumps(frame, ensure_ascii=False)

    async def broadcast(self, state: dict) -> None:
        if not self._clients:
            return
        payload = self._encode({"type": "state", "state": state})
        await asyncio.gather(
            *(self._send(client, payload) for client in list(self._clients)),
            return_exceptions=True,
        )

    async def _send(self, connection: ServerConnection, payload: str) -> None:
        try:
            await connection.send(payload)
        except Exception:
            self._clients.discard(connection)
