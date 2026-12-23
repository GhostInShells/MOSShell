"""Human-facing web surface for ghost-in-bilibili.

One port serves the node's own page and its live WebSocket. The page is a mirror
of ``BridgeModel`` — every page the extension reported, its authorization grid
and the live playback state — plus one input: a bilibili URL to open in a tab.

The flow through the page:

- downlink carries a ``snapshot`` frame on connect and whenever the model changes;
- uplink carries ``open`` — the human pasted a URL — which the node hands to the
  extension (a new tab), and ``ping``.

The page is a window on the node, not a control surface: authorization stays
where it always was, the ball on the video page. The page never grants.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Response
from websockets.protocol import State

from .model import BridgeModel

__all__ = ["BilibiliSurface"]

_PUBLISH_INTERVAL = 0.4
"""How often the snapshot is compared and pushed — fast enough that play/pause
and the progress feel live, slow enough not to churn."""


class BilibiliSurface:
    def __init__(
        self,
        model: BridgeModel,
        *,
        html_path: Path,
        extension_dir: Path | None = None,
        on_open: Callable[[str], Awaitable[Any]] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._model = model
        self._html_path = html_path
        self._extension_dir = extension_dir or html_path.resolve().parent / "extension"
        self._on_open = on_open
        self._host = host
        self._port = port
        self._server = None
        self.port = port
        self._clients: set[ServerConnection] = set()
        self._publisher: asyncio.Task | None = None
        self._last_sent: str = ""

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.port}/"

    async def start(self) -> None:
        self._server = await serve(
            self._handler,
            self._host,
            self._port,
            process_request=self._process_request,
        )
        sockets = getattr(self._server, "sockets", None)
        if sockets:
            self.port = sockets[0].getsockname()[1]
        self._publisher = asyncio.create_task(self._publish_loop())

    async def stop(self) -> None:
        if self._publisher is not None:
            self._publisher.cancel()
            self._publisher = None
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    # -- HTTP -------------------------------------------------------------

    def _process_request(self, connection: ServerConnection, request: Any):
        path = request.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                html = self._html_path.read_text(encoding="utf-8")
            except OSError:
                return connection.respond(500, "index.html not found")
            response = connection.respond(200, html)
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "text/html; charset=utf-8"
            response.headers["Cache-Control"] = "no-store"
            return response
        if path == "/ws":
            return None
        if path == "/reveal":
            message = self._reveal_extension_dir()
            response = connection.respond(200, json.dumps({"message": message}, ensure_ascii=False))
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json; charset=utf-8"
            response.headers["Cache-Control"] = "no-store"
            return response
        if path == "/extension.zip":
            data = self._extension_zip()
            headers = Headers([
                ("Content-Type", "application/zip"),
                ("Content-Disposition", 'attachment; filename="ghost-in-bilibili-extension.zip"'),
                ("Content-Length", str(len(data))),
                ("Cache-Control", "no-store"),
            ])
            return Response(200, "OK", headers, data)
        if path == "/__ver":
            try:
                ver = hashlib.sha1(self._html_path.read_bytes()).hexdigest()[:10]
            except OSError:
                ver = "missing"
            response = connection.respond(200, json.dumps({"ver": ver}))
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            response.headers["Cache-Control"] = "no-store, max-age=0"
            return response
        return connection.respond(404, "not found")

    def _reveal_extension_dir(self) -> str:
        """Open the extension directory in the OS file manager."""
        target = self._extension_dir.resolve()
        if not target.is_dir():
            return f"目录不存在: {target}"
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            elif sys.platform.startswith("win"):
                subprocess.Popen(["explorer", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
            return str(target)
        except Exception as exc:  # pragma: no cover - depends on the desktop
            return f"打不开: {exc}"

    def _extension_zip(self) -> bytes:
        """Pack the extension directory so the page can hand out the extension."""
        buf = io.BytesIO()
        if self._extension_dir.is_dir():
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for item in sorted(self._extension_dir.iterdir()):
                    if item.is_file():
                        zf.write(item, f"ghost-in-bilibili-extension/{item.name}")
        return buf.getvalue()

    # -- WS ---------------------------------------------------------------

    def _payload(self) -> str:
        return json.dumps({"type": "snapshot", **self._model.snapshot()}, ensure_ascii=False)

    async def _handler(self, connection: ServerConnection) -> None:
        self._clients.add(connection)
        try:
            await connection.send(self._payload())
            async for raw in connection:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if msg.get("type") == "open":
                    url = str(msg.get("url") or "").strip()
                    if url and self._on_open is not None:
                        await self._on_open(url)
        except Exception:
            pass
        finally:
            self._clients.discard(connection)

    async def _publish_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(_PUBLISH_INTERVAL)
                if not self._clients:
                    continue
                payload = self._payload()
                if payload == self._last_sent:
                    continue
                self._last_sent = payload
                for conn in list(self._clients):
                    if conn.state is not State.OPEN:
                        self._clients.discard(conn)
                        continue
                    try:
                        await conn.send(payload)
                    except Exception:
                        self._clients.discard(conn)
        except asyncio.CancelledError:
            pass
