"""Minimal MJPEG viewer — lets a human see the ghost's camera field of view.

Runs an aiohttp server in the matrix event loop. A browser opening
``http://127.0.0.1:<port>/stream`` consumes a ``multipart/x-mixed-replace``
stream of JPEG frames pulled from the controller's rolling cache. No frontend
build: an ``<img src="/stream">`` or a direct page nav works.

This is the view-only baseline of the family contract's "minimal GUI", and it is
**announced on the mesh as a webview** (see main.py): a human can put the live
picture in a window without anyone opening a url. Hosting interactive events
(e.g. authorization clicks) is still a heavier build and a separate decision.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Callable, Optional

from aiohttp import web

_BOUNDARY = "frame"
_HTML_PATH = Path(__file__).with_name("viewer.html")


class MjpegViewer:
    def __init__(
        self,
        latest_jpeg: Callable[[], Optional[bytes]],
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        fps: float = 10.0,
        info: Optional[Callable[[], dict[str, Any]]] = None,
    ):
        self._latest_jpeg = latest_jpeg
        self._host = host
        self._port = port
        self._fps = fps
        self._info = info
        self._runner: Optional[web.AppRunner] = None
        self._last_frame_at: Optional[float] = None
        self._frames = 0

    @property
    def port(self) -> int:
        return self._port

    def build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self._index)
        app.router.add_get("/stream", self._stream)
        app.router.add_get("/state", self._state)
        return app

    async def start(self) -> None:
        self._runner = web.AppRunner(self.build_app())
        await self._runner.setup()
        site = web.TCPSite(self._runner, self._host, self._port)
        await site.start()

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _index(self, request: web.Request) -> web.Response:
        try:
            html = _HTML_PATH.read_text(encoding="utf-8")
        except OSError:
            html = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                "<title>camera</title></head><body style='margin:0;background:#000'>"
                "<img src='/stream' style='width:100vw;height:100vh;object-fit:contain'/></body></html>"
            )
        return web.Response(
            text=html,
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def _state(self, request: web.Request) -> web.Response:
        data: dict[str, Any] = {
            "fps": self._fps,
            "frames": self._frames,
            "last_frame_at": self._last_frame_at,
        }
        if self._info is not None:
            try:
                data.update(self._info() or {})
            except Exception:
                pass
        return web.json_response(data, headers={"Cache-Control": "no-store"})

    async def _stream(self, request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(
            headers={"Content-Type": f"multipart/x-mixed-replace; boundary={_BOUNDARY}"},
        )
        await resp.prepare(request)
        try:
            while True:
                jpg = self._latest_jpeg()
                if jpg:
                    chunk = (
                        f"--{_BOUNDARY}\r\n"
                        "Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpg)}\r\n\r\n"
                    ).encode("ascii") + jpg + b"\r\n"
                    await resp.write(chunk)
                    self._last_frame_at = time.time()
                    self._frames += 1
                await asyncio.sleep(1.0 / self._fps)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp
