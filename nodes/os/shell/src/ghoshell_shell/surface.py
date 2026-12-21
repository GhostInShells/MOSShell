"""The human-facing web surface for os/shell.

One port serves the page and its WebSocket.  Downlink: a full ``snapshot`` on
connect plus ``session.state`` / ``session.output`` / ``approval.pending`` /
``approval.resolved`` / ``session.input`` / ``focus`` / ``selected`` frames.
Uplink: the human's actions, routed straight to :class:`ShellCore` — never
through the model's command stream, so an emergency stop always lands.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from websockets.asyncio.server import ServerConnection, serve

from .core import ShellCore

__all__ = ["ShellSurface"]


class ShellSurface:
    def __init__(
        self,
        core: ShellCore,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        html_path: str | Path,
    ) -> None:
        self.core = core
        self._host = host
        self.port = port
        self._html_path = Path(html_path)
        self._clients: set[ServerConnection] = set()
        self._server = None

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.port}"

    async def broadcast(self, frame: dict[str, Any]) -> None:
        if not self._clients:
            return
        data = json.dumps(frame, ensure_ascii=False)
        dead = []
        for c in list(self._clients):
            try:
                await c.send(data)
            except Exception:
                dead.append(c)
        for c in dead:
            self._clients.discard(c)

    def snapshot(self) -> dict[str, Any]:
        return self.core.snapshot()

    def _page_ver(self) -> str:
        try:
            return hashlib.sha1(self._html_path.read_bytes()).hexdigest()[:10]
        except OSError:
            return ""

    def _process_request(self, connection: ServerConnection, request: Any):
        path = request.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                html = self._html_path.read_text(encoding="utf-8")
            except OSError:
                return connection.respond(500, "index.html not found")
            resp = connection.respond(200, html)
            del resp.headers["Content-Type"]
            resp.headers["Content-Type"] = "text/html; charset=utf-8"
            resp.headers["Cache-Control"] = "no-store"
            return resp
        if path == "/ws":
            return None
        if path == "/__ver":
            resp = connection.respond(200, json.dumps({"ver": self._page_ver()}))
            del resp.headers["Content-Type"]
            resp.headers["Content-Type"] = "application/json"
            return resp
        return connection.respond(404, "not found")

    async def _handler(self, connection: ServerConnection) -> None:
        self._clients.add(connection)
        try:
            await connection.send(json.dumps(self.snapshot(), ensure_ascii=False))
            async for raw in connection:
                try:
                    frame = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(frame, dict):
                    continue
                if frame.get("type") == "ping":
                    await connection.send(json.dumps({"type": "pong"}))
                    continue
                if frame.get("type") == "user.action":
                    await self._on_action(frame)
        finally:
            self._clients.discard(connection)

    async def _on_action(self, frame: dict[str, Any]) -> None:
        action = str(frame.get("action") or "")
        name = str(frame.get("session") or frame.get("name") or "")
        try:
            if action == "approve":
                result = await self.core.approve(
                    name,
                    accept=bool(frame.get("accept", True)),
                    command=frame.get("command"),
                    cwd=frame.get("cwd"),
                    env=frame.get("env"),
                    startup=frame.get("startup"),
                    inherit_env=frame.get("inherit_env"),
                    secrets=frame.get("secrets"),
                    note=str(frame.get("note") or ""),
                )
                await self.broadcast(self.snapshot())
            elif action == "human.input":
                result = await self.core.human_input(name, str(frame.get("text") or ""))
            elif action == "secret.input":
                result = await self.core.secret_input(
                    name,
                    str(frame.get("value") or ""),
                    secret_name=str(frame.get("secret_name") or ""),
                    remember=bool(frame.get("remember", True)),
                )
            elif action == "pause":
                result = await self.core.pause(name, "human")
            elif action == "resume":
                result = await self.core.resume(name, "human")
            elif action == "hand_over":
                result = await self.core.hand_over(name)
            elif action == "take_back":
                result = await self.core.take_back(name)
            elif action == "interrupt":
                result = await self.core.interrupt(name)
            elif action == "kill":
                result = await self.core.kill(name)
            elif action == "kill_all":
                result = await self.core.stop_all()
            elif action == "close":
                result = await self.core.close(name)
            elif action == "focus":
                result = await self.core.focus(name)
            elif action == "selection":
                result = await self.core.select(name, str(frame.get("text") or ""))
            else:
                result = f"[shell] unknown action {action!r}"
            await self.broadcast({"type": "result", "action": action, "text": result})
        except Exception as e:  # noqa: BLE001 — one bad action must not kill the link
            print(f"[shell] action {action!r} failed: {e!r}", file=sys.stderr)
            await self.broadcast({"type": "error", "text": f"{action} failed: {e}"})

    async def start(self) -> None:
        self._server = await serve(
            self._handler, self._host, self.port, process_request=self._process_request,
        )
        sockets = getattr(self._server, "sockets", None)
        if sockets:
            self.port = sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
