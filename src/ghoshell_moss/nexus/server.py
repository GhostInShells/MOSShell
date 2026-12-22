"""Nexus — a local, scope-isolated MOSS runtime served over HTTP.

One nexus process owns a fresh network scope (never mixed into the main net), runs a CTML
shell whose main channel is ``matrix`` (mesh + nodes), and exposes a small HTTP API on
127.0.0.1 for local control:

    POST /ctml?until=compiled|stopped|observed   body = one CTML unit
    POST /observe                                wait for the next observation frame
    POST /interrupt                              clear the running track
    GET  /facade?path=                           channel outline, or a channel subtree's facade
    POST /shutdown                               stop this nexus

The shell is driven without a mindflow: there is no consumer for signals, so ``send`` runs
one interpreter per request and ``observe`` drains the shell trajectory frames.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlsplit

from ghoshell_moss.channels.matrix_channel import new_matrix_channel
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.shell_trajectory import MShellTrajectory
from ghoshell_moss.core.blueprint.states_channel import new_shell_main_channel
from ghoshell_moss.core.ctml.shell.ctml_main import inject_system_primitives
from ghoshell_moss.core.ctml.shell.ctml_shell import new_ctml_shell
from ghoshell_moss.core.ctml.v1_0.prompts import ChannelMetaPrompter
from ghoshell_moss.message import Message, Text

__all__ = ["NexusServer", "messages_to_text"]

_REASONS = {
    200: "OK",
    400: "Bad Request",
    403: "Forbidden",
    404: "Not Found",
    409: "Conflict",
    500: "Internal Server Error",
}

_UNTIL_VALUES = ("compiled", "stopped", "observed")
_OBSERVE_POLL_SECONDS = 0.2


def messages_to_text(messages: Iterable[Message]) -> str:
    """Project messages to plain text — text contents only, in order."""
    parts: list[str] = []
    for message in messages:
        for content in message.as_contents(with_meta=True, join_text=True):
            text = Text.from_content(content)
            if text is not None:
                parts.append(text.text)
    return "\n".join(parts)


class NexusServer:
    """One nexus: an isolated-scope MOSS shell + matrix channel + a local HTTP API."""

    def __init__(
            self,
            *,
            env: Environment,
            name: str,
            roots: list[Path] | None = None,
            token: str = "",
            host: str = "127.0.0.1",
            port: int = 0,
    ) -> None:
        self._env = env
        self._name = name
        self._roots = list(roots) if roots else None
        self._token = token or ""
        self._host = host
        self._port_requested = port
        self._port = 0
        self._server: asyncio.AbstractServer | None = None
        self._stack: contextlib.AsyncExitStack | None = None
        self._matrix: Matrix | None = None
        self._shell: Any = None
        self._trajectory: MShellTrajectory | None = None
        self._cell_address = ""
        self._busy = False
        self._observing = False
        self._stop = asyncio.Event()
        self._logger = logging.getLogger("moss.nexus")

    # -- lifecycle ----------------------------------------------------

    async def __aenter__(self) -> "NexusServer":
        self._stack = contextlib.AsyncExitStack()
        try:
            matrix = Matrix.new(
                self._name,
                description=f"Nexus {self._name} — a local scope-isolated MOSS runtime",
                category="nexus",
                env=self._env,
                persist=True,
            )
            self._matrix = matrix
            self._cell_address = matrix.this.address
            main = new_shell_main_channel(description=f"Nexus {self._name} main channel")
            inject_system_primitives(main)
            main.import_channels(new_matrix_channel(matrix, roots=self._roots))
            shell = new_ctml_shell(
                name=self._name,
                description=f"Nexus {self._name}",
                parent_container=matrix.container,
                main_channel=main,
                experimental=False,
            )
            await self._stack.enter_async_context(matrix)
            await self._stack.enter_async_context(shell)
            await shell.refresh_metas(timeout=5.0)
            trajectory = await self._stack.enter_async_context(MShellTrajectory(shell))
            self._shell = shell
            self._trajectory = trajectory
            self._server = await asyncio.start_server(
                self._handle_conn, self._host, self._port_requested,
            )
            sockets = self._server.sockets or ()
            self._port = int(sockets[0].getsockname()[1]) if sockets else 0
            return self
        except BaseException:
            stack, self._stack = self._stack, None
            if stack is not None:
                with contextlib.suppress(Exception):
                    await stack.aclose()
            raise

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
            with contextlib.suppress(Exception):
                await server.wait_closed()
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()
        return None

    async def wait_closed(self) -> None:
        """Block until the HTTP ``/shutdown`` route (or an external close) stops this nexus."""
        await self._stop.wait()

    # -- identity -----------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def port(self) -> int:
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}"

    @property
    def cell_address(self) -> str:
        return self._cell_address

    # -- HTTP server --------------------------------------------------

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not request_line:
                return
            parts = request_line.decode("utf-8", "replace").split(" ", 2)
            if len(parts) < 2:
                await self._respond(writer, 400, {"ok": False, "error": "malformed request line"})
                return
            method, target = parts[0], parts[1]
            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=30.0)
                if line in (b"\r\n", b"\n", b""):
                    break
                key, sep, value = line.decode("utf-8", "replace").partition(":")
                if sep:
                    headers[key.strip().lower()] = value.strip()
            length = int(headers.get("content-length") or 0)
            body = await reader.readexactly(length) if length > 0 else b""
            parsed = urlsplit(target)
            query = parse_qs(parsed.query)
            result = await self._dispatch(method.upper(), parsed.path, query, headers, body, reader)
            if result is None:  # the client went away while we were waiting
                return
            status, payload = result
            await self._respond(writer, status, payload)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception as error:  # noqa: BLE001 — an HTTP handler must not crash the nexus
            self._logger.exception("nexus http handler failed: %s", error)
            with contextlib.suppress(Exception):
                await self._respond(writer, 500, {"ok": False, "error": f"internal error: {error}"})
        finally:
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    @staticmethod
    async def _respond(writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        head = (
            f"HTTP/1.1 {status} {_REASONS.get(status, 'OK')}\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8")
        writer.write(head + body)
        await writer.drain()

    async def _dispatch(
            self,
            method: str,
            path: str,
            query: dict[str, list[str]],
            headers: dict[str, str],
            body: bytes,
            reader: asyncio.StreamReader,
    ) -> tuple[int, dict[str, Any]] | None:
        if self._token:
            presented = headers.get("x-nexus-token") or (query.get("token") or [""])[0]
            if presented != self._token:
                return 403, {"ok": False, "error": "token required — pass --token <token>"}
        if method == "POST" and path == "/ctml":
            until = (query.get("until") or ["stopped"])[0]
            return await self._do_ctml(body.decode("utf-8", "replace"), until)
        if method == "POST" and path == "/observe":
            return await self._do_observe(reader)
        if method == "POST" and path == "/interrupt":
            return await self._do_interrupt()
        if method == "GET" and path == "/facade":
            return await self._do_facade((query.get("path") or [""])[0])
        if method == "POST" and path == "/shutdown":
            self._stop.set()
            return 200, {"ok": True, "text": f"nexus {self._name} shutting down"}
        return 404, {"ok": False, "error": f"unknown route: {method} {path}"}

    # -- CTML ---------------------------------------------------------

    async def _do_ctml(self, ctml: str, until: str) -> tuple[int, dict[str, Any]]:
        if until not in _UNTIL_VALUES:
            return 400, {"ok": False, "error": f"unknown until={until!r}; use compiled | stopped | observed"}
        if self._busy:
            return 409, {"ok": False, "error": "busy: another ctml call is still running"}
        self._busy = True
        error: str | None = None
        try:
            shell = self._shell
            assert shell is not None and self._trajectory is not None
            # Refresh metas before the interpreter preambles on them — the facade the CTML
            # is compiled against must be the live world.
            await shell.refresh_metas(timeout=5.0)
            interpreter = await shell.interpreter(kind="append", clear_after_exit=False)
            try:
                async with interpreter:
                    try:
                        interpreter.feed(ctml)
                        interpreter.commit()
                        await interpreter.wait_compiled(throw=True)
                        if until == "stopped":
                            await interpreter.wait_stopped()
                        elif until == "observed":
                            await interpreter.wait_tasks(
                                to_be_observed=True, clear_undone=False, throw=False,
                            )
                    except Exception as e:  # noqa: BLE001 — parse/exec errors become the reply
                        error = f"{type(e).__name__}: {e}"
            except Exception as e:  # noqa: BLE001
                if error is None:
                    error = f"{type(e).__name__}: {e}"
            await shell.refresh_metas(timeout=5.0)
            frame = self._trajectory.pop_frame()
            return 200, {
                "ok": error is None,
                "error": error,
                "until": until,
                "text": messages_to_text(frame.project()),
            }
        finally:
            self._busy = False

    async def _do_observe(self, reader: asyncio.StreamReader) -> tuple[int, dict[str, Any]] | None:
        if self._observing:
            return 409, {"ok": False, "error": "observe: another observe is already waiting"}
        self._observing = True
        try:
            shell, trajectory = self._shell, self._trajectory
            assert shell is not None and trajectory is not None
            await shell.refresh_metas(timeout=5.0)
            while True:
                if trajectory.peek().events:
                    break
                # Wait one tick for events; abort if the client closed its connection
                # (a bash-side timeout kills the request — the waiter must go with it).
                try:
                    chunk = await asyncio.wait_for(reader.read(1), timeout=_OBSERVE_POLL_SECONDS)
                except asyncio.TimeoutError:
                    continue
                if not chunk:
                    return None
            await shell.refresh_metas(timeout=5.0)
            frame = trajectory.pop_frame()
            return 200, {"ok": True, "text": messages_to_text(frame.project())}
        finally:
            self._observing = False

    async def _do_interrupt(self) -> tuple[int, dict[str, Any]]:
        shell = self._shell
        assert shell is not None
        await shell.clear()
        return 200, {"ok": True, "text": "interrupted"}

    # -- facade -------------------------------------------------------

    async def _do_facade(self, path: str) -> tuple[int, dict[str, Any]]:
        shell, trajectory = self._shell, self._trajectory
        assert shell is not None and trajectory is not None
        await shell.refresh_metas(timeout=5.0)
        facade = trajectory.facade
        metas = facade.channel_metas(available_only=True)
        if not path:
            return 200, {"ok": True, "text": facade.channels_description()}
        selected = [p for p in sorted(metas) if p == path or p.startswith(path + ".")]
        if not selected:
            candidates = [p for p in sorted(metas) if p.startswith(path)]
            return 404, {
                "ok": False,
                "error": f"no channel {path!r}",
                "text": "\n".join(candidates or sorted(metas)),
            }
        text = "\n\n".join(
            ChannelMetaPrompter(p, metas[p]).full_facade() for p in selected
        )
        return 200, {"ok": True, "text": text}
