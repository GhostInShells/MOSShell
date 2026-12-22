"""NexusBridge — the parent ``moss nexus serve`` process.

It lives in the parent scope: it runs a parent-scope matrix (for that scope's
``TopicService``), spawns the nexus runtime as a subprocess in its derived scope
(``<parent_scope>--<name>``), and relays the runtime's ``message`` events onto the
parent-scope messagebox topic — the runtime's own topic bus belongs to its own scope,
so without the relay the parent's messagebox would never wake on those messages.

It owns the registry entry (the runtime's loopback control port) and the child's lifetime.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
from pathlib import Path

from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.concepts.topic import TopicService
from ghoshell_moss.nexus.registry import NexusRegistry
from ghoshell_moss.project.messagebox.topic import MessageTopic

__all__ = ["NexusBridge"]

_READY_TIMEOUT = 30.0


class NexusBridge:
    """The parent process of one nexus: parent-scope matrix + topic relay + registry entry."""

    def __init__(
            self,
            *,
            env: Environment,
            name: str,
            room: str,
            roots: list[Path] | None = None,
            token: str = "",
            scope: str = "",
    ) -> None:
        self._env = env
        self._name = name
        self._room = room
        self._roots = list(roots) if roots else None
        self._token = token or ""
        self._scope = scope or f"{env.network_scope}--{name}"
        self._logger = logging.getLogger("moss.nexus")
        self._stack: contextlib.AsyncExitStack | None = None
        self._matrix: Matrix | None = None
        self._topics: TopicService | None = None
        self._namespace = env.ghost_name if not env.no_ghost else "workspace"
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._ready_info: dict | None = None
        self._exited = asyncio.Event()
        self._stop = asyncio.Event()
        self._registry: NexusRegistry | None = None
        self._entry: dict | None = None

    # -- lifecycle ----------------------------------------------------

    async def __aenter__(self) -> "NexusBridge":
        self._stack = contextlib.AsyncExitStack()
        try:
            self._registry = NexusRegistry(self._env.workspace_path)
            existing = self._registry.read(self._name)
            if existing is not None and NexusRegistry.is_alive(existing.get("pid")):
                raise RuntimeError(
                    f"nexus {self._name!r} is already running "
                    f"(pid {existing.get('pid')}, port {existing.get('port')})"
                )

            matrix = Matrix.new(
                f"{self._name}-bridge",
                description=f"Nexus {self._name} bridge — parent-scope cell for the topic relay",
                category="nexus",
                env=self._env,
                persist=True,
                singleton=False,
            )
            await self._stack.enter_async_context(matrix)
            self._matrix = matrix
            with contextlib.suppress(Exception):
                self._topics = matrix.container.force_fetch(TopicService)

            config = {
                "name": self._name,
                "room": self._room,
                "workspace": str(self._env.workspace_path),
                "project": str(self._env.project_path),
                "mode": self._env.mode_name,
                "ghost": self._env.ghost_name,
                "network": self._env.network,
                "scope": self._scope,
                "roots": [str(p) for p in (self._roots or [])],
                "token": self._token,
            }
            self._proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "ghoshell_moss.nexus.child",
                json.dumps(config, ensure_ascii=False),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
            self._reader_task = asyncio.create_task(
                self._read_child(), name=f"nexus-bridge-reader:{self._name}",
            )
            await self._wait_ready()
            self._write_registry()
            return self
        except BaseException:
            stack, self._stack = self._stack, None
            await self._shutdown()
            if stack is not None:
                with contextlib.suppress(Exception):
                    await stack.aclose()
            raise

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self._shutdown()
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()
        return None

    async def _shutdown(self) -> None:
        if self._registry is not None:
            with contextlib.suppress(Exception):
                self._registry.remove(self._name)
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            # Graceful first: close stdin (the child's stdin-EOF watcher calls runtime.stop(),
            # so its teardown — matrix close, the nodes it started stop — runs). SIGTERM is
            # the child's second graceful path; kill is only the last resort.
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        await proc.wait()
        reader, self._reader_task = self._reader_task, None
        if reader is not None and not reader.done():
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reader

    async def _wait_ready(self) -> None:
        ready = asyncio.create_task(self._ready.wait())
        exited = asyncio.create_task(self._exited.wait())
        try:
            done, pending = await asyncio.wait(
                {ready, exited}, timeout=_READY_TIMEOUT,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in (ready, exited):
                if not task.done():
                    task.cancel()
        if self._ready_info is not None:
            return
        proc = self._proc
        code = proc.returncode if proc is not None else None
        raise RuntimeError(f"nexus {self._name!r} failed to become ready (child exit code {code})")

    def _write_registry(self) -> None:
        assert self._registry is not None and self._ready_info is not None
        proc = self._proc
        self._entry = {
            "name": self._name,
            "host": "127.0.0.1",
            "port": int(self._ready_info["port"]),
            "pid": os.getpid(),
            "child_pid": proc.pid if proc is not None else 0,
            "scope": self._scope,
            "room": self._room,
            "cell": str(self._ready_info.get("cell") or ""),
            "token_required": bool(self._token),
        }
        self._registry.write(self._name, self._entry)

    # -- child events --------------------------------------------------

    async def _read_child(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                try:
                    event = json.loads(line.decode("utf-8", "replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("event")
                if kind == "ready":
                    self._ready_info = event
                    self._ready.set()
                elif kind == "message":
                    self._relay_message(event.get("message"))
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            self._logger.exception("nexus bridge reader failed: %s", error)
        finally:
            self._exited.set()
            self._stop.set()

    def _relay_message(self, raw: object) -> None:
        if self._topics is None or raw is None:
            return
        try:
            topic = MessageTopic.model_validate(raw)
            self._topics.pub(topic, name=f"messagebox/{self._namespace}")
        except Exception as error:  # noqa: BLE001 — a relay failure must not kill the bridge
            self._logger.warning("nexus bridge: message relay failed: %s", error)

    # -- waits ----------------------------------------------------------

    async def wait_closed(self) -> None:
        await self._stop.wait()

    def request_stop(self) -> None:
        self._stop.set()

    @property
    def entry(self) -> dict | None:
        return self._entry

    @property
    def namespace(self) -> str:
        return self._namespace
