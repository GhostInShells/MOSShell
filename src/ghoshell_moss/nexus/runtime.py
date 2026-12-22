"""NexusRuntime — the nexus process itself: own-scope matrix + CTML shell + mindflow.

Started as a subprocess by the parent bridge (``moss nexus serve``). Its network scope is
derived from the parent's (``<parent_scope>--<name>``), so nothing of it leaks into the
parent's mesh. It speaks the loopback control protocol for ``interpret`` and posts its
results — and every attention as a moment — into the messagebox room it was started with.

Every posted message is also announced on stdout as one jsonl event (``{"event": "message",
"message": <MessageTopic>}``): the bridge republishes it on the parent scope's messagebox
topic, because the two scopes do not share a topic bus.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable

from ghoshell_moss.channels.matrix_channel import new_matrix_channel
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.message_bus import Message
from ghoshell_moss.core.blueprint.mindflow import Mindflow, NucleusMeta
from ghoshell_moss.core.blueprint.shell_trajectory import MShellTrajectory
from ghoshell_moss.core.blueprint.states_channel import new_shell_main_channel
from ghoshell_moss.core.ctml.shell.ctml_main import inject_system_primitives
from ghoshell_moss.core.ctml.shell.ctml_shell import new_ctml_shell
from ghoshell_moss.project.messagebox.topic import MessageTopic

from .wire import MOSS_MESSAGE_TYPE, encode_messages

__all__ = ["NexusRuntime"]


class NexusRuntime:
    """The nexus process: own matrix scope, a CTML shell, a mindflow, a loopback control port."""

    def __init__(
            self,
            *,
            env: Environment,
            name: str,
            room: str,
            roots: list[Path] | None = None,
            token: str = "",
    ) -> None:
        self._env = env
        self._name = name
        self._room = room
        self._roots = list(roots) if roots else None
        self._token = token or ""
        self._logger = logging.getLogger("moss.nexus")
        self._stack: contextlib.AsyncExitStack | None = None
        self._matrix: Matrix | None = None
        self._shell: Any = None
        self._trajectory: MShellTrajectory | None = None
        self._mindflow: Mindflow | None = None
        self._box: Any = None
        self._server: asyncio.AbstractServer | None = None
        self._port = 0
        self._cell_address = ""
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None
        self._attention_task: asyncio.Task | None = None
        self._stop = asyncio.Event()

    # -- lifecycle ----------------------------------------------------

    async def __aenter__(self) -> "NexusRuntime":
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
            self._shell = shell
            self._trajectory = await self._stack.enter_async_context(MShellTrajectory(shell))

            self._box = matrix.message_box(f"nexus/{self._name}")

            mindflow = self._build_mindflow(matrix)
            self._mindflow = mindflow
            await self._stack.enter_async_context(mindflow)
            await mindflow.wait_started()
            self._attention_task = asyncio.create_task(
                self._attention_loop(), name="nexus-attention",
            )

            self._server = await asyncio.start_server(self._handle_conn, "127.0.0.1", 0)
            sockets = self._server.sockets or ()
            self._port = int(sockets[0].getsockname()[1]) if sockets else 0
            self._worker_task = asyncio.create_task(
                self._interpret_worker(), name="nexus-interpret-worker",
            )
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
        for task in (self._worker_task, self._attention_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._worker_task = None
        self._attention_task = None
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()
        return None

    # -- identity -----------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def port(self) -> int:
        return self._port

    @property
    def cell_address(self) -> str:
        return self._cell_address

    @property
    def scope(self) -> str:
        return self._env.network_scope

    async def wait_closed(self) -> None:
        await self._stop.wait()

    def stop(self) -> None:
        self._stop.set()

    # -- stdout events (to the bridge) --------------------------------

    def emit_event(self, event: dict) -> None:
        """Write one jsonl event line to stdout (the bridge reads these)."""
        print(json.dumps(event, ensure_ascii=False), flush=True)

    # -- control server (loopback TCP, one json line per request) ------

    async def _handle_conn(
            self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    ) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not line:
                return
            try:
                request = json.loads(line.decode("utf-8", "replace"))
            except json.JSONDecodeError as error:
                response = {"ok": False, "error": f"bad request json: {error}"}
            else:
                response = await self._handle_request(request)
            writer.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception as error:  # noqa: BLE001 — a control handler must not crash the nexus
            self._logger.exception("nexus control handler failed: %s", error)
        finally:
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def _handle_request(self, request: dict) -> dict:
        if not isinstance(request, dict):
            return {"ok": False, "error": "request must be a json object"}
        if self._token and request.get("token") != self._token:
            return {"ok": False, "error": "token required — pass --token <token>"}
        op = request.get("op")
        if op == "interpret":
            ctml = str(request.get("ctml") or "")
            if not ctml.strip():
                return {"ok": False, "error": "empty ctml"}
            if request.get("interrupt"):
                await self._interrupt()
            await self._queue.put(ctml)
            return {"ok": True, "accepted": True, "pending": self._queue.qsize()}
        return {"ok": False, "error": f"unknown op {op!r}"}

    async def _interrupt(self) -> None:
        shell = self._shell
        if shell is not None:
            await shell.clear()

    # -- interpretation worker -----------------------------------------

    async def _interpret_worker(self) -> None:
        while True:
            ctml = await self._queue.get()
            try:
                ok, messages, error = await self._run_ctml(ctml)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001
                ok, messages, error = False, [], f"{type(error).__name__}: {error}"
            if ok and messages:
                await self._post_message(
                    encode_messages(messages),
                    message_type=MOSS_MESSAGE_TYPE,
                    tags=["ctml"],
                )
            elif ok:
                await self._post_message("", tags=["ctml"])
            else:
                await self._post_message(f"error: {error}", tags=["ctml", "error"])

    async def _run_ctml(self, ctml: str) -> tuple[bool, list[Message], str]:
        shell, trajectory = self._shell, self._trajectory
        assert shell is not None and trajectory is not None
        await shell.refresh_metas(timeout=5.0)
        error: str | None = None
        interpreter = await shell.interpreter(kind="append", clear_after_exit=False)
        try:
            async with interpreter:
                try:
                    interpreter.feed(ctml)
                    interpreter.commit()
                    await interpreter.wait_compiled(throw=True)
                    await interpreter.wait_stopped()
                except Exception as e:  # noqa: BLE001 — parse/exec errors become the message
                    error = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001
            if error is None:
                error = f"{type(e).__name__}: {e}"
        await shell.refresh_metas(timeout=5.0)
        frame = trajectory.pop_frame()
        return error is None, list(frame.project()), error or ""

    # -- mindflow: attention → a moment message -------------------------

    def _build_mindflow(self, matrix: Matrix) -> Mindflow:
        from ghoshell_moss.core.mindflow import new_default_mindflow

        mindflow = new_default_mindflow(logger=self._logger)
        for meta in self._collect_nuclei_metas(matrix):
            try:
                nucleus = meta.factory(matrix.container)
            except NotImplementedError:
                continue
            except Exception as error:  # noqa: BLE001
                self._logger.warning("nexus: skip nucleus %s: %s", meta.name(), error)
                continue
            try:
                mindflow.with_nucleus(nucleus, override=True)
            except Exception as error:  # noqa: BLE001
                self._logger.warning("nexus: nucleus %s rejected: %s", meta.name(), error)
        return mindflow

    @staticmethod
    def _collect_nuclei_metas(matrix: Matrix) -> Iterable[NucleusMeta]:
        """Nuclei declared by the project manifests (``MOSS.manifests.nuclei``)."""
        try:
            manifests = matrix.project.project_manifests()
        except Exception as error:  # noqa: BLE001
            logging.getLogger("moss.nexus").warning(
                "nexus: cannot read project manifests for nuclei: %s", error,
            )
            return
        for manifest in manifests.nuclei():
            if manifest.is_error():
                continue
            try:
                yield manifest.value()
            except Exception:  # noqa: BLE001
                continue

    async def _attention_loop(self) -> None:
        mindflow = self._mindflow
        assert mindflow is not None
        try:
            async for thinking in mindflow.thinking_loop():
                try:
                    async with thinking:
                        moment = thinking.moment
                        inputs = list(moment.inputs_messages(
                            with_hint=False, with_command_executing=False,
                        ))
                        percepts = list(moment.percepts_messages())
                        messages = [*inputs, *percepts]
                        await self._post_message(
                            encode_messages(messages) if messages else "",
                            message_type=MOSS_MESSAGE_TYPE if messages else "",
                            tags=["moment"],
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as error:  # noqa: BLE001
                    self._logger.exception("nexus moment emission failed: %s", error)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            self._logger.exception("nexus attention loop failed: %s", error)

    # -- message posting (room + stdout relay) --------------------------

    async def _post_message(
            self,
            body: str,
            *,
            message_type: str = "",
            tags: list[str] | None = None,
    ) -> Message | None:
        box = self._box
        if box is None:
            return None
        try:
            message = await asyncio.to_thread(
                box.send, self._room, body,
                message_type=message_type, tags=tuple(tags or ()),
            )
        except Exception as error:  # noqa: BLE001 — a room write failure must not kill the loop
            self._logger.error("nexus: cannot post to room %s: %s", self._room, error)
            return None
        self.emit_event({
            "event": "message",
            "message": MessageTopic.from_message(message).model_dump(),
        })
        return message
