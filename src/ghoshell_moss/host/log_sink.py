"""HostLogSink — the host process owns the runtime log files.

Other processes (one-shot ``moss`` CLIs, node cells, sandboxed emanation shells)
publish records over an AF_UNIX stream socket in the workspace's log directory
(``moss.sock``, newline-delimited JSON). The sink is a daemon thread that accepts
connections, validates the target file name, rebuilds a ``LogRecord`` and hands it
to the process-wide :func:`get_log_file_handler` so the host has exactly one writer
per file — rotation stays safe and a sandboxed CLI no longer touches the log file.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path

from ghoshell_moss.contracts.logger import (
    get_log_file_handler,
    get_moss_logger,
    moss_log_socket_path,
)

__all__ = ["HostLogSink"]


def _valid_target(target: object) -> bool:
    """Only allow a plain ``moss.log`` / ``moss.<cell>.log`` basename under the log dir."""
    if not isinstance(target, str) or not target:
        return False
    if target != Path(target).name:
        return False
    if "/" in target or "\\" in target or ".." in target:
        return False
    return target.startswith("moss") and target.endswith(".log")


class HostLogSink:
    """Listen for published log records and write them to files this process owns."""

    def __init__(self, log_dir):
        self._log_dir = Path(log_dir)
        self._socket_path = moss_log_socket_path(self._log_dir / "moss.log")
        self._server: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        self._logger = get_moss_logger()

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    def start(self) -> bool:
        """Bind and start the sink thread; degrade to no sink on failure."""
        if self._running:
            return True
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            if self._socket_path.exists():
                with contextlib.suppress(OSError):
                    self._socket_path.unlink()
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                server.bind(str(self._socket_path))
            except OSError:
                server.close()
                raise
            with contextlib.suppress(OSError):
                os.chmod(self._socket_path, 0o600)
            server.listen(16)
            server.settimeout(0.5)
            self._server = server
            self._running = True
            self._thread = threading.Thread(
                target=self._serve, name="moss-host-log-sink", daemon=True
            )
            self._thread.start()
            return True
        except OSError as e:
            self._logger.debug("host log sink: cannot start at %s: %s", self._socket_path, e)
            self._server = None
            self._running = False
            self._cleanup_socket()
            return False

    def stop(self) -> None:
        """Stop accepting, unlink the socket and wait for the accept loop to exit."""
        self._running = False
        server, self._server = self._server, None
        if server is not None:
            with contextlib.suppress(OSError):
                server.close()
        with self._connections_lock:
            conns, self._connections = list(self._connections), set()
        for conn in conns:
            with contextlib.suppress(OSError):
                conn.close()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)
        self._cleanup_socket()

    def _cleanup_socket(self) -> None:
        with contextlib.suppress(OSError):
            if self._socket_path.exists():
                self._socket_path.unlink()

    def _serve(self) -> None:
        server = self._server
        if server is None:
            return
        while self._running:
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._connections_lock:
                self._connections.add(conn)
            threading.Thread(
                target=self._handle_connection,
                args=(conn,),
                name="moss-host-log-sink-conn",
                daemon=True,
            ).start()

    def _handle_connection(self, conn: socket.socket) -> None:
        buffer = b""
        try:
            with conn:
                while self._running:
                    try:
                        chunk = conn.recv(65536)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        if not line.strip():
                            continue
                        self._dispatch_line(line)
        except OSError:
            return
        finally:
            with self._connections_lock:
                self._connections.discard(conn)

    def _dispatch_line(self, line: bytes) -> None:
        try:
            payload = json.loads(line.decode("utf-8"))
            if isinstance(payload, dict):
                self._dispatch(payload)
        except Exception:
            # A malformed line never breaks the sink.
            return

    def _dispatch(self, payload: dict) -> None:
        target = payload.get("target") or "moss.log"
        if not _valid_target(target):
            return
        try:
            record = logging.LogRecord(
                name=str(payload.get("name", "moss")),
                level=int(payload.get("levelno", logging.INFO)),
                pathname=str(payload.get("pathname", "")),
                lineno=int(payload.get("lineno", 0)),
                msg=str(payload.get("message", "")),
                args=(),
                exc_info=None,
                func=str(payload.get("funcName", "")),
            )
            created = float(payload.get("created", time.time()))
            record.created = created
            record.msecs = float(
                payload.get("msecs", (created - int(created)) * 1000.0)
            )
            record.levelname = str(
                payload.get("levelname", logging.getLevelName(record.levelno))
            )
            record.exc_text = payload.get("exc_text") or None
            record.process = int(payload.get("process", os.getpid()))
            handler = get_log_file_handler(self._log_dir / target)
            if record.levelno >= handler.level:
                handler.handle(record)
        except Exception:
            # Logging must never break the sink either.
            return
