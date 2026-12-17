"""Logging contract — logger utilities, file handler policy and the socket publisher.

The host process owns the runtime log files; every other process (a one-shot ``moss``
CLI, a node cell, an emanation's sandboxed shell) publishes records over an AF_UNIX
socket next to the log files and the host's :class:`HostLogSink` writes them. The
shared funnel :func:`bind_moss_file_handler` is the only place that decides which
transport a process gets:

- the host process (marked with :func:`mark_host_process`) writes the file directly;
- another process whose log directory has a connectable ``moss.sock`` gets a
  :class:`SocketLogHandler`;
- otherwise it opens the file directly (the historical behaviour);
- if opening the file is denied (e.g. inside a sandbox), the handler is dropped
  silently — logging must never break the command.
"""

from ghoshell_common.contracts import LoggerItf, config_logger_from_yaml
import hashlib
import json
import logging
import os
import socket
import tempfile
import threading
from pathlib import Path

__all__ = [
    "LoggerItf", 'config_logger_from_yaml', 'get_console_logger',
    "get_moss_logger", "default_logger_formatter",
    "MOSS_FILE_HANDLER_NAME", "MOSS_LOG_SOCKET_NAME", "bind_moss_file_handler",
    "moss_log_socket_path", "get_log_file_handler", "SocketLogHandler",
    "mark_host_process", "is_host_process",
]

MOSS_FILE_HANDLER_NAME = 'moss_file_handler'
MOSS_LOG_SOCKET_NAME = 'moss.sock'

_HOST_PROCESS = False
_FILE_HANDLERS: dict[str, logging.Handler] = {}
_FILE_HANDLERS_LOCK = threading.Lock()


def mark_host_process() -> None:
    """Mark this process as the host — it writes log files directly and runs the sink."""
    global _HOST_PROCESS
    _HOST_PROCESS = True


def is_host_process() -> bool:
    """Whether this process was marked as the host (never inferred from the socket)."""
    return _HOST_PROCESS


def get_moss_logger() -> logging.Logger:
    return logging.getLogger('moss')


def default_logger_formatter() -> logging.Formatter:
    return logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s [%(filename)s:%(lineno)d]"
    )


def moss_log_socket_path(log_file) -> Path:
    """The host log sink socket for the log directory holding ``log_file``.

    AF_UNIX paths are limited to 104 bytes (including the trailing NUL on macOS);
    a long workspace path falls back to a deterministic short path under the system
    temp directory so both host and publisher resolve the same address.
    """
    log_dir = Path(log_file).absolute().parent
    candidate = log_dir / MOSS_LOG_SOCKET_NAME
    if len(os.fsencode(str(candidate))) <= 100:
        return candidate
    digest = hashlib.sha1(str(log_dir).encode('utf-8')).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f'moss-log-{digest}.sock'


def get_log_file_handler(
        log_file,
        *,
        handler_name: str = MOSS_FILE_HANDLER_NAME,
) -> logging.Handler:
    """One shared TimedRotatingFileHandler per log file in this process.

    Both the binder (host direct write) and the sink (writes records published by
    other processes) use this registry, so the host has one writer per file.
    """
    from logging.handlers import TimedRotatingFileHandler

    key = str(Path(log_file).absolute())
    with _FILE_HANDLERS_LOCK:
        handler = _FILE_HANDLERS.get(key)
        if handler is not None:
            return handler
        path = Path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = TimedRotatingFileHandler(
            filename=str(path),
            # 'midnight' 按自然日边界算轮换点; 'd' 取的是 (文件 mtime + 24h),
            # 而每个 moss 命令都是新建 handler 的短命进程 — 每天都用反而永远轮不到.
            when='midnight',
            interval=1,
            backupCount=5,
        )
        handler.set_name(handler_name)
        handler.setLevel(logging.INFO)
        handler.setFormatter(default_logger_formatter())
        _FILE_HANDLERS[key] = handler
        return handler


class SocketLogHandler(logging.Handler):
    """Publish log records to the host's log sink over an AF_UNIX stream socket.

    Each record is one newline-delimited JSON object. Failures are swallowed: a
    logging transport must never break the command that is logging.
    """

    def __init__(self, socket_path, target: str, *, timeout: float = 0.05):
        super().__init__(logging.INFO)
        self._socket_path = str(socket_path)
        self._target = target
        self._timeout = timeout
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._connect()

    def _connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self._timeout)
        try:
            sock.connect(self._socket_path)
        except OSError:
            sock.close()
            raise
        self._sock = sock

    def _close_socket(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _serialize(self, record: logging.LogRecord) -> bytes:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        exc_text = record.exc_text
        if record.exc_info:
            formatter = self.formatter or default_logger_formatter()
            try:
                exc_text = formatter.formatException(record.exc_info)
            except Exception:
                exc_text = None
        payload = {
            "created": record.created,
            "msecs": record.msecs,
            "levelno": record.levelno,
            "levelname": record.levelname,
            "name": record.name,
            "message": message,
            "pathname": record.pathname,
            "lineno": record.lineno,
            "funcName": record.funcName,
            "process": record.process,
            "exc_text": exc_text,
            "target": self._target,
        }
        return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")

    def emit(self, record: logging.LogRecord) -> None:
        try:
            data = self._serialize(record)
            with self._lock:
                if self._sock is None:
                    self._connect()
                assert self._sock is not None
                self._sock.sendall(data)
        except Exception:
            # Drop the record and the connection; the next emit reconnects.
            with self._lock:
                self._close_socket()

    def close(self) -> None:
        with self._lock:
            self._close_socket()
        super().close()


def bind_moss_file_handler(
        logger: logging.Logger,
        log_file,
        *,
        handler_name: str = MOSS_FILE_HANDLER_NAME,
        is_host: bool | None = None,
) -> None:
    """把运行时日志 handler 绑到 logger 上 — 幂等 (按 handler name 去重).

    logging.yml 只配格式/等级, 文件路径与轮换策略是运行时确定的, 由这里统一:
    TimedRotatingFileHandler(when='midnight', backupCount=5) → log_file.

    Project (首选装配点) 与 MatrixLoggerProvider (兜底) 都走这个函数, 共享同一
    handler name 做幂等去重, 避免第二份真源 (曾因此漏改 when='d').

    传输策略也收敛在这里: host 进程直写文件; 非 host 进程若 workspace 有可连的
    ``moss.sock`` 就发布给它; 否则直写文件; 再失败 (例如沙箱里 EPERM) 则静默降级.
    ``is_host`` 默认取进程标记 (:func:`is_host_process`), 显式传入供测试/调用方裁决.
    """
    for h in logger.handlers:
        if h.get_name() == handler_name:
            return

    log_file = Path(log_file)
    host = is_host_process() if is_host is None else is_host
    if not host:
        socket_path = moss_log_socket_path(log_file)
        if socket_path.exists():
            try:
                handler: logging.Handler = SocketLogHandler(
                    socket_path, target=log_file.name
                )
                handler.set_name(handler_name)
                handler.setFormatter(default_logger_formatter())
                logger.addHandler(handler)
                return
            except OSError:
                pass

    try:
        handler = get_log_file_handler(log_file, handler_name=handler_name)
    except OSError:
        # Logging must never break a command (sandboxed CLI cannot write the log file).
        return
    logger.addHandler(handler)


def get_console_logger(level=logging.ERROR, name: str = "ghost"):
    """
    quickly get console logger for debugging purposes
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s  - %(filename)s:%(lineno)d ")
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger
