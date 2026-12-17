"""Contract tests for the runtime log transport.

Covers the host sink / socket publisher round-trip and the binder policy in
``contracts.logger``: socket when a host sink is reachable, direct file otherwise,
and degrade silently when the log file cannot be opened.
"""

import logging
import time
from pathlib import Path

import pytest

from ghoshell_moss.contracts import logger as logger_contract
from ghoshell_moss.contracts.logger import (
    MOSS_FILE_HANDLER_NAME,
    SocketLogHandler,
    bind_moss_file_handler,
    moss_log_socket_path,
)
from ghoshell_moss.host.log_sink import HostLogSink


def _wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def _fresh_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def _bound_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if h.get_name() == MOSS_FILE_HANDLER_NAME]


def _unbind(logger: logging.Logger) -> None:
    for handler in _bound_handlers(logger):
        logger.removeHandler(handler)
        handler.close()


def test_host_sink_receives_published_record(tmp_path):
    sink = HostLogSink(tmp_path)
    assert sink.start()
    logger = _fresh_logger("test-log-sink-roundtrip")
    handler = SocketLogHandler(sink.socket_path, target="moss.log")
    logger.addHandler(handler)
    try:
        logger.info("hello from a sandboxed cli")
        log_file = tmp_path / "moss.log"
        assert _wait_for(
            lambda: log_file.exists() and "hello from a sandboxed cli" in log_file.read_text()
        )
        text = log_file.read_text()
        assert "test-log-sink-roundtrip" in text
        assert "INFO" in text
    finally:
        logger.removeHandler(handler)
        handler.close()
        sink.stop()


def test_binder_prefers_socket_for_non_host(tmp_path):
    sink = HostLogSink(tmp_path)
    assert sink.start()
    logger = _fresh_logger("test-binder-socket")
    log_file = tmp_path / "moss.log"
    try:
        bind_moss_file_handler(logger, log_file, is_host=False)
        handlers = _bound_handlers(logger)
        assert len(handlers) == 1
        assert isinstance(handlers[0], SocketLogHandler)
        logger.warning("published via binder")
        assert _wait_for(
            lambda: log_file.exists() and "published via binder" in log_file.read_text()
        )
    finally:
        _unbind(logger)
        sink.stop()


def test_binder_writes_file_directly_when_no_socket(tmp_path):
    logger = _fresh_logger("test-binder-direct")
    log_file = tmp_path / "moss.log"
    try:
        bind_moss_file_handler(logger, log_file, is_host=False)
        handlers = _bound_handlers(logger)
        assert len(handlers) == 1
        assert not isinstance(handlers[0], SocketLogHandler)
        logger.error("direct file fallback")
        assert "direct file fallback" in log_file.read_text()
    finally:
        _unbind(logger)


def test_binder_writes_directly_in_host_even_with_socket(tmp_path):
    sink = HostLogSink(tmp_path)
    assert sink.start()
    logger = _fresh_logger("test-binder-host")
    log_file = tmp_path / "moss.log"
    try:
        bind_moss_file_handler(logger, log_file, is_host=True)
        handlers = _bound_handlers(logger)
        assert len(handlers) == 1
        assert not isinstance(handlers[0], SocketLogHandler)
        logger.info("host writes directly")
        assert "host writes directly" in log_file.read_text()
    finally:
        _unbind(logger)
        sink.stop()


def test_binder_degrades_when_log_file_cannot_be_opened(tmp_path, monkeypatch):
    def _denied(*args, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(logger_contract, "get_log_file_handler", _denied)
    logger = _fresh_logger("test-binder-denied")
    bind_moss_file_handler(logger, tmp_path / "moss.log", is_host=False)
    assert _bound_handlers(logger) == []
    # A command must keep running when logging cannot bind.
    logger.info("must not raise")


def test_socket_handler_swallows_broken_connection(tmp_path):
    sink = HostLogSink(tmp_path)
    assert sink.start()
    logger = _fresh_logger("test-socket-broken")
    handler = SocketLogHandler(sink.socket_path, target="moss.log")
    logger.addHandler(handler)
    try:
        sink.stop()
        logger.info("after the sink stopped")  # must not raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def test_sink_removes_stale_socket_on_start(tmp_path):
    socket_path = tmp_path / "moss.sock"
    socket_path.write_text("stale")
    sink = HostLogSink(tmp_path)
    try:
        assert sink.start()
        assert sink.socket_path.exists()
    finally:
        sink.stop()
    assert not sink.socket_path.exists()


def test_socket_path_falls_back_when_unix_path_is_too_long():
    long_dir = Path("/tmp") / ("x" * 120)
    socket_path = moss_log_socket_path(long_dir / "moss.log")
    assert len(str(socket_path).encode()) < 100
    assert socket_path == moss_log_socket_path(long_dir / "moss.log")
