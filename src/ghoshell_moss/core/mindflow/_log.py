"""Mindflow log — an internal, append-only jsonl record of signals and impulses.

One queue, one writer thread. ``add_signal`` may be called from any thread (zenoh / node
callbacks), so the caller side only snapshots a small dict and ``put_nowait``s it; the writer
thread owns the files. Files rotate by local date:

    <root>/YYYY-MM-DD_signals.jsonl
    <root>/YYYY-MM-DD_impulses.jsonl

Retention is pruned once at ``start()`` — the last ``retention_days`` days of files stay, older
ones are deleted. No timer, no background sweep: the cost is one directory listing per boot.
"""

from __future__ import annotations

import datetime
import json
import logging
import queue
import threading
from pathlib import Path
from typing import Any, Iterable

__all__ = ["MindflowLog"]

_PREVIEW_CHARS = 300
_VALID_STREAMS = ("signals", "impulses")


def _preview(text: str) -> str:
    text = (text or "").strip()
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS].rstrip() + "…"


def _messages_preview(messages: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for message in messages or ():
        try:
            out.append(_preview(message.to_content_string()))
        except Exception:  # noqa: BLE001 — a log must never fail on odd content
            out.append("")
    return out


def _priority_value(priority: Any) -> int:
    try:
        return int(priority)
    except Exception:  # noqa: BLE001
        return -1


def signal_record(signal: Any) -> dict[str, Any]:
    """Snapshot one Signal into a small json-friendly dict (taken on the caller thread)."""
    return {
        "at": datetime.datetime.now().isoformat(timespec="milliseconds"),
        "id": getattr(signal, "id", ""),
        "name": getattr(signal, "name", ""),
        "role": getattr(signal, "role", None),
        "priority": _priority_value(getattr(signal, "priority", None)),
        "strength": getattr(signal, "strength", None),
        "complete": getattr(signal, "complete", None),
        "issuer": getattr(signal, "issuer", ""),
        "trace_id": getattr(signal, "trace_id", ""),
        "description": _preview(getattr(signal, "description", "")),
        "messages": _messages_preview(getattr(signal, "messages", ())),
        "state": getattr(signal, "__state__", ""),
    }


def impulse_record(impulse: Any) -> dict[str, Any]:
    """Snapshot one Impulse into a small json-friendly dict (taken on the caller thread)."""
    mode = getattr(impulse, "mode", "")
    mode_value = getattr(mode, "value", mode)
    return {
        "at": datetime.datetime.now().isoformat(timespec="milliseconds"),
        "id": getattr(impulse, "id", ""),
        "source": getattr(impulse, "source", ""),
        "role": getattr(impulse, "role", ""),
        "priority": _priority_value(getattr(impulse, "priority", None)),
        "complete": getattr(impulse, "complete", None),
        "mode": str(mode_value or ""),
        "description": _preview(getattr(impulse, "description", "")),
        "messages": _messages_preview(getattr(impulse, "messages", ())),
    }


class MindflowLog:
    """Append-only jsonl log for mindflow signals and impulses.

    ``root`` is the log directory (e.g. ``<workspace>/runtime/logs/<ghost_name>``). The log is
    inert until ``start()`` and stops cleanly on ``close()``; ``signal()`` / ``impulse()`` are
    safe to call from any thread and never block or raise.
    """

    def __init__(
            self,
            root: str | Path,
            *,
            retention_days: int = 5,
            max_queue: int = 4096,
            logger: logging.Logger | None = None,
    ):
        self._root = Path(root)
        self._retention_days = max(0, int(retention_days))
        self._logger = logger
        self._queue: queue.Queue[tuple[str, str, dict[str, Any]] | None] = queue.Queue(maxsize=max(1, max_queue))
        self._thread: threading.Thread | None = None
        self._started = False
        self._lock = threading.Lock()
        self._dropped = 0

    # ── lifecycle ──────────────────────────────────────────────────────

    def start(self) -> None:
        """Create the directory, prune expired files, and start the writer thread."""
        with self._lock:
            if self._started:
                return
            self._root.mkdir(parents=True, exist_ok=True)
            self._prune()
            self._thread = threading.Thread(
                target=self._writer_loop, name="mindflow-log", daemon=True,
            )
            self._started = True
            self._thread.start()

    def close(self) -> None:
        """Flush and stop the writer thread (idempotent)."""
        with self._lock:
            if not self._started:
                return
            self._started = False
            thread, self._thread = self._thread, None
        if thread is None:
            return
        try:
            self._queue.put(timeout=1.0, item=None)
        except queue.Full:
            # The queue is full: clear one slot so the sentinel can land.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        thread.join(timeout=5.0)

    # ── write face (any thread) ────────────────────────────────────────

    def signal(self, signal: Any) -> None:
        self._offer("signals", signal_record(signal))

    def impulse(self, impulse: Any) -> None:
        self._offer("impulses", impulse_record(impulse))

    def _offer(self, stream: str, record: dict[str, Any]) -> None:
        if not self._started:
            return
        day = datetime.datetime.now().strftime("%Y-%m-%d")
        try:
            self._queue.put_nowait((stream, day, record))
        except queue.Full:
            self._dropped += 1

    @property
    def dropped(self) -> int:
        """How many records were dropped because the writer fell behind."""
        return self._dropped

    # ── retention (start only) ─────────────────────────────────────────

    def _prune(self) -> None:
        """Delete files older than the retention window — checked once at start."""
        if self._retention_days <= 0:
            return
        cutoff = datetime.date.today() - datetime.timedelta(days=self._retention_days - 1)
        for path in self._root.iterdir():
            name = path.name
            if not path.is_file() or not name.endswith(".jsonl"):
                continue
            day_text = name.split("_", 1)[0]
            try:
                day = datetime.date.fromisoformat(day_text)
            except ValueError:
                continue
            if day < cutoff:
                try:
                    path.unlink()
                except OSError:
                    self._log_warning("mindflow log: cannot remove expired file %s", path)

    # ── writer thread ──────────────────────────────────────────────────

    def _writer_loop(self) -> None:
        handles: dict[tuple[str, str], Any] = {}
        dirty = False
        try:
            while True:
                first = self._queue.get()
                if first is None:
                    break
                batch = [first]
                # Drain what is already queued — one syscall per burst instead of per record.
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        batch.append(None)
                        break
                    batch.append(item)
                stop = False
                for item in batch:
                    if item is None:
                        stop = True
                        continue
                    stream, day, record = item
                    key = (stream, day)
                    handle = handles.get(key)
                    if handle is None:
                        path = self._root / f"{day}_{stream}.jsonl"
                        handle = path.open("a", encoding="utf-8")
                        handles[key] = handle
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    dirty = True
                if dirty:
                    for handle in handles.values():
                        try:
                            handle.flush()
                        except Exception:  # noqa: BLE001
                            pass
                    dirty = False
                if stop:
                    break
        except Exception:  # noqa: BLE001 — the log thread must not take the runtime down
            self._log_exception("mindflow log writer died")
        finally:
            for handle in handles.values():
                try:
                    handle.close()
                except Exception:  # noqa: BLE001
                    pass

    def _log_warning(self, msg: str, *args: Any) -> None:
        if self._logger is not None:
            self._logger.warning(msg, *args)

    def _log_exception(self, msg: str) -> None:
        if self._logger is not None:
            self._logger.exception(msg)
