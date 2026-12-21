"""PTY runtime for the os/shell node — one PTY session, zero MOSS dependencies.

A persistent interactive process (usually bash) is spawned with ``pexpect``.  A
reader thread drains the master fd continuously so the kernel buffer never
blocks — output is an append-only, redacted raw buffer with absolute offsets,
plus a cleaned line stream for the model.  The channel state machine builds on
top of this; this module knows nothing about channels, approvals or notices.

Design notes worth keeping:

- **Redaction is at ingestion.**  Secret values are never written to the raw
  buffer, the spool file or the clean line stream.  The redactor carries the
  tail of the previous chunk so a secret split across two reads is still found.
- **Two coordinate systems.**  The human page reads raw offsets (chars in the
  redacted raw stream); the model reads clean lines (ANSI stripped).  The two
  never share a cursor.
- **Prompt is an observation.**  For a self-spawned bash/zsh the prompt is a
  known marker (``__MOSS_EOP__``) injected through ``PS1``.  For other commands
  the generic profile matches a trailing shell prompt regex.
- **Pause is a real freeze.**  SIGSTOP/SIGCONT go to the foreground process
  group of the pty, not just to an input lock.
"""

from __future__ import annotations

import codecs
import os
import re
import shlex
import signal
import threading
import time
from pathlib import Path
from typing import Callable

import pexpect

__all__ = ["PtySession", "Redactor", "strip_ansi", "PROMPT_MARKER"]

PROMPT_MARKER = "__MOSS_EOP__"

_ANSI_RE = re.compile(
    r"\x1b\[[0-9;?]*[a-zA-Z]"          # CSI (incl. DEC private modes)
    r"|\x1b[>=]"                        # two-char escapes
    r"|\x1b\][^\x07\x1b]*(\x07|\x1b\\)"  # OSC
)
_BACKSPACE_RE = re.compile(r".[\b]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_GENERIC_PROMPT_RE = re.compile(r"(?:^|\n)[^\n]{0,80}[#$>]\s*$")
_SECRET_PROMPT_RE = re.compile(
    r"(?im)(?:\[\s*sudo\s*\]\s*)?(?:password|passphrase|密码)\s*(?:for [^:\n]+)?\s*[:：]\s*$"
)
_MARKER_RE = re.compile(re.escape(PROMPT_MARKER) + r"\s?")


def strip_ansi(text: str) -> str:
    """Remove ANSI sequences, backspace edits and low control chars from a chunk."""
    text = _ANSI_RE.sub("", text)
    text = _BACKSPACE_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


class Redactor:
    """Replace every known secret value with ``***``, including across chunks.

    ``feed`` returns text safe to write downstream; a suffix that could be the
    beginning of a secret is held in the carry until the next chunk resolves it.
    """

    MASK = "***"

    def __init__(self) -> None:
        self._values: list[str] = []
        self._carry = ""

    def add(self, value: str) -> None:
        if value and value not in self._values:
            self._values.append(value)
            self._values.sort(key=len, reverse=True)

    def clear(self) -> None:
        self._values.clear()
        self._carry = ""

    def scrub(self, text: str) -> str:
        for v in self._values:
            if v and v in text:
                text = text.replace(v, self.MASK)
        return text

    def feed(self, text: str) -> str:
        if not text:
            return ""
        buf = self._carry + text
        self._carry = ""
        if not self._values:
            return buf
        for v in self._values:
            buf = buf.replace(v, self.MASK)
        # Hold back a tail that may be the prefix of a secret split over the next chunk.
        max_len = max(len(v) for v in self._values)
        keep = 0
        for n in range(1, min(max_len, len(buf))):
            tail = buf[-n:]
            if any(v.startswith(tail) for v in self._values):
                keep = n
        if keep:
            self._carry = buf[-keep:]
            buf = buf[:-keep]
        return buf

    def flush(self) -> str:
        out, self._carry = self._carry, ""
        return out


class PtySession:
    """One live PTY process with a reader thread and append-only buffers."""

    def __init__(
        self,
        name: str,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        startup: list[str] | None = None,
        profile: str = "shell",
        spool_path: str | Path | None = None,
        window_chars: int = 2 * 1024 * 1024,
        on_output: Callable[[str], None] | None = None,
        on_prompt: Callable[[], None] | None = None,
        on_secret_prompt: Callable[[str], None] | None = None,
        on_exit: Callable[[int | None], None] | None = None,
        on_ready: Callable[[], None] | None = None,
        ready_timeout: float | None = None,
    ) -> None:
        self.name = name
        self.command = command
        self.cwd = cwd or os.getcwd()
        self.profile = profile
        self._extra_env = dict(env or {})
        self._startup = list(startup or [])
        self._window_chars = max(4096, int(window_chars))
        self._on_output = on_output
        self._on_prompt = on_prompt
        self._on_secret_prompt = on_secret_prompt
        self._on_exit = on_exit
        self._on_ready = on_ready
        # Prompt is an observation: input sent before the first prompt is queued
        # until the prompt is seen (or the fallback timeout for non-shell programs).
        self._ready = threading.Event()
        self._input_queue: list[tuple[str, str]] = []
        if ready_timeout is None:
            ready_timeout = 10.0 if profile == "ssh" else (4.0 if profile == "shell" else 0.0)
        self._ready_timeout = float(ready_timeout)
        self._spool_path = Path(spool_path) if spool_path else None

        self.redactor = Redactor()
        self._child: pexpect.spawn | None = None
        self._reader: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        # Raw stream (append-only, redacted) with absolute char offset.
        self._raw = ""
        self.raw_start = 0
        self._raw_pending = ""
        # Clean line stream (ANSI stripped) for the model.
        self.clean_lines: list[str] = []
        self._clean_pending = ""
        self._prompt_expected_marker = profile == "shell"
        self._last_prompt_at = 0.0
        self._secret_prompt_active = False
        self.exit_code: int | None = None
        self.alive = False

    # -- lifecycle ---------------------------------------------------------

    def _spawn_env(self) -> dict[str, str]:
        env = dict(self._extra_env)
        if self._prompt_expected_marker:
            env.setdefault("PS1", f"{PROMPT_MARKER} ")
            env.setdefault("TERM", "xterm-256color")
        return env

    def start(self) -> None:
        args = shlex.split(self.command)
        if not args:
            raise ValueError("empty command")
        # For a self-spawned bash/zsh, skip user rc files and inject the prompt marker.
        if self.profile == "shell" and args[0].rsplit("/", 1)[-1] in ("bash", "zsh", "sh") and len(args) == 1:
            if args[0].rsplit("/", 1)[-1] == "bash":
                args = ["bash", "--norc", "--noprofile"]
            else:
                args = [args[0], "-f"]
        env = {**os.environ, **self._spawn_env()}
        # A whitelist is passed in _extra_env by the channel; merge over the base env
        # only when caller asked (inherit_env), otherwise keep only essential keys.
        if self._whitelist_mode:
            keep = ("PATH", "HOME", "USER", "SHELL", "TERM", "LANG", "TMPDIR")
            env = {k: os.environ[k] for k in keep if k in os.environ}
            env.update(self._extra_env)
            if self._prompt_expected_marker:
                env.setdefault("PS1", f"{PROMPT_MARKER} ")
                env.setdefault("TERM", "xterm-256color")
        self._child = pexpect.spawn(
            args[0], args=args[1:], cwd=self.cwd, env=env, encoding=None,
            dimensions=(24, 160), timeout=0.2,
        )
        self.alive = self._child.isalive()
        self._reader = threading.Thread(target=self._read_loop, name=f"pty-{self.name}", daemon=True)
        self._reader.start()
        if self._ready_timeout <= 0:
            self._mark_ready()
        else:
            threading.Thread(target=self._ready_fallback, name=f"pty-ready-{self.name}", daemon=True).start()
        for line in self._startup:
            self.sendline(line)

    _whitelist_mode = True

    def set_inherit_env(self, inherit: bool) -> None:
        self._whitelist_mode = not inherit

    def is_alive(self) -> bool:
        return self._child is not None and self._child.isalive()

    @property
    def is_ready(self) -> bool:
        return self._ready.is_set()

    def _ready_fallback(self) -> None:
        if not self._ready.wait(self._ready_timeout):
            self._mark_ready()

    def _mark_ready(self) -> None:
        """First prompt (or the timeout) makes the PTY ready; flush queued input."""
        with self._lock:
            if self._ready.is_set():
                return
            self._ready.set()
            pending, self._input_queue = self._input_queue, []
        if self._on_ready is not None:
            try:
                self._on_ready()
            except Exception:
                pass
        for kind, payload in pending:
            try:
                self._raw_send(kind, payload)
            except Exception:
                pass

    def _raw_send(self, kind: str, payload: str) -> None:
        child = self._child
        if child is None:
            raise RuntimeError("session is not started")
        if kind == "line":
            child.sendline(payload)
        elif kind == "text":
            child.send(payload)
        elif kind == "control":
            child.sendcontrol(payload)
        else:
            child.sendline(payload)

    def close(self, *, force: bool = False) -> None:
        self._stop.set()
        if self._child is not None:
            try:
                if force:
                    self._signal_group(signal.SIGKILL)
                else:
                    self._signal_group(signal.SIGHUP)
            except Exception:
                pass
            try:
                self._child.close(force=force)
            except Exception:
                pass

    # -- signals -----------------------------------------------------------

    def _foreground_pgrp(self) -> int | None:
        child = self._child
        if child is None:
            return None
        try:
            return os.tcgetpgrp(child.fileno())
        except Exception:
            try:
                return os.getpgid(child.pid)
            except Exception:
                return None

    def _signal_group(self, sig: int) -> None:
        pgrp = self._foreground_pgrp()
        if pgrp is not None:
            try:
                os.killpg(pgrp, sig)
                return
            except Exception:
                pass
        if self._child is not None:
            try:
                os.kill(self._child.pid, sig)
            except Exception:
                pass

    def interrupt(self) -> None:
        if self._paused:
            self.resume()
        self._signal_group(signal.SIGINT)

    def kill(self) -> None:
        self._signal_group(signal.SIGKILL)

    def pause(self) -> None:
        if not self._paused:
            self._signal_group(signal.SIGSTOP)
            self._paused = True

    def resume(self) -> None:
        if self._paused:
            self._signal_group(signal.SIGCONT)
            self._paused = False

    _paused = False

    # -- input -------------------------------------------------------------

    def _enqueue_or_send(self, kind: str, payload: str) -> None:
        if self._child is None:
            raise RuntimeError("session is not started")
        with self._lock:
            if not self._ready.is_set():
                self._input_queue.append((kind, payload))
                return
        self._raw_send(kind, payload)

    def send(self, text: str) -> None:
        self._enqueue_or_send("text", text)

    def sendline(self, text: str) -> None:
        self._enqueue_or_send("line", text)

    def sendcontrol(self, char: str) -> None:
        self._enqueue_or_send("control", char)

    def write_secret(self, value: str) -> None:
        """Inject a secret value into the PTY (never stored anywhere)."""
        self.redactor.add(value)
        self._enqueue_or_send("secret", value)

    # -- reader ------------------------------------------------------------

    def _read_loop(self) -> None:
        assert self._child is not None
        while not self._stop.is_set():
            try:
                data = self._child.read_nonblocking(size=4096, timeout=0.2)
            except pexpect.TIMEOUT:
                if not self._child.isalive():
                    break
                continue
            except (pexpect.EOF, OSError):
                break
            if not data:
                continue
            text = self._decoder.decode(data, final=False)
            if not text:
                continue
            self._ingest(text)
        # finalize
        try:
            tail = self._decoder.decode(b"", final=True)
            if tail:
                self._ingest(tail)
        except Exception:
            pass
        self.alive = False
        self.exit_code = self._child.exitstatus if self._child.exitstatus is not None else self._child.signalstatus
        if self._on_exit:
            try:
                self._on_exit(self.exit_code)
            except Exception:
                pass

    def _ingest(self, text: str) -> None:
        with self._lock:
            safe = self.redactor.feed(text)
            if safe:
                # The EOP marker is a prompt signal, not output: strip it from the
                # raw stream too, holding back a tail that could be a split marker.
                buf = self._raw_pending + safe
                hold = 0
                for n in range(min(len(PROMPT_MARKER) - 1, len(buf)), 0, -1):
                    if PROMPT_MARKER.startswith(buf[-n:]):
                        hold = n
                        break
                self._raw_pending = buf[-hold:] if hold else ""
                emit = _MARKER_RE.sub("", buf[:-hold] if hold else buf)
                if emit:
                    self._append_raw(emit)
            # Clean lines are derived from the *redacted* stream so a secret never
            # reaches the model projection either.
            cleaned = strip_ansi(safe)
            self._append_clean(cleaned)
            # Detection runs on the marker-bearing text: the EOP marker IS the prompt.
            self._detect(cleaned)
        if safe and self._on_output:
            try:
                self._on_output(safe)
            except Exception:
                pass

    def _append_raw(self, text: str) -> None:
        self._raw += text
        if len(self._raw) > self._window_chars:
            cut = len(self._raw) - self._window_chars
            self._raw = self._raw[cut:]
            self.raw_start += cut
        if self._spool_path is not None:
            try:
                self._spool_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self._spool_path, "a", encoding="utf-8") as f:
                    f.write(text)
            except OSError:
                pass

    def _append_clean(self, cleaned: str) -> None:
        if not cleaned:
            return
        # Strip the EOP marker on the accumulated buffer so a marker split across
        # two reads is still removed from the model-facing clean lines.
        buf = _MARKER_RE.sub("", self._clean_pending + cleaned)
        parts = buf.split("\n")
        self._clean_pending = parts[-1]
        for line in parts[:-1]:
            self.clean_lines.append(line.rstrip("\r"))
        # cap the in-memory clean line list to the same order as the raw window
        if len(self.clean_lines) > 20000:
            drop = len(self.clean_lines) - 20000
            self.clean_lines = self.clean_lines[drop:]

    def _detect(self, cleaned: str) -> None:
        now = time.monotonic()
        # 1) explicit marker (self-spawned shell)
        if self._prompt_expected_marker and PROMPT_MARKER in cleaned:
            self._last_prompt_at = now
            self._secret_prompt_active = False
            if self._on_prompt:
                self._on_prompt()
            self._mark_ready()
            return
        # 2) generic prompt regex
        if self.profile in ("shell", "ssh") and _GENERIC_PROMPT_RE.search(self._clean_pending):
            if now - self._last_prompt_at > 0.5:
                self._last_prompt_at = now
                self._secret_prompt_active = False
                if self._on_prompt:
                    self._on_prompt()
                self._mark_ready()
            return
        # 3) secret prompt (password / passphrase / sudo)
        if _SECRET_PROMPT_RE.search(self._clean_pending) and not self._secret_prompt_active:
            self._secret_prompt_active = True
            if self._on_secret_prompt:
                self._on_secret_prompt(self._clean_pending[-200:])

    # -- reads -------------------------------------------------------------

    def raw_since(self, offset: int) -> tuple[int, str, bool]:
        """Return (start, text, truncated) for raw chars after ``offset``."""
        with self._lock:
            if offset < self.raw_start:
                return self.raw_start, self._raw, True
            start = max(offset - self.raw_start, 0)
            return offset, self._raw[start:], False

    def raw_offset(self) -> int:
        return self.raw_start + len(self._raw)

    def snapshot_raw(self) -> tuple[int, str]:
        with self._lock:
            return self.raw_start, self._raw

    def take_clean(self, cursor: int, limit: int = 0) -> tuple[int, list[str], bool]:
        """Clean lines after ``cursor`` (1-based count of lines consumed)."""
        with self._lock:
            lines = self.clean_lines
            start = max(0, cursor)
            if start > len(lines):
                return len(lines), [], True
            out = lines[start:]
            if limit > 0 and len(out) > limit:
                out = out[-limit:]
            return len(lines), out, False

    def clean_count(self) -> int:
        return len(self.clean_lines)

    def pending_line(self) -> str:
        return self._clean_pending
