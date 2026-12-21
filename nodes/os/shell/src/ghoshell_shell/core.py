"""The shell node's state machine — sessions, approvals, exchanges, signals.

One ``ShellCore`` owns every session; the channel commands and the web surface
are two thin shells over it.  A session is a PTY with an approval gate, an
append-only exchange ledger and a small set of orthogonal flags
(``paused_by``, ``input_owner``).  The human web surface calls the core directly
(approval, human input, secret input, pause/resume, interrupt/kill) so a wedged
model command stream never blocks an emergency stop.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ghoshell_moss.message import Message
from ghoshell_moss.signals import NotifySignalMeta
from ghoshell_moss.core.blueprint.mindflow import Priority

from .pty import PtySession

__all__ = ["ShellCore", "Session", "Exchange"]

_LEVELS = {
    "background": Priority.BACKGROUND,
    "info": Priority.INFO,
    "warning": Priority.WARNING,
}
_LOUDER = {"background": "info", "info": "warning", "warning": "warning"}
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_MAX_SESSIONS = 16
_MAX_READ_TAIL = 200
_PREVIEW_CHARS = 120


@dataclass
class Exchange:
    id: int
    session: str
    source: str  # model | human | system
    input: str
    expect: str = ""
    state: str = "sent"  # sent | waiting | completed | timed_out | interrupted | exited
    created_at: float = field(default_factory=time.time)
    settled_at: float | None = None
    raw_start: int = 0
    raw_end: int = 0
    level: str = "info"

    def frame(self) -> dict[str, Any]:
        return {
            "type": "session.input",
            "session": self.session,
            "exchange": self.id,
            "source": self.source,
            "text": self.input,
            "state": self.state,
            "expect": self.expect,
            "raw_start": self.raw_start,
            "raw_end": self.raw_end,
            "created_at": self.created_at,
            "settled_at": self.settled_at,
        }


@dataclass
class Session:
    name: str
    command: str
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)
    startup: list[str] = field(default_factory=list)
    profile: str = "shell"
    inherit_env: bool = False
    secrets: list[tuple[str, str]] = field(default_factory=list)  # (name, expect)
    state: str = "pending_approval"
    paused_by: str | None = None
    input_owner: str = "model"
    pty: PtySession | None = None
    exchanges: list[Exchange] = field(default_factory=list)
    cursor: int = 0
    selected: str = ""
    exit_code: int | None = None
    note: str = ""
    created_at: float = field(default_factory=time.time)
    edited: bool = False

    def last_exchange(self) -> Exchange | None:
        return self.exchanges[-1] if self.exchanges else None

    def preview(self) -> str:
        if self.pty is None:
            return self.note or self.command
        tail = (self.pty.clean_lines[-1] if self.pty.clean_lines else "") or self.pty.pending_line()
        line = " ".join(tail.split())
        return line[:_PREVIEW_CHARS]

    def unread(self) -> int:
        if self.pty is None:
            return 0
        return max(0, self.pty.clean_count() - self.cursor)


class ShellCore:
    def __init__(
        self,
        *,
        project_home: str | Path,
        runtime_dir: str | Path,
        signaler: Callable | None = None,
        broadcast: Callable | None = None,
        url_getter: Callable[[], str] | None = None,
    ) -> None:
        self.project_home = Path(project_home)
        self.runtime_dir = Path(runtime_dir)
        self.sessions: dict[str, Session] = {}
        self._signaler = signaler
        self.broadcast = broadcast
        self.url_getter = url_getter or (lambda: "")
        self._next_exchange = 1
        self._focus: str = ""
        self._selected_name: str = ""
        self._waiting_signaled: set[str] = set()

    # -- signalling / broadcasting ----------------------------------------

    def notify(self, text: str, *, level: str = "info", claim_turn: bool = True) -> None:
        if self._signaler is None:
            return
        pr = _LEVELS.get(level, Priority.INFO)
        sig = NotifySignalMeta(next=claim_turn).to_signal(
            Message.new(tag="shell", name="shell").with_content(text),
            description=text[:120],
            priority=pr,
        )
        self._signaler(sig)

    async def _broadcast(self, frame: dict[str, Any]) -> None:
        if self.broadcast is not None:
            try:
                res = self.broadcast(frame)
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass

    async def _emit_state(self, s: Session) -> None:
        await self._broadcast(self.session_state_frame(s))

    # -- lifecycle ---------------------------------------------------------

    @staticmethod
    def _parse_secrets(raw: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for line in (raw or "").splitlines():
            line = line.strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError("secrets lines must be name=expect")
            name, expect = line.split("=", 1)
            name, expect = name.strip(), expect.strip()
            if not name or not expect:
                raise ValueError("secret name and expect are required")
            out.append((name, expect))
        return out

    async def open_request(
        self,
        name: str,
        command: str,
        *,
        cwd: str = "",
        env: str = "",
        startup: str = "",
        profile: str = "shell",
        secrets: str = "",
        inherit_env: bool = False,
    ) -> str:
        if not _NAME_RE.match(name):
            raise ValueError("session name must match [A-Za-z0-9_-]{1,32}")
        if name in self.sessions:
            raise ValueError(f"session {name!r} already exists")
        if len(self.sessions) >= _MAX_SESSIONS:
            raise ValueError(f"session limit {_MAX_SESSIONS} reached — close one first")
        if not command.strip():
            raise ValueError("command is required")
        try:
            parsed_secrets = self._parse_secrets(secrets)
        except ValueError as e:
            raise ValueError(str(e)) from None
        env_map: dict[str, str] = {}
        for line in (env or "").splitlines():
            line = line.strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError("env lines must be KEY=VALUE")
            k, v = line.split("=", 1)
            env_map[k.strip()] = v.strip()
        s = Session(
            name=name,
            command=command,
            cwd=cwd or str(self.project_home),
            env=env_map,
            startup=[ln for ln in (startup or "").splitlines() if ln.strip()],
            profile=profile or "shell",
            inherit_env=bool(inherit_env),
            secrets=parsed_secrets,
        )
        self.sessions[name] = s
        await self._emit_state(s)
        await self._broadcast({"type": "approval.pending", "approval": self.approval_payload(s)})
        return f"[shell] session '{name}' pending approval — a human must accept on the web surface"

    def approval_payload(self, s: Session) -> dict[str, Any]:
        return {
            "name": s.name,
            "command": s.command,
            "cwd": s.cwd,
            "env": "\n".join(f"{k}={v}" for k, v in s.env.items()),
            "startup": "\n".join(s.startup),
            "profile": s.profile,
            "inherit_env": s.inherit_env,
            "secrets": [{"name": n, "expect": e} for n, e in s.secrets],
        }

    async def approve(
        self,
        name: str,
        *,
        accept: bool,
        command: str | None = None,
        cwd: str | None = None,
        env: str | None = None,
        startup: str | None = None,
        inherit_env: bool | None = None,
        secrets: list[dict[str, Any]] | None = None,
        note: str = "",
    ) -> str:
        s = self.sessions.get(name)
        if s is None:
            return f"[shell] no session {name!r}"
        if s.state != "pending_approval":
            return f"[shell] session {name!r} is not pending approval (state={s.state})"
        edited = False
        if command is not None and command != s.command:
            s.command, edited = command, True
        if cwd is not None and cwd != s.cwd:
            s.cwd, edited = cwd, True
        if env is not None:
            env_map: dict[str, str] = {}
            for line in env.splitlines():
                if "=" in line.strip():
                    k, v = line.split("=", 1)
                    env_map[k.strip()] = v.strip()
            if env_map != s.env:
                s.env, edited = env_map, True
        if startup is not None:
            st = [ln for ln in startup.splitlines() if ln.strip()]
            if st != s.startup:
                s.startup, edited = st, True
        if inherit_env is not None and inherit_env != s.inherit_env:
            s.inherit_env, edited = bool(inherit_env), True
        if secrets is not None:
            new_list: list[tuple[str, str]] = []
            for item in secrets:
                if not isinstance(item, dict):
                    continue
                n = str(item.get("name") or "").strip()
                e = str(item.get("expect") or "").strip()
                if n and e:
                    new_list.append((n, e))
            if new_list != s.secrets:
                s.secrets, edited = new_list, True
        s.edited = edited
        if not accept:
            s.note = note
            s.state = "closed"
            await self._emit_state(s)
            self.notify(
                f"[shell] session '{name}' was denied by the human" + (f": {note}" if note else ""),
                level="warning",
            )
            await self._broadcast({"type": "approval.resolved", "name": name, "accept": False, "note": note})
            return f"[shell] session {name!r} denied"

        # accept → start the PTY
        try:
            spool = self.runtime_dir / "sessions" / name / "raw.log"
            s.state = "starting"
            await self._emit_state(s)
            loop = asyncio.get_running_loop()

            def on_prompt(n=name):
                try:
                    loop.call_soon_threadsafe(lambda: asyncio.create_task(self._on_prompt(n)))
                except Exception:
                    pass

            def on_secret(tail, n=name):
                try:
                    loop.call_soon_threadsafe(lambda: asyncio.create_task(self._on_secret_prompt(n, tail)))
                except Exception:
                    pass

            def on_exit(code, n=name):
                try:
                    loop.call_soon_threadsafe(lambda: asyncio.create_task(self._on_exit(n, code)))
                except Exception:
                    pass

            def on_output(chunk, n=name):
                try:
                    loop.call_soon_threadsafe(lambda: asyncio.create_task(self._on_output(n, chunk)))
                except Exception:
                    pass

            def on_ready(n=name):
                try:
                    loop.call_soon_threadsafe(lambda: asyncio.create_task(self._on_ready(n)))
                except Exception:
                    pass

            pty = PtySession(
                name, s.command, cwd=s.cwd, env=s.env, startup=s.startup,
                profile=s.profile, spool_path=spool,
                on_output=on_output, on_prompt=on_prompt,
                on_secret_prompt=on_secret, on_exit=on_exit, on_ready=on_ready,
            )
            pty.set_inherit_env(s.inherit_env)
            s.pty = pty
            pty.start()
            # Stay "starting" until the first prompt lands (or the PTY fallback
            # fires); input sent meanwhile is queued inside the PTY, not lost.
            self._audit(s, {"kind": "accepted", "command": s.command, "cwd": s.cwd, "edited": edited})
            await self._emit_state(s)
            await self._broadcast({"type": "approval.resolved", "name": name, "accept": True, "edited": edited})
            self.notify(
                f"[shell] session '{name}' accepted — starting"
                + (f" (human edited the spec)" if edited else "")
            )
            return f"[shell] session {name!r} started"
        except Exception as e:
            s.state = "failed"
            s.note = str(e)
            await self._emit_state(s)
            self.notify(f"[shell] session '{name}' failed to start: {e}", level="warning")
            return f"[shell] session {name!r} failed: {e}"

    # -- callbacks from PTY ------------------------------------------------

    async def _on_output(self, name: str, chunk: str) -> None:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return
        start, text = s.pty.snapshot_raw()
        # broadcast a tail window to the page
        tail = text[-8000:]
        await self._broadcast({
            "type": "session.output",
            "session": name,
            "offset": start + len(text),
            "window_start": start + len(text) - len(tail),
            "raw": tail,
        })

    async def _on_ready(self, name: str) -> None:
        """The PTY has printed its first prompt (or timed out): the session is usable."""
        s = self.sessions.get(name)
        if s is None or s.state != "starting":
            return
        s.state = "ready"
        await self._emit_state(s)
        self.notify(f"[shell] session '{name}' ready")

    async def _on_prompt(self, name: str) -> None:
        s = self.sessions.get(name)
        if s is None:
            return
        if s.state == "starting":
            await self._on_ready(name)
            return
        # settle every waiting exchange in flight
        settled = [ex for ex in s.exchanges if ex.state in ("sent", "waiting")]
        for ex in settled:
            ex.state = "completed"
            ex.settled_at = time.time()
            ex.raw_end = s.pty.raw_offset() if s.pty is not None else 0
            await self._broadcast(ex.frame())
        if settled and s.state not in ("closed", "exited", "failed"):
            s.state = "ready"
            await self._emit_state(s)
            unread = s.unread()
            self._emit_waiting(name, unread, level=(settled[-1].level if settled else "info"))

    async def _on_secret_prompt(self, name: str, tail: str) -> None:
        s = self.sessions.get(name)
        if s is None:
            return
        # bound secret? inject it (no signal)
        for sname, expect in s.secrets:
            if expect and (expect.lower() in tail.lower() or re.search(expect, tail, re.I)):
                value = self._secret_value(name, sname)
                if value:
                    s.pty.write_secret(value)
                    self._audit(s, {"kind": "secret.injected", "name": sname})
                    return
        s.state = "waiting_secret"
        await self._emit_state(s)
        self.notify(
            f"[shell] session '{name}' needs a secret (password prompt) — human input required on the web surface"
        )

    async def _on_exit(self, name: str, code: int | None) -> None:
        s = self.sessions.get(name)
        if s is None:
            return
        s.exit_code = code
        if s.state not in ("closed", "failed"):
            s.state = "exited"
        for ex in s.exchanges:
            if ex.state in ("sent", "waiting"):
                ex.state = "exited"
                ex.raw_end = s.pty.raw_offset() if s.pty is not None else 0
                await self._broadcast(ex.frame())
        await self._emit_state(s)
        level = "info" if code in (0, None) else "warning"
        self.notify(f"[shell] session '{name}' exited (code={code})", level=level)

    def _emit_waiting(self, name: str, unread: int, *, level: str = "info") -> None:
        """One signal per waiting epoch (send/expect starts a new epoch)."""
        key = f"{name}:{len(self.sessions[name].exchanges) if name in self.sessions else 0}"
        if key in self._waiting_signaled:
            return
        self._waiting_signaled.add(key)
        s = self.sessions.get(name)
        if s is None:
            return
        self.notify(
            f"[shell] session {name} waiting for input — {unread} lines unread (read({name}?)) "
            f"— tail: {s.preview()!r}",
            level=level,
        )

    # -- secrets -----------------------------------------------------------

    _secrets_runtime: dict[tuple[str, str], str] = {}

    def _secret_value(self, name: str, sname: str) -> str:
        return self._secrets_runtime.get((name, sname), "")

    async def secret_input(self, name: str, value: str, secret_name: str = "", remember: bool = True) -> str:
        s = self.sessions.get(name)
        if s is None:
            return f"[shell] no session {name!r}"
        if s.state in ("closed", "exited", "failed"):
            return f"[shell] session {name!r} is not live"
        if not value:
            return "[shell] empty secret"
        sname = secret_name or f"secret{len(s.secrets) + 1}"
        if remember and all(n != sname for n, _ in s.secrets):
            s.secrets.append((sname, sname))
        self._secrets_runtime[(name, sname)] = value
        if s.pty is not None:
            s.pty.write_secret(value)
        self._audit(s, {"kind": "secret.injected", "name": sname})
        if s.state == "waiting_secret":
            s.state = "ready"
            await self._emit_state(s)
        return f"[shell] secret injected into session {name!r}"

    # -- input -------------------------------------------------------------

    async def send(
        self,
        name: str,
        text: str,
        *,
        source: str = "model",
        expect: str = "",
        timeout: float = 0,
        level: str = "info",
    ) -> str:
        s = self.sessions.get(name)
        if s is None:
            return f"[shell] no session {name!r}"
        if s.state == "pending_approval":
            return f"[shell] session {name!r} is pending approval — wait for approval"
        if s.state in ("closed", "exited", "failed"):
            return f"[shell] session {name!r} is {s.state} — cannot send"
        if s.paused_by:
            return f"[shell] session {name!r} is paused by {s.paused_by} — input is locked"
        if source == "model" and s.input_owner == "human":
            return f"[shell] human owns the input of {name!r}; use take_back({name!r})"
        if s.pty is None:
            return f"[shell] session {name!r} has no PTY"
        ex = Exchange(
            id=self._next_exchange, session=name, source=source, input=text,
            expect=expect, state="waiting" if expect else "sent", level=level,
            raw_start=s.pty.raw_offset(),
        )
        self._next_exchange += 1
        s.exchanges.append(ex)
        self._waiting_signaled.discard(f"{name}:{len(s.exchanges) - 1}")
        s.pty.sendline(text)
        if s.state != "starting":
            s.state = "waiting" if expect else "running"
        self._audit(s, {"kind": "input", "source": source, "text": s.pty.redactor.scrub(text)})
        await self._emit_state(s)
        frame = ex.frame()
        frame["text"] = s.pty.redactor.scrub(text) if source != "secret" else "***"
        await self._broadcast(frame)
        if timeout and timeout > 0:
            asyncio.create_task(self._exchange_timeout(name, ex.id, timeout))
        return f"[shell] sent to {name!r} (exchange #{ex.id})"

    async def _exchange_timeout(self, name: str, ex_id: int, timeout: float) -> None:
        await asyncio.sleep(timeout)
        s = self.sessions.get(name)
        if s is None:
            return
        for ex in s.exchanges:
            if ex.id == ex_id and ex.state in ("sent", "waiting"):
                ex.state = "timed_out"
                self.notify(f"[shell] session '{name}' exchange #{ex_id} timed out after {timeout}s")
                return

    async def human_input(self, name: str, text: str) -> str:
        s = self.sessions.get(name)
        if s is None:
            return f"[shell] no session {name!r}"
        if s.input_owner != "human":
            # humans may always type — co-write: treat it as human-sourced exchange
            pass
        res = await self.send(name, text, source="human")
        return res

    async def key(self, name: str, char: str) -> str:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return f"[shell] no session {name!r}"
        if s.paused_by:
            return f"[shell] session {name!r} is paused — input is locked"
        s.pty.sendcontrol(char[:1])
        return f"[shell] sent control {char!r} to {name!r}"

    async def pause(self, name: str, by: str) -> str:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return f"[shell] no session {name!r}"
        s.paused_by = "human" if (by == "human" or s.paused_by == "human") else "model"
        s.pty.pause()
        await self._emit_state(s)
        return f"[shell] session {name!r} paused by {s.paused_by}"

    async def resume(self, name: str, by: str) -> str:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return f"[shell] no session {name!r}"
        if s.paused_by is None:
            return f"[shell] session {name!r} is not paused"
        if s.paused_by == "human" and by != "human":
            return f"[shell] session {name!r} was paused by the human — the model cannot resume it"
        s.paused_by = None
        s.pty.resume()
        await self._emit_state(s)
        return f"[shell] session {name!r} resumed"

    async def hand_over(self, name: str) -> str:
        s = self.sessions.get(name)
        if s is None:
            return f"[shell] no session {name!r}"
        s.input_owner = "human"
        await self._emit_state(s)
        return f"[shell] input of {name!r} handed to the human"

    async def take_back(self, name: str) -> str:
        s = self.sessions.get(name)
        if s is None:
            return f"[shell] no session {name!r}"
        s.input_owner = "model"
        await self._emit_state(s)
        return f"[shell] input of {name!r} back to the model"

    async def interrupt(self, name: str) -> str:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return f"[shell] no session {name!r}"
        s.pty.interrupt()
        for ex in s.exchanges:
            if ex.state in ("sent", "waiting"):
                ex.state = "interrupted"
                ex.settled_at = time.time()
                ex.raw_end = s.pty.raw_offset() if s.pty is not None else 0
                await self._broadcast(ex.frame())
        return f"[shell] interrupted {name!r}"

    async def kill(self, name: str) -> str:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return f"[shell] no session {name!r}"
        s.pty.kill()
        s.state = "closed"
        self._audit(s, {"kind": "killed"})
        await self._emit_state(s)
        self.notify(f"[shell] session '{name}' closed by human kill")
        return f"[shell] killed {name!r}"

    async def close(self, name: str) -> str:
        s = self.sessions.get(name)
        if s is None:
            return f"[shell] no session {name!r}"
        if s.pty is not None:
            s.pty.close()
        s.state = "closed"
        self._audit(s, {"kind": "closed"})
        await self._emit_state(s)
        return f"[shell] closed {name!r}"

    async def stop_all(self) -> str:
        for name in list(self.sessions):
            if self.sessions[name].state not in ("closed", "exited", "failed"):
                await self.close(name)
        return "[shell] all sessions stopped"

    # -- reads -------------------------------------------------------------

    def _get(self, name: str) -> Session | None:
        return self.sessions.get(name)

    async def focus(self, name: str) -> str:
        if name not in self.sessions:
            return f"[shell] no session {name!r}"
        self._focus = name
        await self._broadcast({"type": "focus", "session": name})
        s = self.sessions[name]
        if s.pty is not None:
            start, raw = s.pty.snapshot_raw()
            tail = raw[-8000:]
            await self._broadcast({
                "type": "session.output", "session": name,
                "offset": start + len(raw), "window_start": start + len(raw) - len(tail), "raw": tail,
            })
        return f"[shell] focused {name!r}"

    async def read(self, name: str, exchange: int = 0, offset: int = 0, limit: int = 0) -> str:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return f"[shell] no session {name!r}"
        if exchange:
            ex = next((e for e in s.exchanges if e.id == exchange), None)
            if ex is None:
                return f"[shell] no exchange #{exchange} in {name!r}"
            _, text, truncated = s.pty.raw_since(ex.raw_start)
            body = text[: ex.raw_end - ex.raw_start] if ex.raw_end else text
            return f"[shell] exchange #{exchange} ({ex.source}):\n{body}"
        new_cursor, lines, folded = s.pty.take_clean(s.cursor, limit=0)
        s.cursor = new_cursor
        s.selected = ""
        if not lines:
            return "(no new output)"
        if len(lines) > _MAX_READ_TAIL:
            lines = lines[-_MAX_READ_TAIL:]
            prefix = "(folded: output too long, use export)\n"
        else:
            prefix = ""
        if folded:
            prefix += "(folded: cursor fell behind the window)\n"
        return prefix + "\n".join(lines)

    async def peek(self, name: str, lines: int = 20) -> str:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return f"[shell] no session {name!r}"
        tail = s.pty.clean_lines[-max(1, lines):]
        if s.pty.pending_line():
            tail = tail + [s.pty.pending_line()]
        return "\n".join(tail) if tail else "(no output yet)"

    async def export(self, name: str, path: str = "") -> str:
        s = self.sessions.get(name)
        if s is None or s.pty is None:
            return f"[shell] no session {name!r}"
        out_dir = (self.runtime_dir / "exports").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        if path:
            target = (out_dir / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
            if out_dir not in target.parents and target != out_dir:
                return "[shell] export path must stay inside the node's exports directory"
        else:
            target = out_dir / f"{name}-{int(time.time())}.txt"
        lines = [f"# shell session {name}", f"# command: {s.command}", ""]
        for ex in s.exchanges:
            lines.append(f"## exchange #{ex.id} [{ex.source}] {ex.state}")
            lines.append(f"input: {ex.input}")
            lines.append("")
        _, raw = s.pty.snapshot_raw()
        lines.append("## raw output")
        lines.append(raw)
        target.write_text("\n".join(lines), encoding="utf-8")
        return str(target)

    async def select(self, name: str, text: str) -> str:
        s = self.sessions.get(name)
        if s is None:
            return "[shell] no session"
        s.selected = text or ""
        self._selected_name = name if text else ""
        await self._broadcast({"type": "selected", "session": name, "text": s.selected[:200]})
        return "[shell] selected noted"

    # -- audit -------------------------------------------------------------

    def _audit(self, s: Session, record: dict[str, Any]) -> None:
        try:
            import json
            p = self.runtime_dir / "sessions" / s.name / "audit.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            rec = {"ts": time.time(), **record}
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # -- projections -------------------------------------------------------

    def sessions_text(self) -> str:
        if not self.sessions:
            return "(no sessions — open(name, command) to start one)"
        rows = []
        for s in self.sessions.values():
            paused = f" paused:{s.paused_by}" if s.paused_by else ""
            rows.append(
                f"- {s.name}: {s.state} | unread {s.unread()} | input {s.input_owner}{paused}"
                + (f" | exit {s.exit_code}" if s.exit_code is not None else "")
            )
        return "\n".join(rows)

    def session_state_frame(self, s: Session) -> dict[str, Any]:
        return {
            "type": "session.state",
            "name": s.name,
            "session": s.name,
            "state": s.state,
            "paused_by": s.paused_by,
            "input_owner": s.input_owner,
            "unread": s.unread(),
            "exit_code": s.exit_code,
            "preview": s.preview(),
            "edited": s.edited,
        }

    def named_notices(self) -> dict[str, str]:
        counts: dict[str, int] = {}
        for s in self.sessions.values():
            counts[s.state] = counts.get(s.state, 0) + 1
        paused = sum(1 for s in self.sessions.values() if s.paused_by)
        order = ["pending_approval", "starting", "ready", "running", "waiting", "waiting_secret", "exited", "failed", "closed"]
        parts = [f"{k}: {counts.get(k, 0)}" for k in order]
        out = {"shell": f"sessions: {len(self.sessions)}" + (" | " + " | ".join(parts) if self.sessions else "") + (f" | paused: {paused}" if paused else "")}
        url = self.url_getter()
        if url:
            out["url"] = url
        for s in self.sessions.values():
            flags = []
            if s.paused_by:
                flags.append(f"paused: {s.paused_by}")
            if s.state == "waiting_secret":
                flags.append("waiting secret")
            out[f"session_{s.name}"] = (
                f"state: {s.state} | unread: {s.unread()} lines | input: {s.input_owner}"
                + (" | " + " | ".join(flags) if flags else "")
                + (f" | {s.preview()}" if s.preview() else "")
            )
        selected = None
        if self._selected_name and self._selected_name in self.sessions:
            selected = self.sessions[self._selected_name]
        if selected is not None and selected.selected:
            snippet = " ".join(selected.selected.split())[:120]
            out["selected"] = (
                f"{selected.name} — selected text ({len(selected.selected)} chars): {snippet}"
            )
        return out

    def snapshot(self) -> dict[str, Any]:
        sessions = []
        for s in self.sessions.values():
            raw_start, raw = (s.pty.snapshot_raw() if s.pty is not None else (0, ""))
            tail = raw[-20000:]
            sessions.append({
                **self.session_state_frame(s),
                "command": s.command,
                "cwd": s.cwd,
                "profile": s.profile,
                "raw_start": raw_start + len(raw) - len(tail),
                "raw": tail,
                "exchanges": [
                    {
                        "id": ex.id, "exchange": ex.id, "source": ex.source, "input": ex.input,
                        "text": ex.input, "state": ex.state, "expect": ex.expect,
                        "raw_start": ex.raw_start, "raw_end": ex.raw_end,
                        "created_at": ex.created_at, "settled_at": ex.settled_at,
                    }
                    for ex in s.exchanges[-50:]
                ],
                "selected": s.selected[:200],
            })
        pending = [self.approval_payload(s) for s in self.sessions.values() if s.state == "pending_approval"]
        return {
            "type": "snapshot",
            "sessions": sessions,
            "focus": self._focus,
            "approvals": pending,
            "url": self.url_getter(),
        }
