"""The model-facing channel for the os/shell node.

Thin commands over :class:`ShellCore`.  The human boundary (approval, secret
input, pause/kill) lives on the web surface and calls the core directly; nothing
here can approve a session on the model's behalf.
"""

from __future__ import annotations

import asyncio
from typing import Callable

from ghoshell_moss.core.blueprint.channel_builder import CommandUtil, new_channel
from ghoshell_moss.core.concepts.channel import Channel

from .core import ShellCore

__all__ = ["build_shell_channel"]

_INSTRUCTION = """\
## Shell (os/shell) — persistent PTY sessions

One node, several named PTY sessions (bash/zsh/ssh/REPL).  Unlike `terminal`
(one-shot commands with per-command cards), a shell session keeps its
environment (cwd, venv, env vars) across commands and lets you watch a running
process's output.

**Opening a session needs a human.**  `open(...)` only files a request; the
human accepts/edits/denies the approval card on the shell web surface.  After
that they only watch, pause or emergency-stop; you drive the session.

**Signal discipline.**  A signal arrives only when a session waits for input
(after an exchange), needs a secret (`waiting_secret`), exits/fails, or an
approval decides.  Ordinary output only bumps the unread count in the session's
named notice — call `peek(name)` for the current screen or `read(name)` to pull
and advance your cursor.  `send` does not time out by default; pass `expect`
or use `wait` for an explicit interaction point.

**Input is shared.**  You and the human write the same terminal stream; your
`send` and the human's input both land in the exchange ledger.  `hand_over` /
`take_back` move the exclusive input lock.  Only a secret (password) typed by
the human in the secret box never enters your context, logs or signals.

**Pause is a real freeze.**  `pause` SIGSTOPs the local foreground process
group; a pause started by the human cannot be resumed by the model.
"""


def build_shell_channel(
    core: ShellCore,
    *,
    name: str = "shell",
) -> Channel:
    chan = new_channel(
        name=name,
        description=(
            "Persistent PTY sessions as a webview node — approvals, shared input ledger, "
            "secret injection, pause/emergency stop, pull-based output."
        ),
    )

    @chan.build.instruction
    def instruction() -> str:
        return _INSTRUCTION

    @chan.build.named_notices
    def notices() -> dict[str, str]:
        return core.named_notices()

    @chan.build.command(name="open", always_observe=False)
    async def open_session(
        name: str,
        command: str,
        cwd: str = "",
        env: str = "",
        startup: str = "",
        profile: str = "shell",
        secrets: str = "",
        inherit_env: bool = False,
    ) -> str:
        """Request a new PTY session; a human must accept it on the web surface.

        ``name`` addresses the session everywhere else.  ``secrets`` is one
        ``name=expect`` per line — only the prompt pattern, never a value.
        """
        try:
            return await core.open_request(
                name, command, cwd=cwd, env=env, startup=startup,
                profile=profile, secrets=secrets, inherit_env=inherit_env,
            )
        except ValueError as e:
            CommandUtil.raise_observe(str(e))

    @chan.build.command(name="sessions", always_observe=True)
    async def sessions() -> str:
        """List the sessions: state, unread lines, input owner, pause flag."""
        return core.sessions_text()

    @chan.build.command(name="focus", always_observe=False)
    async def focus(name: str) -> str:
        """Point the human's page at one session."""
        return await core.focus(name)

    @chan.build.command(name="send", always_observe=False)
    async def send(
        name: str,
        text: str,
        expect: str = "",
        timeout: float = 0,
        level: str = "info",
    ) -> str:
        """Send a line to a session (non-blocking; event reported by signal/notice).

        ``expect`` arms an explicit interaction point; ``timeout`` 0 means never
        time out.  Fails if the human owns the input or the session is paused.
        """
        return await core.send(name, text, expect=expect, timeout=timeout, level=level)

    @chan.build.command(name="key", always_observe=False)
    async def key(name: str, char: str) -> str:
        """Send a single control character (e.g. 'c' for Ctrl-C) to a session."""
        return await core.key(name, char)

    @chan.build.command(name="wait", always_observe=False)
    async def wait(name: str, expect: str = "", timeout: float = 60, level: str = "info") -> str:
        """Wait without typing until ``expect`` matches the session's tail or timeout."""
        s = core.sessions.get(name)
        if s is None:
            return f"[shell] no session {name!r}"
        deadline = asyncio.get_running_loop().time() + max(0.0, timeout)
        pattern = expect.strip().lower()
        while pattern:
            text = (s.preview() + " " + " ".join(s.pty.clean_lines[-5:] if s.pty else [])).lower()
            if pattern in text:
                return f"[shell] session {name!r} matched {expect!r}"
            if asyncio.get_running_loop().time() >= deadline:
                return f"[shell] wait on {name!r} timed out after {timeout}s"
            await asyncio.sleep(0.2)
        await asyncio.sleep(max(0.0, timeout))
        return f"[shell] waited on {name!r} for {timeout}s (no expect)"

    @chan.build.command(name="peek", always_observe=True)
    async def peek(name: str, lines: int = 20) -> str:
        """Non-consuming view of the current session screen."""
        return await core.peek(name, lines)

    @chan.build.command(name="read", always_observe=True)
    async def read(name: str, exchange: int = 0, offset: int = 0, limit: int = 0) -> str:
        """Pull clean output after your cursor (advances cursor); or read one exchange."""
        return await core.read(name, exchange=exchange, offset=offset, limit=limit)

    @chan.build.command(name="export", always_observe=True)
    async def export(name: str, path: str = "") -> str:
        """Write the session transcript to a file (redacted) and return its path."""
        return await core.export(name, path)

    @chan.build.command(name="pause", always_observe=False)
    async def pause(name: str) -> str:
        """Freeze the session's local foreground process group (model-initiated pause)."""
        return await core.pause(name, "model")

    @chan.build.command(name="resume", always_observe=False)
    async def resume(name: str) -> str:
        """Resume a pause the model started (a human pause cannot be undone here)."""
        return await core.resume(name, "model")

    @chan.build.command(name="hand_over", always_observe=False)
    async def hand_over(name: str) -> str:
        """Hand the input lock to the human (model send/key are refused until take_back)."""
        return await core.hand_over(name)

    @chan.build.command(name="take_back", always_observe=False)
    async def take_back(name: str) -> str:
        """Take the input lock back from the human."""
        return await core.take_back(name)

    @chan.build.command(name="interrupt", always_observe=False)
    async def interrupt(name: str) -> str:
        """Send SIGINT to the session's foreground process group."""
        return await core.interrupt(name)

    @chan.build.command(name="kill", always_observe=False)
    async def kill(name: str) -> str:
        """Kill the session immediately (SIGKILL)."""
        return await core.kill(name)

    @chan.build.command(name="close", always_observe=False)
    async def close(name: str) -> str:
        """Close a session gracefully (SIGHUP, then kill)."""
        return await core.close(name)

    @chan.build.command(name="stop_all", always_observe=False)
    async def stop_all() -> str:
        """Stop every live session."""
        return await core.stop_all()

    return chan
