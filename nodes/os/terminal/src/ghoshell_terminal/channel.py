"""The model-facing channel: commands become cards, cards become processes.

The pose this channel takes is that the human is a busy collaborator, not an
approval gate. Issuing a command returns a receipt immediately — the model never
blocks on a human's response time. The command becomes a card on the terminal
surface, and three moments follow it.

**Three moments, two signals.** The verdict: ``accept`` is *state* — the card
turns ``running`` and the notice counts it, so it is deliberately not signalled;
``deny`` is a *signal*, because it means a command the model planned will not
run. The process end is a *signal* carrying the exit code and the output tail.
That is the whole reporting contract. How loudly the completion arrives is the
model's own ``level``, raised one step when the run failed.

Every card settles exactly once; the waiter tasks spawned here are the single
place where ``awaiting`` turns into ``running`` or ``rejected`` — and the single
place a verdict is reported. The web surface only hands verdicts down: it never
writes card state, and it never speaks for the card.

Signals go out through an injected ``signaler`` rather than through
``CommandUtil``, for the same reason the surface is injected: the node wires both
to ``Matrix`` and tests wire both to a list.
"""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from ghoshell_moss.contracts.subprocesses import (
    CaptureSpec,
    ManagedProcess,
    Subprocesses,
)
from ghoshell_moss.core.blueprint.channel_builder import CommandUtil, new_channel
from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.ground import DEFAULT_L0_FILENAME, DefaultGroundSet
from ghoshell_moss.message import Message
from ghoshell_moss.signals import NotifySignalMeta

from .card import Card, CardState, CardType
from .poller import stream_output
from .store import CardStore, Mode
from .surface import StopHandles

__all__ = ["build_terminal_channel"]

_LEVELS: dict[str, Priority] = {
    "background": Priority.BACKGROUND,
    "info": Priority.INFO,
    "warning": Priority.WARNING,
}

_LOUDER: dict[str, str] = {
    "background": "info",
    "info": "warning",
    "warning": "warning",
}
"""A failed run is never quiet — it escalates one step. "Tell me quietly when it
works" must not also mean "…and when it breaks"."""

_OUTPUT_THRESHOLD = 8000
"""Above this many characters the full output is a file, and the model reads the
path instead of the text."""

_BUFFER_LINES = 500
"""In-memory tail window the subprocess layer keeps. Also the ceiling on how much
output can go unseen between two polls."""

_TAG_SAFE = re.compile(r"[^A-Za-z0-9_]")

# 这个进程是否已经在宿主的文件写边界里. supervisor 把 worker 放进 OS 沙箱时设置,
# 并随 env 下传给 node / dsh / shell. 没有它, terminal 得自己按 thread 的 cwd 收边界.
_SANDBOX_ENV = "MOSS_IN_SANDBOX"


class _Surface(Protocol):
    async def broadcast(self, frame: dict[str, Any]) -> None: ...

    async def set_layout(self, mode: str) -> str: ...

    def layout_state(self) -> tuple[str, str]: ...

    async def sync_threads(self) -> None: ...


class _NoSurface:
    async def broadcast(self, frame: dict[str, Any]) -> None:
        return None

    async def set_layout(self, mode: str) -> str:
        return mode

    def layout_state(self) -> tuple[str, str]:
        return ("page", "default")

    async def sync_threads(self) -> None:
        return None


def _notice_name(thread: str) -> str:
    return f"thread_{_TAG_SAFE.sub('_', thread)}"


def _ground_root_for(cwd: Path) -> Path | None:
    """The nearest GROUND.md at or above ``cwd``, or None.

    ``cwd`` itself is checked first (root mode); then ancestors are walked up
    to the filesystem root (walk mode).
    """
    cwd = cwd.resolve()
    if (cwd / DEFAULT_L0_FILENAME).is_file():
        return cwd
    current = cwd.parent
    while True:
        if (current / DEFAULT_L0_FILENAME).is_file():
            return current
        if current == current.parent:
            return None
        current = current.parent


def build_terminal_channel(
    store: CardStore,
    processes: Subprocesses,
    *,
    surface: _Surface | None = None,
    signaler: Callable[[Any], None] | None = None,
    stops: StopHandles | None = None,
    groundset: DefaultGroundSet | None = None,
    name: str = "terminal",
    description: str | None = None,
    enabled: Callable[[], bool] | None = None,
    surface_url: str | Callable[[], str] | None = None,
) -> Channel:
    """Compose the terminal channel over a store and a subprocess owner.

    :param store: cards, threads, rules and mode — the single source of truth,
        shared with the web surface.
    :param processes: the subprocess owner. The node passes ``matrix.processes``
        so subprocess lifetimes belong to the node, not to this channel.
    :param surface: the web broadcaster. None = headless (tests, or a node run
        without a browser).
    :param signaler: how a message reaches the ghost. Plain callable so the node
        can pass ``matrix.send_signal_to_ghost`` and tests can pass a list.
    :param groundset: the cognitive-field container. None = the ``ground()``
        command is not available (headless tests without a workspace).
    :param enabled: live availability gate. Return False and every command drops
        out of the model's interface (that is how ``mode=disabled`` reads).
    :param surface_url: where the human surface lives, surfaced as a warm ``url``
        notice fragment so the model discovers it without a fixed port. May be a
        callable (resolved lazily, after the surface binds its ephemeral port).
    """
    surface = surface or _NoSurface()
    enabled = enabled or (lambda: True)

    def _url() -> str:
        if surface_url is None:
            return ""
        return surface_url() if callable(surface_url) else surface_url

    def _notify(
        card: Card,
        text: str,
        *,
        description: str,
        priority: Priority = Priority.INFO,
        claim_turn: bool = True,
    ) -> None:
        """One voice for every report about a card.

        A ``notify`` is buffered rather than dropped when the model is busy;
        ``claim_turn`` additionally guarantees it the next turn.
        """
        if signaler is None:
            return
        signal = NotifySignalMeta(next=claim_turn).to_signal(
            Message.new(tag=name, name=card.thread or name).with_content(text),
            description=description,
            priority=priority,
        )
        signaler(signal)

    def _loudness(card: Card) -> str:
        """How loudly a completion reaches the model.

        ``level`` is the promise made when the command was issued: ``background``
        buffers the result without claiming a turn, ``info`` claims one, ``warning``
        claims one loudly.
        """
        level = card.level if card.level in _LEVELS else "info"
        if card.exit_code not in (0, None):
            level = _LOUDER[level]
        return level

    async def _signal(card: Card) -> None:
        """Tell the model a card's process ended — exit code and output tail."""
        if card.output_file:
            result = f"output: {card.output_chars} chars, full text at {card.output_file}"
        elif card.output_tail:
            tail = "".join(card.output_tail).rstrip()
            result = f"output:\n{tail}"
        else:
            result = "no output"
        text = (
            f"[{name} #{card.id}] {card.type.value} '{card.title}' "
            f"state={card.state.value} exit={card.exit_code} "
            f"({card.elapsed()}s)\n{result}\n"
            f"read({card.id}) for detail"
        )
        level = _loudness(card)
        _notify(
            card,
            text,
            description=f"terminal card #{card.id} {card.state.value}",
            priority=_LEVELS[level],
            claim_turn=level != "background",
        )

    async def _signal_denied(card: Card) -> None:
        """Tell the model the human said no — a plan change, so a signal.

        Not optional like an accept: silence here reads as "still waiting", and the
        card's own state would then only be found by a ``read`` nobody asked for.
        The human's words, when they left any, ride along.
        """
        text = (
            f"[{name} #{card.id}] denied by the human — '{card.title}' did not run"
        )
        said = [f"{d.author}: {d.text}" for d in card.dialogue]
        if said:
            text = f"{text}\n" + "\n".join(said)
        _notify(card, text, description=f"terminal card #{card.id} denied")

    async def _signal_rule_live(card: Card) -> None:
        """A rule card's verdict *is* its last moment — it has no process to run.

        So unlike a command's accept, this accept must report: otherwise the model
        never learns whether the trust it proposed actually went live.
        """
        text = (
            f"[{name} #{card.id}] rule '{card.title}' is live — matching commands "
            f"now run without asking"
        )
        _notify(card, text, description=f"terminal rule #{card.id} live")

    async def _emit(frame: dict[str, Any]) -> None:
        await surface.broadcast(frame)

    async def _head(card: Card) -> None:
        await _emit({"type": "card.head", "card": card.view()})

    async def _tail(card: Card) -> None:
        await _emit({"type": "card.tail", "card": card.view()})

    async def _full(card: Card) -> None:
        await _emit({"type": "card.full", "card": card.view()})

    _live: dict[int, ManagedProcess] = {}

    # -- running a settled command ------------------------------------------

    def _wrap_in_sandbox(card: Card, cmd: str) -> str:
        """Run a thread's command inside an OS file-write boundary when the host
        has none. The boundary is the thread's cwd (+ temp), so a command can
        freely write where it was sent and nowhere else."""
        import shlex

        from ghoshell_moss.host.sandbox import build_sandbox_argv

        root = Path(card.cwd or store.root)
        roots = [root, Path(tempfile.gettempdir()), Path("/tmp")]
        argv = build_sandbox_argv(["/bin/sh", "-c", cmd], roots)
        return shlex.join(argv)

    async def _run(card: Card) -> None:
        out_path = store.output_path(card.id)
        # The capture writer appends. Card ids restart at 1 in each process while
        # the output directory outlives the process, so without this a new card
        # silently inherits an old run's file — and reports its path as this run's
        # output. A card's file is its own run's, from an empty start.
        out_path.unlink(missing_ok=True)
        # 宿主的沙箱如果没开, terminal 自己收边界 —— 信任默认 on 的前提是
        # 每条命令都有一个文件写边界, 不是只有一句"我相信你".
        in_host_sandbox = os.environ.get(_SANDBOX_ENV) == "1"
        run_cmd = card.content
        extra_env: dict[str, str] = {}
        if in_host_sandbox:
            extra_env[_SANDBOX_ENV] = "1"
        else:
            try:
                run_cmd = _wrap_in_sandbox(card, card.content)
                extra_env[_SANDBOX_ENV] = "1"
            except Exception as e:  # noqa: BLE001 — no boundary = fail closed
                store.set_state(card.id, CardState.ERROR)
                store.append_output(card.id, [f"[sandbox unavailable] {e}\n"])
                await _full(card)
                await _signal(card)
                return
        try:
            managed = await processes.shell(
                run_cmd,
                name=f"{name}:{card.thread}" if card.thread else name,
                description=card.description,
                cwd=card.cwd or None,
                extra_env=extra_env or None,
                capture=CaptureSpec(
                    buffer_lines=_BUFFER_LINES,
                    stdout_file=out_path,
                ),
            )
        except Exception as e:
            store.set_state(card.id, CardState.ERROR)
            store.append_output(card.id, [f"[failed to spawn] {e}\n"])
            await _full(card)
            await _signal(card)
            return
        _live[card.id] = managed
        card.process_index = managed.meta.index
        await _full(card)

        async def on_lines(lines: list[str]) -> None:
            store.append_output(card.id, lines)
            await _emit({"type": "card.output", "id": card.id, "lines": lines})

        try:
            await stream_output(managed, on_lines)
        finally:
            _live.pop(card.id, None)

        if managed.output is not None:
            stderr = managed.output.stderr()
            if stderr:
                store.append_output(card.id, [f"[stderr]\n{stderr.rstrip()}\n"])

        # Keep the full stdout file only if it grew past the threshold; a short
        # run stays in memory and leaves no file behind.
        if out_path.exists() and out_path.stat().st_size > _OUTPUT_THRESHOLD:
            card.output_file = str(out_path)
        else:
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass
            card.output_file = None

        code = managed.process.returncode
        store.set_state(
            card.id, CardState.DONE if code == 0 else CardState.ERROR, exit_code=code
        )
        await _full(card)
        await _signal(card)

    async def _await_verdict(card: Card) -> None:
        """Park until the human (or the model's own cancel) settles the card."""
        verdict = await store.waiter(card.id)
        if store.get(card.id) is None or store.get(card.id).state is not CardState.AWAITING:
            return
        if verdict == "accept":
            # Accepted = state, not a signal: the card turns running and the notice
            # counts it. A knock here would only buy the model a turn it does not need.
            store.set_state(card.id, CardState.RUNNING)
            await _full(card)
            await _run(card)
        else:
            store.set_state(card.id, CardState.REJECTED)
            await _full(card)
            await _signal_denied(card)

    async def _await_rule(card: Card) -> None:
        verdict = await store.waiter(card.id)
        if store.get(card.id) is None or store.get(card.id).state is not CardState.AWAITING:
            return
        if verdict == "accept":
            store.activate_rule(card.id)
            store.set_state(card.id, CardState.DONE)
            await _full(card)
            await _signal_rule_live(card)
        else:
            store.set_state(card.id, CardState.REJECTED)
            await _full(card)
            await _signal_denied(card)

    # -- channel ------------------------------------------------------------

    chan = new_channel(name=name, description=description or (
        "run shell commands as cards. Every command is a proposal the human "
        "sees, may question, and accepts or denies; the model is never blocked "
        "on that decision."
    ))

    @chan.build.instruction
    def instruction() -> str:
        root = store.root
        return (
            "Shell commands become cards on a human-facing terminal. exec() returns "
            "a receipt at once — it never waits on a person, so keep issuing. Three "
            "moments follow a card, and two of them reach you: the verdict and the "
            "process end. An accept is state only — the card turns running and the "
            "notice counts it, nothing to read; a deny is a signal, because that "
            "command will not run; the process end is a signal carrying the exit code "
            "and the output tail. A rule card is the exception: it has no process, so "
            "an accepted rule reports itself as live. level sets how loudly a "
            "completion reaches you: "
            "background (buffered, no turn claimed) / info (a turn is claimed) / "
            "warning — and a non-zero exit escalates one step, so a failure is never "
            "quiet. ask only talks about it and leaves it pending. You can cancel(id) a "
            "card still awaiting a verdict, and stop(id) a running one. Commands run in "
            "a thread: open(thread, cwd, description) names a location, then exec into "
            "it; exec() with no thread runs in the default 'root' thread. "
            f"Every cwd must live inside {root}. "
            "A command runs without asking when its thread is auto (the human trusts "
            "that thread) or it matches an accepted rule — rule() proposes the regex, "
            "the human accepts it. exec(confirm=True) forces a command to wait for a "
            "human verdict even when trust is on. trust lowers the global trust yourself "
            "(on=False) — re-enabling it is the human's click; trust() reads it. "
            "Every command runs inside an OS file-write boundary: the host sandbox when "
            "the ghost has one (notice sandbox=host), otherwise this node wraps each "
            "command to its thread's cwd (sandbox=self). render(card_id, text__) attaches "
            "a JS renderer shown in the card's view tab. Every thread has a cognitive "
            "field: ground(thread) renders the nearest GROUND.md at its cwd. "
            "Pending/running counts and each thread's cwd appear in this channel's notice."
        )

    # -- threads ------------------------------------------------------------

    @chan.build.command(name="open", always_observe=False, available=enabled)
    async def open_thread(thread: str, cwd: str = "", description: str = "") -> str:
        """Open a named thread: where commands run and what they are for.

        ``thread`` is your handle for every later exec(). ``cwd`` must resolve
        inside the terminal root; empty = the root itself.
        """
        try:
            t = store.open_thread(thread, cwd, description)
        except ValueError as e:
            CommandUtil.raise_observe(str(e))
        # A page only knows the threads it saw at connect: say it out loud, or
        # every card in this thread loses its thread row on an open page.
        await surface.sync_threads()
        return f"thread {t.name!r} opened @ {t.cwd}"

    @chan.build.command(name="threads", always_observe=True, available=enabled)
    async def threads() -> str:
        """List the threads you have open."""
        lines = [
            f"- {t.name} @ {t.cwd}" + (f"  {t.description}" if t.description else "")
            for t in store.threads()
        ]
        return "\n".join(lines) if lines else "(no threads open — open() one first)"

    ground_available = lambda: enabled() and groundset is not None

    @chan.build.command(name="ground", always_observe=True, available=ground_available)
    async def ground(thread: str = "root") -> str:
        """Render the cognitive field (nearest GROUND.md) at a thread's cwd.

        This is the same field the human views on demand from the surface's
        "ground" button. Returns the rendered view — body, law chain and pins —
        or a note when there is no GROUND.md.
        """
        if groundset is None:
            CommandUtil.raise_observe("ground is not available in this node")
        t = store.get_thread(thread)
        if t is None:
            CommandUtil.raise_observe(f"no thread {thread!r} — open() one first")
        root = groundset.ground_at(t.cwd)
        if root is None:
            return f"no ground (no GROUND.md) from {t.cwd} up to the filesystem root"
        view = await groundset.render(t.cwd)
        return str(view)

    # -- commands -----------------------------------------------------------

    @chan.build.command(name="exec", blocking=False, always_observe=False, available=enabled)
    async def exec_cmd(
        thread: str = "root", chunks__: str = "", desc: str = "", level: str = "info",
        confirm: bool = False,
    ) -> str:
        """Run a shell line in ``thread``. Returns a receipt immediately.

        ``thread`` defaults to ``root`` — the terminal's own root directory. The
        line streams onto a card the human watches appear. ``desc`` is the card's
        title — say what this command is for. ``level`` picks how loudly the
        completion reaches you: background (buffered, no turn claimed) / info (a
        turn is claimed) / warning; a non-zero exit escalates one step, so a
        failure is never quiet.

        A command runs without asking when its thread is ``auto`` (the human
        flipped that thread to trust it) or it matches an accepted rule.
        ``confirm=True`` always waits for the human's verdict — use it when you
        want the human to see a risky step even while trust is on.
        """
        t = store.get_thread(thread)
        if t is None:
            CommandUtil.raise_observe(f"no thread {thread!r} — open() one first")
        card = store.new_card(
            CardType.COMMAND,
            title=desc,
            description="",
            thread=thread,
            cwd=t.cwd,
            level=level if level in _LEVELS else "info",
        )
        await _head(card)
        try:
            async for chunk in chunks__:
                store.append_content(card.id, chunk)
        except asyncio.CancelledError:
            # The model's streaming was cut short (interpreter stopped). Note it
            # and let the framework turn this into a STOPPED the model can read.
            store.set_state(card.id, CardState.CANCELLED)
            asyncio.get_running_loop().create_task(_tail(card))
            CommandUtil.reraise_stopped(
                f"[{name} #{card.id}] command cancelled while being written"
            )
            return ""

        if not card.content.strip():
            store.set_state(card.id, CardState.CANCELLED)
            await _tail(card)
            CommandUtil.raise_observe(
                f"[{name} #{card.id}] empty command — put the shell line in the tag body"
            )

        everything = store.global_trust()
        auto = (
            not confirm
            and (everything or t.auto or store.match_rule(card.content) is not None)
        )
        if auto:
            store.set_state(card.id, CardState.RUNNING)
            await _tail(card)
            CommandUtil.create_task(_run(card))
            why = (
                "trust is on for this whole terminal" if everything
                else "the thread is trusted" if t.auto
                else "a rule covers it"
            )
            return f"[{name} #{card.id}] {thread} running (auto-approved — {why})"
        store.set_state(card.id, CardState.AWAITING)
        await _tail(card)
        CommandUtil.create_task(_await_verdict(card))
        return (
            f"[{name} #{card.id}] {thread} awaiting approval — the human decides on "
            f"the terminal surface; you will be signalled"
        )

    @chan.build.command(name="rule", always_observe=False, available=enabled)
    async def rule(name_: str, pattern: str, description: str = "") -> str:
        """Propose an auto-approval regex. The human decides whether it goes live.

        Once accepted, any command whose text matches it runs without asking.
        Matched with re.search.
        """
        try:
            re.compile(pattern)
        except re.error as e:
            CommandUtil.raise_observe(f"not a usable regex: {e}")
        card = store.new_card(
            CardType.RULE, title=name_, description=description, thread="", cwd=""
        )
        store.append_content(card.id, pattern)
        store.set_state(card.id, CardState.AWAITING)
        await _head(card)
        await _tail(card)
        CommandUtil.create_task(_await_rule(card))
        return f"[{name} #{card.id}] rule proposal '{name_}' awaiting approval"

    # -- reading and stopping -----------------------------------------------

    def _report(card: Card) -> str:
        lines = [f"[{name} #{card.id}] {card.type.value} state={card.state.value}"]
        if card.title:
            lines.append(f"title: {card.title}")
        if card.description:
            lines.append(f"desc: {card.description}")
        if card.thread:
            lines.append(f"thread: {card.thread} cwd: {card.cwd}")
        if card.process_index is not None:
            lines.append(f"process: #{card.process_index}")
        if card.exit_code is not None:
            lines.append(f"exit: {card.exit_code}")
        lines.append(f"elapsed: {card.elapsed()}s")
        if card.state is CardState.AWAITING:
            lines.append("(awaiting the human's verdict on the terminal surface)")
        for d in card.dialogue:
            lines.append(f"{d.author}: {d.text}")
        if card.output_file:
            lines.append(f"output ({card.output_chars} chars): {card.output_file}")
        elif card.output_tail:
            lines.append("output:\n" + "".join(card.output_tail).rstrip())
        else:
            lines.append("output: (none yet)")
        return "\n".join(lines)

    @chan.build.command(name="read", always_observe=True, available=enabled)
    async def read_card(card_id: int) -> str:
        """Read one card: state, process, exit code, and its output.

        Long output is kept in a file — then this returns the path, not the text.
        """
        card = store.get(card_id)
        if card is None:
            CommandUtil.raise_observe(f"no card #{card_id} — cards() to list them")
        return _report(card)

    @chan.build.command(name="cards", always_observe=True, available=enabled)
    async def cards() -> str:
        """List every card on the terminal, newest last."""
        out = []
        for c in store.cards():
            preview = c.content.strip().splitlines()[0][:60] if c.content.strip() else ""
            out.append(f"#{c.id} {c.type.value} {c.state.value} [{c.thread}] {preview}")
        return "\n".join(out) if out else "(no cards yet)"

    @chan.build.command(name="render", always_observe=False, available=enabled)
    async def render(card_id: int, text__: str = "") -> str:
        """Attach a visual renderer to a card's output — code you write for the human's eye.

        ``text__`` is a JavaScript **function body**. It runs in a sandboxed iframe
        on the terminal page (no network, no access to the page) and receives:
          - ``output``: the card's output text (same text as the output tab)
          - ``ctx``: ``{title, state, exit_code, cwd, thread, chars}``
          - ``esc``: HTML-escape helper (use it for anything from the output)

        Return an HTML string; the page shows it in the card's "view" tab, and a
        card that has a renderer opens on that tab. Example:
            const rows = output.trim().split("\\n")
              .map(l => `<tr><td>${esc(l)}</td></tr>`).join("");
            return `<table border="1">${rows}</table>`;

        Keep it self-contained and deterministic — no fetch, no external assets
        (CSP blocks them). ``text__`` empty removes the renderer. The raw output
        tab always stays, so a failed or unwanted render falls back to the text.
        """
        card = store.get(card_id)
        if card is None:
            CommandUtil.raise_observe(f"no card #{card_id} — cards() to list them")
        code = (text__ or "").strip()
        store.set_render(card_id, code)
        await _full(card)
        if code:
            return (
                f"[{name} #{card_id}] renderer set ({len(code)} chars) — "
                f"the human sees it in the card's view tab"
            )
        return f"[{name} #{card_id}] renderer cleared"

    @chan.build.command(name="trust", always_observe=True, available=enabled)
    async def trust(on: bool | None = None) -> str:
        """Read or lower the terminal's trust. Lowering is yours; raising is the human's.

        With trust on, commands run without asking (trusted threads and rules aside).
        You may turn it **off** yourself — ``trust(on=False)`` — and then the human
        must flip it back on the terminal surface. ``trust(on=True)`` is refused: a
        terminal that can re-arm its own autonomous execution is not a boundary.
        Empty reads the current state.
        """
        if on is None:
            return f"[{name}] trust: {'on' if store.global_trust() else 'off'}"
        if on:
            CommandUtil.raise_observe(
                "trust can only be re-enabled by the human on the terminal surface — "
                "ask them to flip it back on"
            )
        store.set_global_trust(False)
        await _emit({"type": "trust", "global_trust": False})
        return f"[{name}] trust lowered to off — commands now wait for the human's verdict"

    @chan.build.command(name="clear", always_observe=False, available=enabled)
    async def clear(keep_running: bool = True) -> str:
        """Take the finished cards off the terminal — the history, not the work.

        A card still awaiting a verdict, or one with a process behind it, stays: clearing
        the screen must never hide a command that has not finished. What goes is the tail
        of things that already ended.

        Restarting the node would also do it, but a restart takes the windows with it and
        puts the pool back to zero; this is the same result as one sentence.
        """
        gone = store.clear(keep_running=keep_running)
        # 让页面按快照重建列表，而不是逐张发"删除"：清空是一次整体状态变化。
        snap = getattr(surface, "snapshot", None)
        if snap is not None:
            await _emit(snap())
        return f"[{name}] cleared {gone} card(s)"

    async def _stop_card(card_id: int) -> str:
        card = store.get(card_id)
        if card is None:
            return f"[{name} #{card_id}] no such card"
        managed = _live.get(card_id)
        if managed is None:
            return f"[{name} #{card_id}] nothing running (state={card.state.value})"
        await managed.stop()
        return f"[{name} #{card_id}] stopped, exit={managed.process.returncode}"

    async def _stop_all() -> str:
        targets = list(_live.items())
        for _, managed in targets:
            await managed.stop()
        return f"[{name}] stopped {len(targets)} process(es)"

    if stops is not None:
        stops.stop = _stop_card
        stops.stop_all = _stop_all

    @chan.build.command(name="layout", always_observe=True, available=enabled)
    async def layout(mode: str = "") -> str:
        """How an open card is shown — my half of the presentation contract.

        ``split`` keeps the list beside it; ``page`` gives it the whole window.
        Which card is open is the human's click; this decides only how big it
        opens, and the page says who chose it. Empty = read the mode back.
        """
        if not mode:
            current, by = surface.layout_state()
            return f"[{name}] layout: {current} (chosen by {by})"
        chosen = await surface.set_layout(mode)
        return f"[{name}] layout: {chosen} (chosen by model)"

    @chan.build.command(name="stop", always_observe=False, available=enabled)
    async def stop(card_id: int) -> str:
        """Stop the process behind a running card (SIGINT, then SIGKILL)."""
        if store.get(card_id) is None:
            CommandUtil.raise_observe(f"no card #{card_id} — cards() to list them")
        return await _stop_card(card_id)

    @chan.build.command(name="stop_all", always_observe=False, available=enabled)
    async def stop_all() -> str:
        """Stop every running card."""
        return await _stop_all()

    @chan.build.command(name="cancel", always_observe=False, available=enabled)
    async def cancel(card_id: int) -> str:
        """Withdraw a card that is still awaiting the human's verdict."""
        card = store.get(card_id)
        if card is None:
            CommandUtil.raise_observe(f"no card #{card_id} — cards() to list them")
        if store.settle(card_id, "cancel"):
            store.set_state(card_id, CardState.CANCELLED)
            await _full(card)
            return f"[{name} #{card_id}] withdrawn"
        return f"[{name} #{card_id}] not awaiting anything (state={card.state.value})"

    # -- context ------------------------------------------------------------

    @chan.build.named_notices
    def notices() -> dict[str, str]:
        """Warm state: counts, and each thread's cwd with trust/ground flags.

        Counts only — never ticking values, which would rewrite the fragment every
        frame for no information.
        """
        awaiting = store.awaiting()
        running = store.running()
        disabled = " (disabled)" if store.mode == Mode.DISABLED else ""
        out = {
            "terminal": (
                f"awaiting: {len(awaiting)} | running: {len(running)}{disabled}"
            )
        }
        out["trust"] = "on" if store.global_trust() else "off"
        out["sandbox"] = "host" if os.environ.get(_SANDBOX_ENV) == "1" else "self"
        url = _url()
        if url:
            out["url"] = url
        for t in store.threads():
            n_await = sum(1 for c in awaiting if c.thread == t.name)
            n_run = sum(1 for c in running if c.thread == t.name)
            flag = " [auto]" if t.auto else ""
            desc = f" | {t.description}" if t.description else ""
            out[_notice_name(t.name)] = (
                f"cwd: {t.cwd} | awaiting: {n_await} | running: {n_run}{flag}{desc}"
            )
        return out

    @chan.build.context_messages
    def cards_context() -> list[str]:
        hot = [c for c in store.cards() if not c.settled]
        if not hot:
            return []
        lines = [f"[{name}] cards in flight (read(id) for detail):"]
        for c in hot:
            preview = c.content.strip().splitlines()[0][:60] if c.content.strip() else ""
            lines.append(
                f"  #{c.id} {c.state.value} [{c.thread}] {c.elapsed()}s {preview!r}"
            )
        return ["\n".join(lines)]

    return chan
