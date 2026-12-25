"""moss-ghost — launch a Ghost and inject input signals.

Subcommands:
- ``run``: launch a Ghost — interactive TUI, or headless output/log observation.
- ``send``: inject a text signal (input/notify/interrupt/aside/knock) to a running Ghost.

Without a subcommand, lists all available Ghosts.
"""

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
from collections.abc import Awaitable, Callable
from datetime import datetime

import click
import janus

from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.ghost import REBOOT_EXIT_CODE
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.blueprint.session import OutputItem, Session
from ghoshell_moss.core.mindflow.interrupt_nucleus import new_interrupt_signal
from ghoshell_moss.core.mindflow.notify_nucleus import new_notify_signal
from ghoshell_moss.core.mindflow.aside_nucleus import new_aside_signal
from ghoshell_moss.core.mindflow.knock_nucleus import new_knock_signal
from ghoshell_moss.host import Host
from ghoshell_moss.cli.utils import voice_flags

_WORKER_ENV = "MOSS_GHOST_WORKER"
"""Set in the supervised worker's environment — the inner process runs the real surface."""


@click.group(invoke_without_command=True)
@click.option("--mode", default="default", help="MOSS runtime mode.")
@click.option("--scope", default="", help="Network scope for session isolation. Empty = this project's own scope (project id), isolated from other projects.")
@click.option("--network", default="local", help="Network driver.")
@click.option(
    "--voice",
    type=click.Choice(["none", "speak", "listen", "all"]),
    default="none",
    show_default=True,
    help="Voice wiring: none=off, speak=output only, listen=input only, all=interleaved.",
)
@click.option(
    "--sandbox",
    type=click.Choice(["on", "off"]),
    default="off",
    show_default=True,
    help="OS file-write boundary for the headless host worker: project home + temp dirs writable, "
         "everything else denied; reads/network open. TUI is not sandboxed. off = run unconfined.",
)
@click.pass_context
def ghost_run_main(ctx, mode, scope, network, voice, sandbox):
    """Launch a Ghost and inject input signals.

    Without a subcommand, lists all available Ghosts.
    """
    ctx.ensure_object(dict)
    ctx.obj["mode"] = mode
    ctx.obj["scope"] = scope
    ctx.obj["network"] = network
    ctx.obj["voice"] = voice
    ctx.obj["sandbox"] = sandbox
    if ctx.invoked_subcommand is None:
        _resolve(ctx.obj, None)


@ghost_run_main.command("run")
@click.argument("ghost", required=False, default=None)
@click.option(
    "--surface",
    type=click.Choice(["tui", "output", "log"]),
    default="output",
    show_default=True,
    help="Interaction surface: stdout output (default, supervised + sandboxed), "
         "log file, or interactive TUI (human monitoring; not sandboxed).",
)
@click.pass_context
def run_cmd(ctx, ghost, surface):
    """Launch a Ghost — interactive TUI, or headless output/log observation.

    GHOST: Ghost name to launch. Without it, lists all available Ghosts.
    """
    if ghost is None:
        _resolve(ctx.obj, None)
        return
    # Headless surfaces run under a supervisor: the worker can be confined to the host's
    # file-write boundary (--sandbox=on) and an exit-code reboot request restarts it.
    # TUI is the human's monitoring surface — no sandbox, no supervisor (it is interactive).
    if surface != "tui" and os.environ.get(_WORKER_ENV) != "1":
        sys.exit(_supervise_run(ctx.obj, ghost, surface))

    resolved = _resolve(ctx.obj, ghost)
    if resolved is None:
        return
    host, ghost_name = resolved

    if surface == "tui":
        _run_tui(host, ghost_name, ctx.obj)
    elif surface == "output":
        _run_output(host, ghost_name, ctx.obj)
    else:  # log
        _run_log(host, ghost_name, ctx.obj)


# ── supervisor: sandbox + exit-code reboot ────────────────────────


def _supervise_run(obj: dict, ghost_name: str, surface: str) -> int:
    """Spawn the headless worker (optionally sandboxed), restart it on a reboot exit code."""
    from ghoshell_moss.host.sandbox import (
        SandboxUnavailable,
        build_sandbox_argv,
        default_writable_roots,
    )

    env = Environment(
        mode=obj["mode"],
        ghost=ghost_name,
        scope=obj["scope"],
        network=obj["network"],
    )
    env.seal()

    worker_argv = [sys.executable, sys.argv[0], *sys.argv[1:]]
    sandboxed = obj.get("sandbox", "on") == "on"
    if sandboxed:
        roots = default_writable_roots(env.project_path, env.workspace_path, env.ghost_home)
        try:
            worker_argv = build_sandbox_argv(worker_argv, roots)
        except SandboxUnavailable as error:
            click.echo(f"moss-ghost: sandbox unavailable: {error}", err=True)
            return 1

    child_env = dict(os.environ)
    child_env[_WORKER_ENV] = "1"
    # Children (nodes, dsh, shells) inherit this env — it is how a node knows
    # whether it already sits inside a file-write boundary or must build one itself.
    from ghoshell_moss.core.blueprint.environment import ENV_MOSS_IN_SANDBOX_KEY
    if sandboxed:
        child_env[ENV_MOSS_IN_SANDBOX_KEY] = "1"
    else:
        child_env.pop(ENV_MOSS_IN_SANDBOX_KEY, None)

    while True:
        try:
            proc = subprocess.Popen(worker_argv, env=child_env, start_new_session=True)
        except OSError as error:
            click.echo(f"moss-ghost: cannot start worker: {error}", err=True)
            return 1

        def _forward(signum, _frame):
            try:
                os.killpg(proc.pid, signum)
            except (ProcessLookupError, PermissionError):
                pass

        prev_handlers = {
            sig: signal.signal(sig, _forward)
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        }
        try:
            code = proc.wait()
        finally:
            for sig, handler in prev_handlers.items():
                with contextlib.suppress(ValueError):
                    signal.signal(sig, handler)

        if code == REBOOT_EXIT_CODE:
            click.echo("[moss-ghost] worker asked to reboot — restarting", err=True)
            continue
        if code < 0:  # killed by a signal — follow the shell convention
            return 128 + (-code)
        return code


def _raise_shutdown_code(runtime) -> None:
    """Exit with the runtime's shutdown exit code (REBOOT_EXIT_CODE asks the supervisor)."""
    code = 0
    try:
        code = runtime.shutdown_exit_code() if runtime is not None else 0
    except Exception:
        code = 0
    if code:
        raise SystemExit(code)


@ghost_run_main.command("send")
@click.argument("text")
@click.option(
    "--ghost",
    required=True,
    help="Ghost to observe — logos stream is keyed by session scope (includes ghost).",
)
@click.option(
    "--signal",
    "signal_type",
    type=click.Choice(["input", "notify", "interrupt", "aside", "knock"]),
    default="input",
    show_default=True,
    help="Signal type to send, routed to the matching nucleus.",
)
@click.option(
    "--priority",
    "priority_name",
    type=click.Choice(["background", "info", "notice", "warning", "error", "critical", "fatal"]),
    default=None,
    help="Override signal priority (default: the signal's own default). "
         "interrupt ignores this — it is always fatal.",
)
@click.pass_context
def send_cmd(ctx, text, ghost, signal_type, priority_name):
    """Inject a text signal to a running Ghost, then stream its logos response."""
    _send_signal(
        text, ctx.obj["mode"], ctx.obj["scope"], ctx.obj["network"], signal_type, ghost, priority_name,
    )


# ── 共享解析 / 输出 ──────────────────────────────────


def _resolve(ctx: dict, ghost: str | None) -> tuple[Host, str] | None:
    """Build sealed env + host, validate the requested ghost.

    Returns (host, ghost_name) on success, or None after printing a listing / error.
    """
    env = Environment(
        mode=ctx["mode"],
        ghost=ghost,
        scope=ctx["scope"],
        network=ctx["network"],
    )
    env.seal()
    host = Host(env=env)

    available = {}
    for _path, meta in host.project.ghosts():
        if isinstance(meta, Exception):
            continue
        available[meta.name()] = meta

    if not available:
        click.echo("No ghosts found in workspace.")
        click.echo("Place a GhostMeta instance in MOSS/ghosts/ to register one.")
        return None

    if ghost is None:
        click.echo("Available ghosts:\n")
        for name, meta in available.items():
            click.echo(f"  {click.style(name, fg='green', bold=True)} — {meta.prototype()}")
            click.echo(f"    {meta.description().split(chr(10))[0][:100]}")
        click.echo(f"\nRun: {click.style('moss-ghost run <name>', fg='cyan')}")
        return None

    if ghost not in available:
        click.echo(f"Ghost '{ghost}' not found. Available: {', '.join(available.keys())}")
        return None

    return host, ghost


def _print_env_header(host: Host) -> None:
    """打印环境可暴露信息表头 — 对齐 TUI welcome() 的 cell info + env config."""
    env = host.env
    click.echo("== Current Cell Info ==")
    for k, v in (
        ("address", env.this_cell_address),
        ("mode", env.mode_name),
        ("ghost", env.ghost_name),
        ("network", env.network),
        ("scope", env.network_scope),
        ("project_id", env.project_id),
    ):
        click.echo(f"  {k:<12} {v}")
    click.echo("")
    click.echo("== Environment Configuration ==")
    for k, v in env.dump_cell_env(with_os_env=False).items():
        click.echo(f"  {k:<12} {v}")
    click.echo(f"  {'SELF_PID':<12} {os.getpid()}")
    click.echo("")


_TOOL_DETAIL_KEYS = ("description", "desc")
_FILE_TOOL_NAMES = frozenset({"read", "edit", "write"})


def _dsh_tool_detail(data: dict) -> str:
    """Display-only detail for one dsh tool/call payload — never goes on the bus.

    dsh's read / edit / write carry no description argument; dsh's own tool UI
    summarises them by file_path. Show that short path here, at the terminal
    surface only, where it helps a reader without leaking argument text to a screen.
    """
    name = str(data.get("name") or "")
    args = data.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            return ""
    if not isinstance(args, dict):
        return ""
    for key in _TOOL_DETAIL_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())[:60]
    if name in _FILE_TOOL_NAMES:
        for key in ("path", "file_path"):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                value = value.strip()
                try:
                    rel = os.path.relpath(value)
                except ValueError:
                    rel = ""
                return rel if rel and not rel.startswith("..") else (
                    os.path.basename(value.rstrip("/")) or value
                )
    return ""


def _item_time(item: OutputItem, payload: dict | None = None) -> str:
    """Local HH:MM:SS header stamp — the event's own time when it carries one."""
    if payload is not None and isinstance(payload.get("time"), (int, float)):
        return datetime.fromtimestamp(payload["time"] / 1000).strftime("%H:%M:%S")
    if item.messages:
        created = getattr(item.messages[0].meta, "created", None)
        if created is not None:
            return created.astimezone().strftime("%H:%M:%S")
    return datetime.now().strftime("%H:%M:%S")


def _print_output_item(item: OutputItem) -> None:
    text = item.messages_string()
    log = item.log
    if not text and not log:
        return
    # A ghost-event item is the GhostEvent JSON. Print its one-line event + content
    # instead of the whole envelope: the raw JSON stays on the item for tools that read it.
    if item.role == "ghost-event" and text.lstrip().startswith("{"):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            name = payload.get("event") or "ghost-event"
            content = payload.get("content") or ""
            envelope = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
            if name in ("ghost/tool/call", "dsh/tool/call", "ghost/tool/result", "dsh/tool/result") and ":" not in content:
                data = envelope.get("data") if isinstance(envelope.get("data"), dict) else {}
                detail = _dsh_tool_detail(data)
                if detail:
                    content = f"{content}: {detail}" if content else detail
            click.echo(
                f"{_item_time(item, envelope)} [ghost-event] {name}"
                + (f": {content}" if content else "")
            )
            return
    stamp = _item_time(item)
    if log:
        click.echo(f"{stamp} [{item.role}] {log}")
    else:
        click.echo(f"{stamp} [{item.role}] ---")
    if text:
        click.echo(text)


async def _output_printer(queue: janus.Queue) -> None:
    while True:
        item = await queue.async_q.get()
        if item is None:
            return
        _print_output_item(item)


def _run_ghost_headless(ghost_runtime, main: Callable[[], Awaitable[None]]) -> None:
    """Headless: asyncio.run(main()) with SIGINT/SIGTERM → ghost_runtime.close().

    close() 只同步置 moss_runtime 的 closing event (thread-safe); 真正的收尾由
    main() 的 ``async with ghost_runtime: await moss.wait_close()`` 完成 — close 后
    wait_close 返回 → async with 退出 → ghost.__aexit__ 反卷 (含 dsh launcher)。

    信号必须留痕: 它是"引擎为什么停"的两条静默路径之一 (另一条是内部直接调 close),
    不留痕则一次意外停摆与一次人为重启在日志里完全同形 (2026-10-13 11:37 的判据)。
    """
    def handler(signum, _frame):
        ghost_runtime.moss.logger.info(
            "received signal %s (%s) — closing the ghost runtime",
            signal.Signals(signum).name, signum,
        )
        ghost_runtime.close()
    prev_int = signal.signal(signal.SIGINT, handler)
    prev_term = signal.signal(signal.SIGTERM, handler)
    try:
        asyncio.run(main())
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


# ── 三个交互面 ──────────────────────────────────────


def _run_tui(host: Host, ghost_name: str, ctx: dict) -> None:
    click.echo(
        f"Starting Ghost TUI for [{ghost_name}] in [{ctx['mode']}] mode, "
        f"scope: [{ctx['scope']}]"
    )
    from ghoshell_moss.host.tui_entries.ghost_ui import GhostTUI

    speech, listen = voice_flags(ctx["voice"])
    ui = GhostTUI(host=host, speech=speech, listen=listen)
    ui.run()
    _raise_shutdown_code(getattr(ui, "runtime", None))


def _run_output(host: Host, ghost_name: str, ctx: dict) -> None:
    _print_env_header(host)
    speech, listen = voice_flags(ctx["voice"])
    ghost_runtime = host.run_ghost(ghost_name, speech=speech, listen=listen)
    queue: janus.Queue = janus.Queue()

    async def _main() -> None:
        printer = asyncio.create_task(_output_printer(queue))
        try:
            # 启动前注册回调 — GhostRuntime 缓冲, __aenter__ (matrix 就绪后) 优先装线,
            # 从而捕获 ghost __aenter__ (stubs sync / dsh 启动) 发出的 output.
            ghost_runtime.on_output(
                lambda item: queue.sync_q.put_nowait(item)
            )
            async with ghost_runtime:
                await ghost_runtime.moss.wait_close()
        finally:
            queue.sync_q.put_nowait(None)
            printer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await printer

    _run_ghost_headless(ghost_runtime, _main)
    _raise_shutdown_code(ghost_runtime)


def _run_log(host: Host, ghost_name: str, ctx: dict) -> None:
    import logging

    from ghoshell_moss.core.helpers.logger import get_console_logger

    _print_env_header(host)
    get_console_logger(logging.INFO)
    speech, listen = voice_flags(ctx["voice"])
    ghost_runtime = host.run_ghost(ghost_name, speech=speech, listen=listen)
    ghost_runtime.moss.matrix.logger.info(
        "MOSS ghost log mode running (ghost=%s mode=%s scope=%s network=%s)",
        ghost_name, ctx["mode"], ctx["scope"], ctx["network"],
    )

    async def _main() -> None:
        async with ghost_runtime:
            await ghost_runtime.moss.wait_close()

    _run_ghost_headless(ghost_runtime, _main)
    _raise_shutdown_code(ghost_runtime)


# ── send: 输入注入 ──────────────────────────────────


_LOGOS_OBSERVE_TIMEOUT = 30.0
"""观测 logos 的超时上限 — 兜底不发语音的 signal (aside / 纯 interrupt)。"""


def _send_signal(
        text: str,
        mode: str,
        scope: str,
        network: str,
        signal_type: str,
        ghost: str,
        priority_name: str | None,
) -> None:
    """Inject a text signal to a running Ghost, then stream its logos response.

    signal_type 决定发哪种 signal, 一一对应现成的 nucleus:
    input → InputSignalNucleus, notify → NotifyNucleus,
    interrupt → InterruptNucleus, aside → AsideNucleus,
    knock → KnockNucleus.

    Signal key 是 scope 级 (MOSS/matrix/scopes/{scope}/signals), 但 logos key 是
    session_scope 级 (含 ghost 名), 所以观测 logos 必须传 ghost 对齐订阅 key。
    """
    env = Environment(mode=mode, ghost=ghost, scope=scope, network=network)
    env.seal()
    matrix = Matrix.new("ghost-send", persist=False, env=env)

    async def _send() -> None:
        async with matrix:
            session = matrix.session
            stream = session.get_stream(f"{Session.LOGOS_KEY}/{session.session_scope}")
            # 先订阅 (async with 进入即 declare_subscriber 就绪), 再发信号,
            # 避免 zenoh 无历史导致漏掉最早期的 logos delta.
            async with stream:
                _emit_signal(session, text, signal_type, priority_name)
                try:
                    async with asyncio.timeout(_LOGOS_OBSERVE_TIMEOUT):
                        async for sample in stream:
                            delta = sample.payload.decode('utf-8')
                            if delta == Session.LOGOS_END:
                                break
                            sys.stdout.write(delta)
                            sys.stdout.flush()
                except TimeoutError:
                    pass
        sys.stdout.write('\n')

    asyncio.run(_send())


def _emit_signal(session: Session, text: str, signal_type: str, priority_name: str | None) -> None:
    priority = Priority[priority_name.upper()] if priority_name else None
    if signal_type == "input":
        session.add_input_signal(text, priority=priority)
    elif signal_type == "notify":
        session.add_signal(new_notify_signal(text, priority=priority))
    elif signal_type == "knock":
        session.add_signal(new_knock_signal(text, priority=priority))
    elif signal_type == "interrupt":
        session.add_signal(new_interrupt_signal(text))
    else:  # aside
        session.add_signal(new_aside_signal(text, priority=priority))


if __name__ == "__main__":
    ghost_run_main()
