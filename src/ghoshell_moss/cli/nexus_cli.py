"""Nexus CLI — local, scope-isolated MOSS runtimes addressed by name.

``moss nexus serve <name> <room>`` starts a nexus: a MOSS runtime in a derived network
scope (``<parent_scope>--<name>``, never mixed into the main net) whose main channel is
``matrix`` (mesh + nodes); it runs its own mindflow and posts interpretation results and
attention moments into the messagebox ``room``. ``moss nexus interpret <name> <ctml>``
queues a CTML unit through the runtime's loopback control port and returns immediately.

The name -> control port map lives in the workspace registry (``runtime/cache/nexus/<name>.json``).
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import signal
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

import typer

from ghoshell_moss.cli.utils import echo, print_error, print_info, print_success

nexus_app = typer.Typer(
    name="nexus",
    help="Nexus — a local, scope-isolated MOSS runtime addressed by name.",
    no_args_is_help=True,
)

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

_NODES_ROOTS_ENV = "MOSS_NEXUS_NODES_ROOTS"


# ---------------------------------------------------------------------------
# registry + control-port helpers
# ---------------------------------------------------------------------------

def _discover_env():
    from ghoshell_moss.core.blueprint.environment import Environment

    return Environment.discover()


def _registry():
    from ghoshell_moss.nexus.registry import NexusRegistry

    return NexusRegistry(_discover_env().workspace_path)


def _resolve_entry(name: str) -> dict:
    """Look up a live nexus entry by name; exit cleanly when missing or stale."""
    from ghoshell_moss.nexus.registry import NexusRegistry

    registry = _registry()
    entry = registry.read(name)
    if entry is None:
        print_error(f"nexus {name!r} not found (no entry in {registry.directory}).")
        raise typer.Exit(code=1)
    if not NexusRegistry.is_alive(entry.get("pid")):
        print_error(f"nexus {name!r} is stale (pid {entry.get('pid')} is not alive).")
        raise typer.Exit(code=1)
    return entry


def _send_interpret(entry: dict, ctml: str, *, interrupt: bool = False, token: str = "") -> dict:
    from ghoshell_moss.nexus.wire import send_interpret_request

    return send_interpret_request(
        str(entry.get("host") or "127.0.0.1"),
        int(entry.get("port") or 0),
        ctml,
        interrupt=interrupt,
        token=token,
        timeout=10.0,
    )


def _emit_interpret(resp: dict, room: str = "") -> None:
    if not resp or not resp.get("ok"):
        print_error((resp or {}).get("error") or "nexus rejected the request")
        raise typer.Exit(code=1)
    pending = resp.get("pending")
    line = "accepted" + (f" (pending {pending})" if pending else "")
    if room:
        line += f" — results will be posted to {room}"
    echo(line)


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

@nexus_app.command("serve")
def serve(
        name: str = typer.Argument(..., help="nexus name — its cell name and registry key."),
        room: str = typer.Argument(
            ..., help="Messagebox room results and moments are posted to (a bare account address = its inbox).",
        ),
        scope: str = typer.Option(
            "", "--scope",
            help="Pin the nexus's network scope; empty = derived `<parent_scope>--<name>`.",
        ),
        nodes_path: list[str] = typer.Option(
            None, "--nodes-path",
            help="Node discovery root for this nexus's `nodes` channel (repeatable); empty = project defaults.",
        ),
        token: str = typer.Option(
            "", "--token",
            help="Require this token on every interpret request; printed as a line on stdout.",
        ),
):
    """Start a nexus — a scope-isolated MOSS runtime driven by `moss nexus interpret`.

    Run it as a background job (your harness's background job, not `nohup ... &`).
    The runtime lives in a derived scope `<parent_scope>--<name>`; every interpretation
    result and every attention moment lands in the messagebox `room` (read it there: unread
    notice, `wait`, `read`). Exits on SIGTERM or `moss nexus exit <name>`; the workspace
    registry maps `name -> 127.0.0.1:<control port>`.
    """
    from ghoshell_moss.core.blueprint.message_bus import resolve_room_address
    from ghoshell_moss.nexus.bridge import NexusBridge
    from ghoshell_moss.nexus.registry import NexusRegistry

    if not _NAME_RE.fullmatch(name):
        print_error(f"invalid nexus name {name!r} (allowed: letters, digits, '_', '.', '-').")
        raise typer.Exit(code=1)

    base = _discover_env()
    registry = NexusRegistry(base.workspace_path)
    existing = registry.read(name)
    if existing is not None and NexusRegistry.is_alive(existing.get("pid")):
        print_error(
            f"nexus {name!r} is already running (pid {existing.get('pid')}, port {existing.get('port')})."
        )
        raise typer.Exit(code=1)

    try:
        resolved_room = resolve_room_address(room)
    except Exception as error:
        print_error(f"invalid room {room!r}: {error}")
        raise typer.Exit(code=1)

    roots: list[Path] = [Path(raw).expanduser().resolve() for raw in (nodes_path or [])]
    if not roots:
        raw_roots = os.environ.get(_NODES_ROOTS_ENV, "").strip()
        if raw_roots:
            roots = [
                Path(part).expanduser().resolve()
                for part in raw_roots.split(os.pathsep) if part.strip()
            ]

    bridge = NexusBridge(
        env=base,
        name=name,
        room=resolved_room,
        roots=roots or None,
        token=token,
        scope=scope.strip(),
    )

    async def _run() -> None:
        async with bridge:
            entry = bridge.entry or {}
            if token:
                echo(token)
            print_success(
                f"[nexus] {name} ready — 127.0.0.1:{entry.get('port')}  "
                f"scope={entry.get('scope')}  room={entry.get('room')}  cell={entry.get('cell')}"
            )
            print_info(f"[nexus] interpret: moss nexus interpret {name} '<ctml>'")
            await bridge.wait_closed()

    prev_term = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, prev_term)


# ---------------------------------------------------------------------------
# interpret / exit / list
# ---------------------------------------------------------------------------

@nexus_app.command("interpret")
def interpret(
        name: str = typer.Argument(..., help="nexus name."),
        ctml: str = typer.Argument(
            None, help="One CTML unit; omit (or `-`) to read it from stdin.",
        ),
        interrupt: bool = typer.Option(
            False, "--interrupt",
            help="Clear the nexus's running track before queueing this unit.",
        ),
        token: str = typer.Option("", "--token", help="Token, when serve used --token."),
):
    """Queue one CTML unit for the nexus's interpreter and return immediately (accept/rejected).

    The nexus runs queued units serially; each result arrives as a message in the serve
    `room` (read it through the messagebox). Without a positional CTML (or with `-`) the
    unit is read from stdin — a heredoc avoids shell quoting:

        moss nexus interpret <name> <<'EOF'
        <matrix.nodes:list/>
        EOF
    """
    entry = _resolve_entry(name)
    if ctml is None or ctml == "-":
        ctml = sys.stdin.read()
    if not ctml.strip():
        print_error("empty ctml — pass a CTML argument or write it to stdin.")
        raise typer.Exit(code=1)
    resp = _send_interpret(entry, ctml, interrupt=interrupt, token=token)
    _emit_interpret(resp, room=str(entry.get("room") or ""))


@nexus_app.command("exit")
def exit_nexus(
        name: str = typer.Argument(..., help="nexus name."),
):
    """Stop a nexus (SIGTERM to its serve process; the runtime child stops with it)."""
    entry = _resolve_entry(name)
    pid = int(entry.get("pid") or 0)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as error:
        print_error(f"cannot signal nexus {name!r} (pid {pid}): {error}")
        raise typer.Exit(code=1)
    print_success(f"nexus {name} shutting down")


@nexus_app.command("list")
def list_nexuses():
    """List every registered nexus in this workspace."""
    from ghoshell_moss.nexus.registry import NexusRegistry

    entries = _registry().list()
    if not entries:
        echo("No nexus registered.")
        return
    for name, entry in sorted(entries.items()):
        state = "alive" if NexusRegistry.is_alive(entry.get("pid")) else "stale"
        echo(
            f"{name}\t127.0.0.1:{entry.get('port', '?')}\tpid={entry.get('pid', '?')}\t{state}"
            f"\tscope={entry.get('scope', '')}\troom={entry.get('room', '')}"
        )


# ---------------------------------------------------------------------------
# nexus mcp / node — the same commands, scoped into one nexus's network
# ---------------------------------------------------------------------------

@nexus_app.command(
    "mcp",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def nexus_mcp(
        ctx: typer.Context,
        nexus: str = typer.Argument(..., help="nexus whose scope the MCP cell joins."),
        name: str = typer.Argument(..., help="MCP server / cell name (valid channel name)."),
):
    """Connect an MCP server into a nexus's scope (same as `moss mcp connect`, in that scope).

    Everything after `--` is the MCP server's stdio command line; without it, the
    saved `moss mcp add` config is used. Start it as a background job. The cell joins
    the nexus's `matrix.mesh` (its branch is the normalized address
    `node__mcp__<name>__<uid>` — the nexus's node manager did not spawn it).
    """
    from ghoshell_moss.cli.mcp_cli import run_mcp_connect
    from ghoshell_moss.core.blueprint.environment import Environment

    entry = _resolve_entry(nexus)
    scope = str(entry.get("scope") or "")
    base = _discover_env()
    env = Environment(
        workspace=base.workspace_path,
        project=base.project_path,
        mode=base.mode_name or None,
        network=base.network or None,
        scope=scope or None,
    )
    env.seal()
    run_mcp_connect(name, list(ctx.args), env=env)


@nexus_app.command(
    "node",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def nexus_node(
        ctx: typer.Context,
        nexus: str = typer.Argument(..., help="nexus name."),
        target: str = typer.Argument(..., help="Node target path (as `moss nodes list` prints it)."),
        token: str = typer.Option("", "--token", help="Token, when serve used --token."),
):
    """Run a node inside a nexus (interprets `<matrix.nodes:run .../>` in the nexus).

    The node lives in the nexus's scope and node manager; exiting the nexus stops it.
    Extra argv after `--` is passed to the node as its extra args.
    """
    entry = _resolve_entry(nexus)
    extra = list(ctx.args)
    attributes = [f"target={quoteattr(target)}"]
    if extra:
        attributes.append(f"extra_args={quoteattr(shlex.join(extra))}")
    ctml = f"<matrix.nodes:run {' '.join(attributes)}/>"
    resp = _send_interpret(entry, ctml, token=token)
    _emit_interpret(resp, room=str(entry.get("room") or ""))
