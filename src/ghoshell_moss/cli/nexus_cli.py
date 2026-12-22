"""Nexus CLI — local, scope-isolated MOSS runtime servers driven over HTTP.

``moss nexus serve <name>`` starts a nexus: a MOSS runtime in its own temp network scope
(never mixed into the main net) whose main channel is ``matrix`` (mesh + nodes), serving a
small HTTP API on 127.0.0.1. The name -> url mapping lives in the workspace registry
(``runtime/cache/nexus/<name>.json``), so every other command addresses the nexus by name.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import signal
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from xml.sax.saxutils import quoteattr

import typer

from ghoshell_moss.cli.utils import echo, print_error, print_info, print_success

nexus_app = typer.Typer(
    name="nexus",
    help="Nexus — a local, scope-isolated MOSS runtime served over HTTP.",
    no_args_is_help=True,
)

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

_NODES_ROOTS_ENV = "MOSS_NEXUS_NODES_ROOTS"


# ---------------------------------------------------------------------------
# registry + HTTP helpers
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


def _call(
        entry: dict,
        method: str,
        path: str,
        *,
        body: str = "",
        params: dict | None = None,
        token: str = "",
) -> dict:
    """One HTTP call to a nexus; always returns a JSON dict (errors become ``ok: false``)."""
    url = str(entry.get("url", "")).rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    headers: dict[str, str] = {}
    if token:
        headers["X-Nexus-Token"] = token
    data = body.encode("utf-8") if body else None
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request) as response:
            raw = response.read().decode("utf-8", "replace")
            return json.loads(raw) if raw else {"ok": True}
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", "replace")
        try:
            return json.loads(raw)
        except Exception:
            return {"ok": False, "error": f"HTTP {error.code}: {raw[:200]}"}
    except urllib.error.URLError as error:
        return {"ok": False, "error": f"cannot reach nexus: {error}"}


def _emit(resp: dict) -> None:
    if not resp or not resp.get("ok"):
        print_error((resp or {}).get("error") or "nexus call failed")
        text = (resp or {}).get("text")
        if text:
            echo(text)
        raise typer.Exit(code=1)
    text = resp.get("text")
    if text:
        echo(text)


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

@nexus_app.command("serve")
def serve(
        name: str = typer.Argument(..., help="nexus name — its cell name and registry key."),
        scope: str = typer.Option(
            "", "--scope",
            help="Network scope to pin; empty = a fresh temp scope `<name>-<uid6>` (never mixed into the main net).",
        ),
        nodes_path: list[str] = typer.Option(
            None, "--nodes-path",
            help="Node discovery root for this nexus's `nodes` channel (repeatable); empty = project defaults.",
        ),
        token: str = typer.Option(
            "", "--token",
            help="Require this token on every request (6 chars suggested); printed as the first stdout line.",
        ),
        host: str = typer.Option("127.0.0.1", "--host", help="HTTP listen address."),
):
    """Start a nexus — a local, scope-isolated MOSS runtime on HTTP.

    Run it as a background job (your harness's background job, not `nohup ... &`).
    Once ready it prints its url; the workspace registry maps `name -> url` so
    `moss nexus send/observe/facade` can address it by name. Exits on SIGTERM or
    `moss nexus exit <name>`.
    """
    from ghoshell_moss.core.blueprint.cell import short_uid
    from ghoshell_moss.core.blueprint.environment import Environment
    from ghoshell_moss.nexus.registry import NexusRegistry
    from ghoshell_moss.nexus.server import NexusServer

    if not _NAME_RE.fullmatch(name):
        print_error(f"invalid nexus name {name!r} (allowed: letters, digits, '_', '.', '-').")
        raise typer.Exit(code=1)

    base = Environment.discover()
    nexus_scope = (scope or "").strip() or f"{name}-{short_uid()}"
    env = Environment(
        workspace=base.workspace_path,
        project=base.project_path,
        mode=base.mode_name or None,
        network=base.network or None,
        scope=nexus_scope,
    )
    env.seal()

    registry = NexusRegistry(env.workspace_path)
    existing = registry.read(name)
    if existing is not None and NexusRegistry.is_alive(existing.get("pid")):
        print_error(
            f"nexus {name!r} is already running (pid {existing.get('pid')}, url {existing.get('url')})."
        )
        raise typer.Exit(code=1)

    roots: list[Path] = [Path(raw).expanduser().resolve() for raw in (nodes_path or [])]
    if not roots:
        raw_roots = os.environ.get(_NODES_ROOTS_ENV, "").strip()
        if raw_roots:
            roots = [
                Path(part).expanduser().resolve()
                for part in raw_roots.split(os.pathsep) if part.strip()
            ]

    server = NexusServer(env=env, name=name, roots=roots or None, token=token, host=host)

    async def _run() -> None:
        async with server:
            registry.write(name, {
                "name": name,
                "url": server.url,
                "pid": os.getpid(),
                "scope": env.network_scope,
                "cell": server.cell_address,
                "token_required": bool(token),
            })
            if token:
                echo(token)
            print_success(
                f"[nexus] {name} ready — {server.url}  scope={env.network_scope}  cell={server.cell_address}"
            )
            print_info(
                f"[nexus] send: moss nexus send {name} '<ctml>'  ·  observe: moss nexus observe {name}"
            )
            try:
                await server.wait_closed()
            finally:
                registry.remove(name)

    prev_term = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, prev_term)


# ---------------------------------------------------------------------------
# send / observe / interrupt / facade / exit / list
# ---------------------------------------------------------------------------

@nexus_app.command("send")
def send(
        name: str = typer.Argument(..., help="nexus name."),
        ctml: str = typer.Argument(..., help="One complete CTML unit to interpret."),
        until: str = typer.Option(
            "stopped", "--until",
            help="How far to wait: compiled | stopped (all tasks done) | observed (always_observe done).",
        ),
        token: str = typer.Option("", "--token", help="Token, when serve used --token."),
):
    """Send one CTML unit to the nexus and print the resulting observation."""
    entry = _resolve_entry(name)
    resp = _call(entry, "POST", "/ctml", body=ctml, params={"until": until}, token=token)
    _emit(resp)


@nexus_app.command("observe")
def observe(
        name: str = typer.Argument(..., help="nexus name."),
        token: str = typer.Option("", "--token", help="Token, when serve used --token."),
):
    """Wait for the nexus's next observation frame and print it."""
    entry = _resolve_entry(name)
    resp = _call(entry, "POST", "/observe", token=token)
    _emit(resp)


@nexus_app.command("interrupt")
def interrupt(
        name: str = typer.Argument(..., help="nexus name."),
        token: str = typer.Option("", "--token", help="Token, when serve used --token."),
):
    """Clear the nexus's running track (interrupt)."""
    entry = _resolve_entry(name)
    resp = _call(entry, "POST", "/interrupt", token=token)
    _emit(resp)


@nexus_app.command("facade")
def facade(
        name: str = typer.Argument(..., help="nexus name."),
        path: str = typer.Argument(
            "", help="Channel path; empty = every channel's path + description.",
        ),
        token: str = typer.Option("", "--token", help="Token, when serve used --token."),
):
    """Read the nexus's channel facade — an outline, or one channel subtree's full facade."""
    entry = _resolve_entry(name)
    params = {"path": path} if path else None
    resp = _call(entry, "GET", "/facade", params=params, token=token)
    _emit(resp)


@nexus_app.command("exit")
def exit_nexus(
        name: str = typer.Argument(..., help="nexus name."),
        token: str = typer.Option("", "--token", help="Token, when serve used --token."),
):
    """Ask a nexus to shut down."""
    entry = _resolve_entry(name)
    resp = _call(entry, "POST", "/shutdown", token=token)
    _emit(resp)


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
        echo(f"{name}\t{entry.get('url', '')}\tpid={entry.get('pid', '?')}\t{state}\tscope={entry.get('scope', '')}")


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
    """Run a node inside a nexus (delegates to the nexus's `matrix.nodes:run`).

    The node lives in the nexus's scope and node manager; exiting the nexus stops it.
    Extra argv after `--` is passed to the node as its extra args.
    """
    entry = _resolve_entry(nexus)
    extra = list(ctx.args)
    attributes = [f"target={quoteattr(target)}"]
    if extra:
        attributes.append(f"extra_args={quoteattr(shlex.join(extra))}")
    ctml = f"<matrix.nodes:run {' '.join(attributes)}/>"
    resp = _call(entry, "POST", "/ctml", body=ctml, token=token)
    _emit(resp)
