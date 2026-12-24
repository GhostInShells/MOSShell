"""``moss gateway`` — serve, discover and call matrix RPC services over HTTP.

- ``serve`` — start a gateway for this workspace (HTTP + JSON-RPC 2.0). Prefer the
  ``nodes/system/gateway`` node when a runtime exists; this is the bare local script.
- ``services`` — list the RPC services a running gateway exposes. Pure HTTP: reads
  the workspace discovery entry (``runtime/cache/gateway.yml``), never boots Matrix.
- ``call`` — send one JSON-RPC 2.0 request to ``type/name`` method. Same: HTTP only.
"""

from __future__ import annotations

import asyncio
import json
from typing import Optional

import typer

from .utils import echo, print_error, print_info, print_simple_table

gateway_app = typer.Typer(
    name="gateway",
    help="Matrix gateway — expose matrix RPC services over HTTP (JSON-RPC 2.0).",
    no_args_is_help=True,
)


def _environment():
    from ghoshell_moss.core.blueprint.environment import Environment
    return Environment.discover()


def _client():
    from ghoshell_moss.gateway.client import GatewayClient, GatewayUnavailable

    env = _environment()
    try:
        return GatewayClient.discover(env)
    except GatewayUnavailable as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from None


@gateway_app.command(name="serve")
def serve(
        host: str = typer.Option("127.0.0.1", "--host", help="HTTP bind host"),
        port: int = typer.Option(8790, "--port", help="HTTP bind port"),
):
    """Start a gateway for this workspace (loopback HTTP + JSON-RPC 2.0)."""
    from ghoshell_moss.core.blueprint.matrix import Matrix
    from ghoshell_moss.gateway.server import GatewayServer

    async def _run(matrix) -> None:
        server = GatewayServer(matrix, host=host, port=port)
        url = await server.start()
        print_info(f"gateway serving at {url}")
        try:
            await matrix.wait_closed()
        finally:
            await server.stop()

    try:
        Matrix.discover().run(_run)
    except RuntimeError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from None


@gateway_app.command(name="services")
def services(
        target: Optional[str] = typer.Argument(
            None, help="Optional filter: service type, or type/name",
        ),
        project_id: Optional[str] = typer.Option(
            None, "--project-id",
            help="Only services of this project (default: the current workspace project)",
        ),
        as_json: bool = typer.Option(False, "--json", help="Print raw JSON"),
):
    """List the RPC services exposed by the workspace gateway."""
    env = _environment()
    client = _client()
    project = project_id if project_id is not None else env.project_id
    service_type, name = _parse_filter(target)
    try:
        items = client.services(project_id=project, type=service_type, name=name)
    except Exception as exc:  # noqa: BLE001 — CLI reports the failure as a message
        print_error(str(exc))
        raise typer.Exit(code=1) from None
    if as_json:
        echo(json.dumps(items, ensure_ascii=False, indent=2))
        return
    if not items:
        print_info("no services exposed by this gateway")
        return
    rows = []
    for item in items:
        methods = ", ".join(sorted((item.get("methods") or {}).keys()))
        rows.append([
            f'{item.get("type", "")}/{item.get("name", "")}',
            methods or "—",
            item.get("description", ""),
            item.get("address", ""),
        ])
    print_simple_table(rows, headers=["Service", "Methods", "Description", "Address"])


@gateway_app.command(name="call")
def call(
        address: str = typer.Argument(..., help="Service address: type/name"),
        method: str = typer.Argument(..., help="Method name (as in /services/)"),
        params: Optional[str] = typer.Argument(None, help="JSON object of params"),
        project_id: Optional[str] = typer.Option(
            None, "--project-id", hidden=True,
            help="Disambiguate same-named services in one scope (default: current project)",
        ),
        as_json: bool = typer.Option(False, "--json", help="Print raw JSON result"),
):
    """Send one JSON-RPC 2.0 request to a gateway service."""
    from ghoshell_moss.gateway.client import GatewayError, parse_address

    env = _environment()
    client = _client()
    try:
        parse_address(address)
    except ValueError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from None
    payload = None
    if params:
        try:
            payload = json.loads(params)
        except json.JSONDecodeError as exc:
            print_error(f"params is not valid JSON: {exc}")
            raise typer.Exit(code=1) from None
        if not isinstance(payload, dict):
            print_error("params must be a JSON object")
            raise typer.Exit(code=1) from None
    project = project_id if project_id is not None else env.project_id
    try:
        result = client.call(address, method, payload, project_id=project)
    except GatewayError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from None
    except Exception as exc:  # noqa: BLE001 — CLI reports the failure as a message
        print_error(str(exc))
        raise typer.Exit(code=1) from None
    echo(json.dumps(result, ensure_ascii=False, indent=2))


def _parse_filter(target: str | None) -> tuple[str | None, str | None]:
    if not target:
        return None, None
    text = target.strip('/')
    if '/' in text:
        service_type, name = text.split('/', 1)
        return service_type, name
    return text, None
