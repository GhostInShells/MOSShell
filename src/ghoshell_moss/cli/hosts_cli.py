"""Hosts CLI — the scope-less host bus inside one network.

``moss hosts list`` lists hosts online in the current network (any scope); ``send``
posts a message to a host's inbox; ``subscribe`` prints messages arriving in this
host's inbox. All three only open a zenoh session using the workspace's network
metadata — they never boot a matrix runtime. A host address is
``<project_id>|<host_name>``.
"""

from __future__ import annotations

import asyncio
import sys

import typer

from ghoshell_moss.cli.utils import echo, print_error, print_success

hosts_app = typer.Typer(
    name="hosts",
    help="The scope-less host bus — list / send / subscribe across scopes of one network.",
    no_args_is_help=True,
)


def _discover_hosts():
    from ghoshell_moss.core.blueprint.host import NetworkHosts

    return NetworkHosts.discover()


@hosts_app.command("list")
def list_hosts():
    """List the hosts online on this network's host bus (every scope)."""
    from ghoshell_moss.core.blueprint.host import HostTarget

    async def _run():
        async with _discover_hosts() as hosts:
            return hosts.target, await hosts.list()

    try:
        self_target, targets = asyncio.run(_run())
    except KeyboardInterrupt:
        return
    except Exception as error:
        print_error(f"hosts list failed: {error}")
        raise typer.Exit(code=1)

    if not targets:
        echo("no hosts online")
        return
    for target in targets:
        if target == self_target:
            echo(f"{target}  (self)")
        else:
            echo(str(target))


@hosts_app.command("send")
def send(
        target: str = typer.Argument(..., help="Destination host address: <project_id>|<host_name>."),
        text: str = typer.Argument(None, help="Message text; `-` or omitted reads stdin."),
        protocol: str = typer.Option("jsonl", "--protocol", help="Wire protocol: jsonl | text."),
):
    """Send one message to a host's inbox."""
    if text is None or text == "-":
        text = sys.stdin.read()
    if not text:
        print_error("empty message — pass text or write it to stdin.")
        raise typer.Exit(code=1)

    async def _run() -> None:
        async with _discover_hosts() as hosts:
            message = await hosts.send(target, text, protocol=protocol)
            print_success(f"sent to {message.receiver} ({len(message.text)} chars)")

    try:
        asyncio.run(_run())
    except ValueError as error:
        print_error(str(error))
        raise typer.Exit(code=1)
    except Exception as error:
        print_error(f"hosts send failed: {error}")
        raise typer.Exit(code=1)


@hosts_app.command("subscribe")
def subscribe(
        all: bool = typer.Option(
            False, "--all", help="Receive every host's inbox on the bus, not only this host's.",
        ),
        protocol: str = typer.Option("jsonl", "--protocol", help="Wire protocol: jsonl | text."),
):
    """Listen on the host bus (own inbox by default) and print messages as they arrive."""
    async def _run() -> None:
        async with _discover_hosts() as hosts:
            subscription = hosts.subscribe(protocol=protocol, all=all)
            print_success(
                f"subscribed: {hosts.target} — {hosts.network.name} "
                f"({'all inboxes' if all else 'own inbox'})"
            )
            try:
                async for message in subscription:
                    sender = message.sender or "?"
                    echo(f"[{message.ts:.0f}] {sender} -> {message.receiver}: {message.text}")
            finally:
                await subscription.close()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        return
    except Exception as error:
        print_error(f"hosts subscribe failed: {error}")
        raise typer.Exit(code=1)
