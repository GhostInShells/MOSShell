"""MOSS node cell entry point — os/shell.

Start:  moss nodes run nodes/os/shell
Debug:  python main.py
Port:   --port N, else MOSS_SHELL_PORT, else an ephemeral port (0)

One process, two faces over one state machine: the channel (the model's control
surface, projected onto the network) and the web surface (the human's sessions,
approval cards, input ledger and emergency stops).  The node is deliberately not
wired into any mode — a shell can ssh anywhere, so a human runs it explicitly.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR / "src"))

from ghoshell_moss.core.blueprint.matrix import Matrix  # noqa: E402
from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer  # noqa: E402

from ghoshell_shell.channel import build_shell_channel  # noqa: E402
from ghoshell_shell.core import ShellCore  # noqa: E402
from ghoshell_shell.surface import ShellSurface  # noqa: E402

_INDEX_HTML = _NODE_DIR / "index.html"
HOST = "127.0.0.1"


def resolve_port() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--port", type=int, default=0)
    args, _ = parser.parse_known_args()
    if args.port:
        return args.port
    return int(os.getenv("MOSS_SHELL_PORT", "0"))


async def main(matrix: Matrix) -> None:
    surface_holder: dict[str, ShellSurface] = {}
    core = ShellCore(
        project_home=matrix.project_home,
        runtime_dir=matrix.home / "runtime",
        signaler=matrix.send_signal_to_ghost,
        url_getter=lambda: surface_holder["s"].url if "s" in surface_holder else "",
    )
    surface = ShellSurface(
        core, host=HOST, port=resolve_port(), html_path=_INDEX_HTML,
    )
    surface_holder["s"] = surface
    core.broadcast = surface.broadcast
    channel = build_shell_channel(core)

    await surface.start()
    print(f"[shell] sessions at {surface.url} — project {matrix.project_home}", flush=True)
    server = await WebViewServer.serve(
        matrix,
        WebViewDeclaration(
            url=surface.url,
            title="shell",
            description="persistent terminal sessions — you approve each open, then watch it run",
            icon="terminal",
        ),
    )
    # awaiting/action conditions: an approval card or an active waiting session
    # lifts the tile; we keep it simple and mark it awaiting while an approval
    # is pending.
    def _sync(_=None) -> None:
        pending = [s for s in core.sessions.values() if s.state == "pending_approval"]
        if pending:
            server.set_awaiting(
                description=f"shell approval pending: {pending[0].name}",
                url=surface.url,
            )
        else:
            server.clear_awaiting()

    # light polling keeps the webview condition honest without hooking every mutation
    async def _poll() -> None:
        import asyncio
        while True:
            _sync()
            await asyncio.sleep(1.0)

    import asyncio
    asyncio.create_task(_poll())
    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
