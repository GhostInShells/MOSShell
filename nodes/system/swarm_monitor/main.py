"""Swarm monitor node — a read-only web view of every live hive and its agents.

Start:  moss nodes run nodes/system/swarm_monitor [-- --port N]
Debug:  python main.py [--port N]

The node hosts `SwarmMonitor` on its own matrix cell: discovery and the event flow come
through the service operator (kind ``rpc``, pub key ``event``), never through the
gateway. The page is announced as a webview, so the screen adopts it like any other.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR))

from ghoshell_moss.agents.blueprint.swarm_monitor import SwarmMonitor  # noqa: E402
from ghoshell_moss.core.blueprint.matrix import Matrix  # noqa: E402
from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer  # noqa: E402

from monitor_surface import MonitorSurface  # noqa: E402

HOST = "127.0.0.1"
DEFAULT_PORT = int(os.getenv("MOSS_SWARM_MONITOR_PORT", "0"))
POLL_INTERVAL = float(os.getenv("MOSS_SWARM_MONITOR_POLL", "3.0"))
_INDEX_HTML = _NODE_DIR / "index.html"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args, _ = parser.parse_known_args(argv)
    return args


async def main(matrix: Matrix) -> None:
    args = _parse_args(sys.argv[1:])
    monitor = SwarmMonitor(
        lambda: matrix.service_operator(),
        poll_interval=POLL_INTERVAL,
        logger=matrix.logger,
    )
    surface = MonitorSurface(
        host=HOST,
        port=args.port,
        html_path=_INDEX_HTML,
        get_state=monitor.snapshot,
    )
    await surface.start()
    await monitor.start()

    def _on_update() -> None:
        asyncio.create_task(surface.broadcast({"type": "state", **monitor.snapshot()}))

    dispose = monitor.on_update(_on_update)
    await WebViewServer.serve(
        matrix,
        WebViewDeclaration(
            url=surface.url,
            title="swarm monitor",
            description="every live hive and its agents, with the event flow",
            icon="swarm",
        ),
    )
    print(f"[swarm_monitor] {surface.url}", flush=True)
    try:
        await matrix.wait_closed()
    finally:
        dispose()
        await monitor.stop()
        await surface.stop()


if __name__ == "__main__":
    Matrix.discover().run(main)
