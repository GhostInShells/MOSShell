"""Swarm monitor node — a read-only web view of every live hive and its agents.

Start:  moss nodes run nodes/system/swarm_monitor [-- --port N]
Debug:  python main.py [--port N]

The node hosts `SwarmMonitor` on its own matrix cell: discovery and the event flow come
through the service operator (kind ``rpc``, pub key ``event``), never through the
gateway. The page is announced as a webview, so the screen adopts it like any other.

Besides the snapshot, the surface exposes two on-demand reads for the drawer:

- ``/api/hive?name=`` — the hive's own declaration (workspaces / presets), queried from
  the same ``agent_swarm`` RPC service the monitor discovered;
- ``/api/ground?path=`` — the nearest ``GROUND.md`` at or above a directory inside the
  project home (the same cognitive-field convention the terminal node uses).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR))

from ghoshell_moss.agents.blueprint.swarm import SWARM_SERVICE_TYPE  # noqa: E402
from ghoshell_moss.agents.blueprint.swarm_monitor import SwarmMonitor  # noqa: E402
from ghoshell_moss.core.blueprint.matrix import Matrix  # noqa: E402
from ghoshell_moss.gateway.rpc import RPC_KIND, RpcDeclaration  # noqa: E402
from ghoshell_moss.ground import DefaultGroundSet  # noqa: E402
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


def _hive_detail_reader(matrix: Matrix):
    """Query one hive's own ``info`` through the service operator (read-only)."""

    async def get_hive_detail(name: str):
        if not name:
            return None
        operator = await matrix.service_operator()
        metas = await operator.get_all_services()
        target = None
        for meta in metas:
            if meta.get("kind") != RPC_KIND:
                continue
            try:
                declaration = RpcDeclaration.model_validate(meta.get("data") or {})
            except Exception:  # noqa: BLE001
                continue
            if declaration.type == SWARM_SERVICE_TYPE and declaration.name == name:
                target = meta
                break
        if target is None:
            return None
        replies = await operator.get(RPC_KIND, "info", b"{}", target)
        if not replies:
            return None
        try:
            envelope = json.loads(replies[0]["payload"])
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(envelope, dict) or not envelope.get("ok"):
            return None
        info = envelope.get("result") or {}
        return {
            "name": info.get("name", name),
            "engine": info.get("engine", ""),
            "version": info.get("version", ""),
            "workspaces": info.get("workspaces") or [],
            "presets": info.get("presets") or [],
        }

    return get_hive_detail


def _ground_reader(matrix: Matrix):
    """Render the nearest GROUND.md at or above a path inside the project home."""
    ground = DefaultGroundSet(root=matrix.project_home)

    async def get_ground(path: str):
        target = (path or "").strip() or str(matrix.project_home)
        root = ground.ground_at(target)
        if root is None:
            return {"path": target, "root": "", "found": False}
        text = await ground.render(target)
        return {"path": target, "root": str(root), "found": True, "text": text}

    return get_ground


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
        get_hive_detail=_hive_detail_reader(matrix),
        get_ground=_ground_reader(matrix),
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
