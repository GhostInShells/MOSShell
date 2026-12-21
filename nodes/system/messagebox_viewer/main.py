"""MOSS node entry point for the messagebox viewer.

Start:  moss nodes run nodes/system/messagebox_viewer [-- --port N]
Debug:  python main.py [--port N]

A read-only observation node: it opens no MessageBus, never sends and never writes
``messagebox.db``. History/static graph come from a read-only sqlite connection; the
live stream subscribes to the ``messagebox/<namespace>`` topic (falling back to DB
polling when no TopicService is reachable).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR / "src"))

from ghoshell_moss.core.blueprint.environment import Environment  # noqa: E402

from ghoshell_messagebox_viewer.channel import build_messagebox_viewer_channel  # noqa: E402
from ghoshell_messagebox_viewer.graph import GraphModel  # noqa: E402
from ghoshell_messagebox_viewer.reader import ReadOnlyMessageBox  # noqa: E402
from ghoshell_messagebox_viewer.surface import MessageBoxViewerSurface  # noqa: E402

_INDEX_HTML = _NODE_DIR / "index.html"

HOST = "127.0.0.1"
DEFAULT_PORT = 0
"""0 = ephemeral port; the real port arrives as the channel's `url` notice."""

POLL_INTERVAL = 2.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--port", type=int, default=int(os.getenv("MOSS_MSGBOX_VIEWER_PORT", "0")))
    args, _ = parser.parse_known_args()
    return args


def resolve_target() -> tuple[Path, str]:
    """Where this ghost's messagebox.db lives, and its topic namespace.

    Mirrors ``ProjectMessageBoxProvider``: ghost-isolated storage, namespace =
    ghost name (or ``workspace`` when no ghost is running).
    """
    try:
        env = Environment.discover(bootstrap=False)
        if env.no_ghost:
            return Path(env.workspace.runtime().abspath()) / "messagebox.db", "workspace"
        return Path(env.ghost_home) / "runtime" / "messagebox.db", env.ghost_name
    except Exception:
        # Standalone debug path: no sealed environment, fall back to env vars / cwd.
        root = Path(os.getenv("MOSS_WORKSPACE_DIR", os.getcwd())).expanduser()
        return root / "runtime" / "messagebox.db", "workspace"


async def _topic_loop(matrix, channel, namespace: str) -> bool:
    """Consume ``messagebox/<namespace>``; returns True if it ever subscribed."""
    try:
        from ghoshell_moss.core.concepts.topic import TopicService
        from ghoshell_moss.project.messagebox.topic import MessageTopic
    except Exception:
        return False
    try:
        topics = matrix.container.get(TopicService)
    except Exception:
        return False
    if topics is None:
        return False
    try:
        subscriber = topics.subscribe(
            f"messagebox/{namespace}", maxsize=512, model=MessageTopic
        )
    except Exception:
        return False
    async with subscriber:
        while True:
            try:
                model = await subscriber.poll_model()
            except asyncio.CancelledError:
                raise
            except Exception:
                return True
            if model is None:
                continue
            try:
                await channel.ingest_event(model.model_dump())
            except Exception:
                pass


async def _poll_loop(reader: ReadOnlyMessageBox, channel, graph: GraphModel) -> None:
    """DB-polling fallback: watch MAX(seq) and ingest whatever is new."""
    while True:
        await asyncio.sleep(POLL_INTERVAL)
        try:
            events = await asyncio.to_thread(reader.messages_after, graph.max_seq)
        except Exception:
            continue
        for ev in events:
            try:
                await channel.ingest_event(ev)
            except Exception:
                pass


async def main(matrix) -> None:
    args = _parse_args()
    db_path, namespace = resolve_target()
    reader = ReadOnlyMessageBox(db_path)
    graph = GraphModel()
    graph.topic_name = f"messagebox/{namespace}"

    surface = MessageBoxViewerSurface(
        host=HOST,
        port=args.port,
        html_path=_INDEX_HTML,
        get_state=lambda: {},
        on_action=lambda frame: None,
    )
    channel = build_messagebox_viewer_channel(
        reader, surface=surface, graph=graph, namespace=namespace
    )
    await surface.start()
    print(f"[messagebox_viewer] {db_path} · namespace {namespace} at {surface.url}", flush=True)

    tasks: list[asyncio.Task] = []

    async def _watch() -> None:
        started = time.monotonic()
        ok = False
        try:
            ok = await _topic_loop(matrix, channel, namespace)
        except asyncio.CancelledError:
            raise
        except Exception:
            ok = False
        if not ok:
            print("[messagebox_viewer] topic unavailable — falling back to DB polling", flush=True)
            await _poll_loop(reader, channel, graph)
        else:
            print(f"[messagebox_viewer] topic consumer up after {time.monotonic() - started:.2f}s", flush=True)

    tasks.append(asyncio.create_task(_watch(), name="messagebox-viewer-watch"))
    try:
        await matrix.provide_channel(channel)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await surface.stop()


if __name__ == "__main__":
    from ghoshell_moss.core.blueprint.matrix import Matrix

    Matrix.discover().run(main)
