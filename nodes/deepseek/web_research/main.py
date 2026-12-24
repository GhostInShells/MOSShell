"""DeepSeek web research — a traceable search + read-page workbench node.

Start:  moss nodes run nodes/deepseek/web_research [-- --db <path>] [--port N]
Debug:  python main.py [--db <path>] [--port N]

One process, two faces over one SQLite file: the channel (open_topic / search /
read / recall / select / show — the model's control surface) and the web surface
(D3 causal graph + description/view panel — the human's view).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR / "src"))

from ghoshell_moss.core.blueprint.matrix import Matrix  # noqa: E402

from ghoshell_web_research.channel import build_web_research_channel  # noqa: E402
from ghoshell_web_research.deepseek import DeepSeekWebClient  # noqa: E402
from ghoshell_web_research.store import RETENTION_DAYS, ResearchStore  # noqa: E402
from ghoshell_web_research.surface import ResearchSurface  # noqa: E402

_INDEX_HTML = _NODE_DIR / "index.html"
HOST = "127.0.0.1"
DEFAULT_PORT = 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--db", default=os.getenv("MOSS_WEB_RESEARCH_DB", ""))
    parser.add_argument("--port", type=int, default=int(os.getenv("MOSS_WEB_RESEARCH_PORT", "0") or 0))
    # The page's text input posts to this MessageBox room. Default: the ghost's inbox.
    parser.add_argument("--room", default=os.getenv("MOSS_WEB_RESEARCH_ROOM", ""))
    args, _ = parser.parse_known_args()
    return args


def default_db_path() -> Path:
    return _NODE_DIR / "data" / "web_research.sqlite3"


async def main(matrix: Matrix) -> None:
    args = _parse_args()
    db_path = Path(args.db).expanduser() if args.db else default_db_path()
    store = ResearchStore(db_path)

    def get_state(*, days: int | None = RETENTION_DAYS, topic: str = "", selected: str = "") -> dict:
        return store.state(days=days, topic=topic, selected=selected)

    ghost_name = getattr(getattr(matrix, "env", None), "ghost_name", "") or "moss"
    room = (args.room or "").strip() or f"ghost/{ghost_name}"
    client = DeepSeekWebClient()
    _box: dict[str, object] = {}

    def send_to_room(text: str) -> dict:
        """Post the human's page-input line into the configured MessageBox room."""
        box = _box.get("box")
        if box is None:
            # The node's own account on the message plane; the room (default: the
            # ghost's inbox) gets a sender view on first write.
            box = matrix.message_box("node/web_research")
            _box["box"] = box
        box.send(room, text)  # type: ignore[attr-defined]
        return {"room": room}

    async def translate(addr: str) -> str:
        topic, node = store.resolve_ref(addr)
        if node is None:
            raise ValueError(f"{addr!r} is a topic — select a result/detail node to translate")
        detail = store.node_detail(node.addr)
        content = str(detail.get("content") or detail.get("summary") or detail.get("snippet") or "")
        if not content.strip():
            content = str(detail.get("summary") or detail.get("snippet") or "")
        if not content.strip():
            raise ValueError(f"node {addr} has no text to translate (read the page first)")
        return await client.translate(content, target="中文")

    def toggle_poi(addr: str, poi_id: int) -> str:
        return store.toggle_node_poi(addr, poi_id, by="human")

    surface = ResearchSurface(
        host=HOST, port=args.port, html_path=_INDEX_HTML, get_state=get_state,
        room=room, on_send=send_to_room, on_translate=translate, on_poi=toggle_poi,
    )
    channel = build_web_research_channel(store, surface, client=client, matrix=matrix)
    print(
        f"[web_research] db={db_path} api={'ready' if client.available() else 'NO_KEY'} room={room}",
        flush=True,
    )
    try:
        await matrix.provide_channel(channel)
    finally:
        store.close()


if __name__ == "__main__":
    Matrix.discover().run(main)
