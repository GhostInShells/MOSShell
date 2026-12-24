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

from ghoshell_web_research.channel import build_web_research_channel, translate_node  # noqa: E402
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

    async def translate(addr: str, lang: str = "zh") -> dict:
        """Translate a node into `lang`, caching the result in SQLite (per node+lang)."""
        try:
            text, cached = await translate_node(store, client, addr, lang=lang)
        except Exception:
            raise
        return {"text": text, "lang": (lang or "zh").strip().lower() or "zh", "cached": cached}

    def toggle_poi(addr: str, poi_id: int) -> str:
        return store.toggle_node_poi(addr, poi_id, by="human")

    def create_poi(label: str, color: str = "", desc: str = "", addr: str = "") -> dict:
        """Create a POI from the page (human) and attach it to the selected node if given."""
        poi = store.create_poi(label, color=color, desc=desc, created_by="human")
        attached = ""
        if (addr or "").strip():
            attached = store.attach_node_poi(addr.strip(), poi["id"], by="human")
        return {"poi": poi, "attached": attached}

    def toggle_todo(todo_id: int, done: bool) -> dict:
        return store.set_todo_status(todo_id, done, by="human")

    def note_activity(kind: str, addr: str = "", text: str = "") -> dict:
        """Record one human page interaction into the activity stream."""
        return store.log_activity(kind, addr, text)

    surface = ResearchSurface(
        host=HOST, port=args.port, html_path=_INDEX_HTML, get_state=get_state,
        room=room, on_send=send_to_room, on_translate=translate, on_poi=toggle_poi,
        on_todo=toggle_todo, on_poi_create=create_poi, on_activity=note_activity,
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
