"""MOSS node cell entry point — co_browser.

Start:  moss nodes run nodes/browsers/co_browser
Debug:  python main.py
Port:   --port N, else MOSS_CO_BROWSER_PORT, else an ephemeral port (0).

One thing pops open on startup: the playwright headed browser (the model's
canvas). The surface (the human's observation deck) is announced on the mesh
and adopted as a window by the screen — it is not opened in the system browser
unless `--open` is passed.
"""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR / "src"))

from ghoshell_moss.core.blueprint.matrix import Matrix  # noqa: E402
from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer

from ghoshell_co_browser.channel import build_co_browser_channel  # noqa: E402
from ghoshell_co_browser.store import FrameStore  # noqa: E402
from ghoshell_co_browser.surface import CoBrowserSurface  # noqa: E402

_DOMAIN = _NODE_DIR / "domains" / "playwright.py"
_INDEX_HTML = _NODE_DIR / "index.html"

HOST = "127.0.0.1"
DEFAULT_PORT = 0


def resolve_port() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-open", action="store_true",
                        help="don't auto-open the surface page in a browser")
    args, _ = parser.parse_known_args()
    if args.port:
        return args.port
    return int(os.getenv("MOSS_CO_BROWSER_PORT", DEFAULT_PORT))


def _auto_open() -> bool:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--open", action="store_true",
                        help="open the surface page in the system browser too (off by default)")
    args, _ = parser.parse_known_args()
    return args.open and not args.no_open


async def main(matrix: Matrix) -> None:
    store = FrameStore()
    surface = CoBrowserSurface(
        store,
        host=HOST,
        port=resolve_port(),
        html_path=_INDEX_HTML,
    )
    channel = build_co_browser_channel(
        str(_DOMAIN),
        matrix.processes,
        store=store,
        surface=surface,
        signaler=matrix.send_signal_to_ghost,
        surface_url=lambda: surface.url,
    )

    await surface.start()
    print(f"[co_browser] frames at {surface.url}", flush=True)
    # Announce the page on the mesh: a screen adopts it as a window by itself, so
    # "the human can watch what I ran" stops depending on someone opening a url.
    await WebViewServer.serve(
        matrix,
        WebViewDeclaration(
            url=surface.url,
            title="co_browser",
            description="a browser the model manages itself — every step it runs and the result stream here",
            icon="browser",
        ),
    )
    if _auto_open():
        try:
            webbrowser.open(surface.url)
        except Exception as e:
            print(f"[co_browser] auto-open failed: {e}", flush=True)
    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
