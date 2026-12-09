"""Werewolf stage — nine model-played seats, one live page.

Start:  matrix.nodes:run target=".moss/ghosts/moss/nodes/werewolf_stage"
Debug:  python main.py [--port N] [--demo]

`--demo` starts a scripted game immediately (no dsh, no model) so the page can be looked
at without spending turns. `--port` pins a fixed port; the default is ephemeral and the
live URL is in the channel's `url` notice.
"""

from __future__ import annotations

import sys
from pathlib import Path

from ghoshell_moss.core.blueprint.matrix import Matrix

from stage.channel import build_channel
from stage.server import StageServer
from stage.stage import Stage

_NODE_DIR = Path(__file__).resolve().parent
_WEB_DIR = _NODE_DIR / "web"


def _opt(argv: list[str], name: str, default: str) -> str:
    if name in argv:
        index = argv.index(name)
        if index + 1 < len(argv):
            return argv[index + 1]
    return default


async def main(matrix: Matrix) -> None:
    argv = sys.argv[1:]
    host = _opt(argv, "--host", "127.0.0.1")
    port = int(_opt(argv, "--port", "0"))
    demo = "--demo" in argv

    stage = Stage(matrix, _NODE_DIR)
    server = StageServer(stage, _WEB_DIR, host=host, port=port)
    channel = build_channel(stage, server, matrix, demo=demo)
    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
