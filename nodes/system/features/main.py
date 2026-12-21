"""MOSS node entry point for the features node.

Start:  moss nodes run nodes/system/features [-- --dir <features dir>] [--port N]
Debug:  python main.py [--dir <features dir>] [--port N]

One process, two faces over one features directory: the channel (the model's
control surface, verbs mirroring `moss features`) and the web surface (the
human's Dyson shell + detail pane). Human moves reach the model as signals.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR / "src"))

from ghoshell_moss.core.blueprint.matrix import Matrix  # noqa: E402

from ghoshell_features_node.channel import build_features_channel  # noqa: E402
from ghoshell_features_node.surface import FeaturesSurface  # noqa: E402

_INDEX_HTML = _NODE_DIR / "index.html"

HOST = "127.0.0.1"
DEFAULT_PORT = 0
"""0 = ephemeral port; the real port arrives as the channel's `url` notice."""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dir", default=os.getenv("MOSS_FEATURES_DIR", ""))
    parser.add_argument("--port", type=int, default=int(os.getenv("MOSS_FEATURES_PORT", "0")))
    args, _ = parser.parse_known_args()
    return args


def resolve_features_dir(matrix: Matrix, raw: str) -> Path:
    if raw:
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (matrix.project_home / p).resolve()
    home = matrix.project_home
    for cand in (home / ".ai_partners" / "features", home / ".features"):
        if cand.is_dir():
            return cand
    return home / ".ai_partners" / "features"


async def main(matrix: Matrix) -> None:
    args = _parse_args()
    features_dir = resolve_features_dir(matrix, args.dir)

    surface = FeaturesSurface(
        host=HOST,
        port=args.port,
        html_path=_INDEX_HTML,
        get_state=lambda: {},
        on_action=lambda frame: None,
    )
    channel = build_features_channel(
        features_dir,
        surface=surface,
        signaler=matrix.send_signal_to_ghost,
    )
    await surface.start()
    print(f"[features] {features_dir} at {surface.url}", flush=True)
    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
