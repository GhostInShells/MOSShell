"""Camera stream producer node entry point.

Start:  moss nodes run nodes/visions/camera                    # fore, CLI is owner
        moss nodes run nodes/visions/camera -- --camera 1 --port 9000
Debug:  ../.venv/bin/python main.py                            # ad-hoc (from_proc identity)

The camera is a producer, not a perception node: it owns the device, runs a
continuous capture loop, and serves the MJPEG stream a stream node consumes.
It exposes no channel — the ghost learns the stream address from the alive
event, then opens a stream node on that address.

It *does* announce its viewer page as a **webview**: a human can put the live
picture in a window on the screen, and the screen adopts it by itself. That
announcement is a claim about the page ("a person can watch this"), not about
the node — the channel-less design above is unchanged.
"""
from __future__ import annotations

import asyncio
import logging
import os
import pathlib
import sys

_NODE_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR / "src"))

from dotenv import load_dotenv

load_dotenv(_NODE_DIR / ".env")

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer

from camera_node.camera import CameraProducer
from camera_node.source import OpenCVSource, make_face_detector
from camera_node.viewer import MjpegViewer


def _parse_args(argv: list[str]) -> dict[str, int | None]:
    """Minimal argv parse for the two launch overrides: --camera N, --port N."""
    out: dict[str, int | None] = {"camera": None, "port": None}
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--camera", "--port") and i + 1 < len(argv):
            out[arg.lstrip("--")] = int(argv[i + 1])
            i += 2
            continue
        i += 1
    return out


def _read_config(argv: list[str]) -> dict:
    overrides = _parse_args(argv)
    index = overrides["camera"] if overrides["camera"] is not None else int(os.getenv("CAMERA_INDEX", "0"))
    port = overrides["port"] if overrides["port"] is not None else int(os.getenv("VIEWER_PORT", "8765"))
    return {
        "index": index,
        "width": int(os.getenv("CAMERA_WIDTH", "640")),
        "height": int(os.getenv("CAMERA_HEIGHT", "480")),
        "fps": float(os.getenv("CAMERA_FPS", "10.0")),
        "viewer_host": os.getenv("VIEWER_HOST", "127.0.0.1"),
        "viewer_port": port,
    }


async def main(matrix: Matrix) -> None:
    logger = matrix.logger or logging.getLogger("moss.visions.camera")
    cfg = _read_config(sys.argv[1:])
    logger.info("camera producer starting (config=%s)", cfg)

    source = OpenCVSource(cfg["index"], cfg["width"], cfg["height"])
    producer = CameraProducer(
        matrix,
        source=source,
        detect_faces=make_face_detector(),
        logger=logger,
        camera_index=cfg["index"],
        fps=cfg["fps"],
        resolution=(cfg["width"], cfg["height"]),
    )
    producer.open()  # device owned by node lifecycle; the probe already gated launch

    viewer = MjpegViewer(
        producer.latest_jpeg,
        host=cfg["viewer_host"],
        port=cfg["viewer_port"],
        fps=cfg["fps"],
        info=lambda: {
            "camera": cfg["index"],
            "width": cfg["width"],
            "height": cfg["height"],
            "fps": cfg["fps"],
        },
    )
    await viewer.start()

    # Announce the page so the screen adopts it like any other window. The url is
    # the page, not the raw /stream feed: a window is a page a person can watch.
    view = await WebViewServer.serve(
        matrix,
        WebViewDeclaration(
            url=f"http://{cfg['viewer_host']}:{cfg['viewer_port']}/",
            title="camera",
            description="live camera preview — what the ghost can see",
            icon="camera",
        ),
    )
    # The face: a line anyone can read, and a picture. The picture is this node's
    # own feed — a *live* one, which is a deliberate exception to "a still image":
    # there is exactly one such tile, and a single live tile is worth one decoder.
    # (The rule exists to keep a wall of tiles from becoming a wall of decoders.)
    view.set_face(
        line=f"live · {cfg['width']}×{cfg['height']}",
        art=f"http://{cfg['viewer_host']}:{cfg['viewer_port']}/stream",
    )

    stream_url = f"http://{cfg['viewer_host']}:{cfg['viewer_port']}/stream"
    try:
        await matrix.publish_event(
            f"camera stream available at {stream_url} "
            f"(open a stream node with --address {stream_url})"
        )
    except Exception as e:
        logger.debug("publish_event failed: %s", e)

    loop_task = asyncio.create_task(producer.run_loop())

    try:
        await matrix.wait_closed()
    finally:
        loop_task.cancel()
        await viewer.stop()
        producer.close()


if __name__ == "__main__":
    Matrix.discover().run(main)
