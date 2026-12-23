"""Viewer page + state endpoint — no camera hardware, a fake jpeg source."""

import os
import sys

import pytest
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from camera_node.viewer import MjpegViewer

_JPEG = b"\xff\xd8\xff\xd9"


def _make_viewer(latest=lambda: None):
    return MjpegViewer(
        latest,
        fps=10.0,
        info=lambda: {"camera": 0, "width": 64, "height": 48, "fps": 10.0},
    )


@pytest.mark.asyncio
async def test_index_serves_the_viewer_page():
    viewer = _make_viewer()
    client = TestClient(TestServer(viewer.build_app()))
    await client.start_server()
    try:
        resp = await client.get("/")
        assert resp.status == 200
        html = await resp.text()
        assert "<title>Camera</title>" in html
        assert "/stream" in html
        assert "/state" in html
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_state_reports_info_and_no_frames_yet():
    viewer = _make_viewer()
    client = TestClient(TestServer(viewer.build_app()))
    await client.start_server()
    try:
        resp = await client.get("/state")
        data = await resp.json()
        assert data["width"] == 64 and data["height"] == 48
        assert data["camera"] == 0
        assert data["last_frame_at"] is None
        assert data["frames"] == 0
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stream_marks_last_frame():
    viewer = _make_viewer(lambda: _JPEG)
    client = TestClient(TestServer(viewer.build_app()))
    await client.start_server()
    try:
        resp = await client.get("/stream")
        assert resp.status == 200
        chunk = await resp.content.read(64)
        assert b"--frame" in chunk
        resp.close()

        state = await (await client.get("/state")).json()
        assert state["last_frame_at"] is not None
        assert state["frames"] >= 1
    finally:
        await client.close()
