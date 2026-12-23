"""Human web surface: snapshot on connect, live re-publish, and the open relay."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from websockets.asyncio.client import connect

from ghoshell_ghost_in_bilibili.model import BridgeModel
from ghoshell_ghost_in_bilibili.surface import BilibiliSurface

_HTML = Path(__file__).resolve().parent.parent / "index.html"


async def _wait_until(pred, timeout: float = 2.0):
    for _ in range(100):
        if pred():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met within timeout")


@pytest.mark.asyncio
async def test_snapshot_on_connect_and_republish():
    model = BridgeModel()
    surface = BilibiliSurface(model, html_path=_HTML)
    await surface.start()
    try:
        async with connect(surface.url.replace("http://", "ws://") + "ws") as ws:
            first = json.loads(await ws.recv())
            assert first["type"] == "snapshot"
            assert first["pages"] == []

            model.update_content("s1", 1, "BV1", "标题", "https://x")
            model.set_presence("s1", 1, True)
            model.set_grant("s1", 1, "control", True)

            seen = None
            for _ in range(20):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
                if msg.get("pages"):
                    seen = msg
                    break
            assert seen is not None
            page = seen["pages"][0]
            assert page["label"] == "p1"
            assert page["presence"] is True
            assert page["grants"]["control"] is True
    finally:
        await surface.stop()


@pytest.mark.asyncio
async def test_open_relayed_to_callback():
    opened: list[str] = []

    async def on_open(url: str) -> None:
        opened.append(url)

    surface = BilibiliSurface(BridgeModel(), html_path=_HTML, on_open=on_open)
    await surface.start()
    try:
        async with connect(surface.url.replace("http://", "ws://") + "ws") as ws:
            await ws.recv()  # hello snapshot
            await ws.send(json.dumps({"type": "open", "url": "https://www.bilibili.com/video/BV1"}))
            await _wait_until(lambda: len(opened) == 1)
        assert opened[0] == "https://www.bilibili.com/video/BV1"
    finally:
        await surface.stop()
