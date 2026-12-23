import asyncio
import json
from pathlib import Path

import aiohttp
import pytest

from push_node.store import AcceptAll, PushStore
from push_node.surface import PushHandles, PushSurface

_INDEX = Path(__file__).resolve().parent.parent / "index.html"


def _surface(store=None, accept_all=None, handles=None):
    store = store or PushStore()
    accept_all = accept_all or AcceptAll()
    handles = handles or PushHandles()
    surface = PushSurface(
        store,
        accept_all,
        send_signal=lambda _signal: None,
        self_identity="test/push",
        host="127.0.0.1",
        port=0,
        html_path=_INDEX,
        handles=handles,
    )
    return surface, store, accept_all, handles


@pytest.mark.asyncio
async def test_index_serves_the_redesigned_page():
    surface, *_ = _surface()
    await surface.start()
    try:
        async with aiohttp.ClientSession() as client:
            async with client.get(f"{surface.url}/") as resp:
                assert resp.status == 200
                assert resp.content_type == "text/html"
                html = await resp.text()
    finally:
        await surface.stop()

    # Dark, glassy design language with the accent tokens shared by siblings.
    assert "<title>push — 视觉推流</title>" in html
    assert "Visual Push" in html
    assert "--accent:#2f7cff" in html
    assert "backdrop-filter" in html
    assert "border-radius:14px" in html
    # Every control the protocol needs is still on the page.
    for element_id in (
        "acceptAll",
        "stopAll",
        "status",
        "pending",
        "live",
        "source",
        "label",
        "index",
        "open",
        "conn",
    ):
        assert f'id="{element_id}"' in html, element_id
    # Protocol frames and endpoints are wired as before.
    for token in ("snapshot", "session", "accept_all", "stop_all", "/stream/", "/ws"):
        assert token in html, token


@pytest.mark.asyncio
async def test_ws_snapshot_and_accept_all_broadcast():
    surface, store, accept_all, _ = _surface()
    store.request("screen", label="desk")
    await surface.start()
    try:
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(f"{surface.url}/ws") as ws:
                snapshot = json.loads((await ws.receive()).data)
                assert snapshot["type"] == "snapshot"
                assert snapshot["accept_all"] is False
                assert [s["label"] for s in snapshot["sessions"]] == ["desk"]
                assert snapshot["sessions"][0]["state"] == "pending"

                await ws.send_json({"type": "accept_all", "enabled": True})
                update = json.loads((await ws.receive()).data)
                assert update == {"type": "accept_all", "enabled": True}
                assert accept_all.enabled is True
    finally:
        await surface.stop()


@pytest.mark.asyncio
async def test_ws_open_forwards_the_optional_device_index():
    surface, _, _, handles = _surface()
    seen = []

    async def open_human(source, label, index):
        seen.append((source, label, index))
        return 7

    handles.open_human = open_human
    await surface.start()
    try:
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(f"{surface.url}/ws") as ws:
                await ws.receive()  # initial snapshot
                await ws.send_json(
                    {"type": "open", "source": "camera", "label": "desk", "index": 2}
                )
                for _ in range(50):
                    if seen:
                        break
                    await asyncio.sleep(0.01)
                assert seen == [("camera", "desk", 2)]
    finally:
        await surface.stop()
