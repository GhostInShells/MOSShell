import asyncio
import json
import urllib.request

import pytest
from websockets.asyncio.client import connect

from ghoshell_web_research.surface import ResearchSurface


@pytest.mark.asyncio
async def test_surface_serves_page_state_and_ws_select(tmp_path):
    html = tmp_path / "index.html"
    html.write_text("<html>ok</html>", encoding="utf-8")

    def get_state(*, days=5, topic="", selected=""):
        return {"topics": [{"addr": "#0", "title": "t"}], "nodes": [], "days": days,
                "selected": selected, "topic": topic}

    surf = ResearchSurface(host="127.0.0.1", port=0, html_path=html, get_state=get_state)
    await surf.start()
    try:
        body = await asyncio.to_thread(lambda: urllib.request.urlopen(surf.url + "/").read().decode())
        assert body == "<html>ok</html>"
        raw = await asyncio.to_thread(lambda: urllib.request.urlopen(surf.url + "/api/state").read().decode())
        assert json.loads(raw)["topics"][0]["addr"] == "#0"

        async with connect(surf.url.replace("http://", "ws://") + "/ws") as ws:
            first = json.loads(await ws.recv())
            assert first["type"] == "state"
            await ws.send(json.dumps({"type": "select", "addr": "#0/R1"}))
            for _ in range(50):
                frame = json.loads(await ws.recv())
                if frame.get("selected") == "#0/R1":
                    break
            assert surf.selected() == "#0/R1"
            assert frame["selected"] == "#0/R1"
    finally:
        await surf.stop()


@pytest.mark.asyncio
async def test_surface_send_translate_and_poi_frames(tmp_path):
    html = tmp_path / "index.html"
    html.write_text("<html>ok</html>", encoding="utf-8")
    sent = []
    translated = []
    pois = []

    def get_state(*, days=5, topic="", selected=""):
        return {"topics": [{"addr": "#0", "title": "t"}], "nodes": [], "days": days,
                "selected": selected, "topic": topic, "pois": []}

    def on_send(text):
        sent.append(text)
        return {"room": "ghost/moss"}

    async def on_translate(addr):
        translated.append(addr)
        return "译文"

    def on_poi(addr, poi_id):
        pois.append((addr, poi_id))
        return "attached"

    surf = ResearchSurface(
        host="127.0.0.1", port=0, html_path=html, get_state=get_state,
        room="ghost/moss", on_send=on_send, on_translate=on_translate, on_poi=on_poi,
    )
    await surf.start()
    try:
        async with connect(surf.url.replace("http://", "ws://") + "/ws") as ws:
            first = json.loads(await ws.recv())
            assert first["room"] == "ghost/moss"
            await ws.send(json.dumps({"type": "send", "text": "hello from page"}))
            await ws.send(json.dumps({"type": "translate", "addr": "#0/D1"}))
            await ws.send(json.dumps({"type": "poi", "addr": "#0/R1", "poi_id": 3}))
            kinds = {}
            for _ in range(20):
                frame = json.loads(await asyncio.wait_for(ws.recv(), 2))
                kinds.setdefault(frame.get("type"), []).append(frame)
                if "sent" in kinds and "translation" in kinds and "state" in kinds:
                    if any(x.get("state") == "ok" for x in kinds["translation"]):
                        break
            assert sent == ["hello from page"]
            assert kinds["sent"][0]["ok"] is True and kinds["sent"][0]["room"] == "ghost/moss"
            assert translated == ["#0/D1"]
            assert any(x.get("state") == "ok" and x.get("text") == "译文" for x in kinds["translation"])
            assert pois == [("#0/R1", 3)]
    finally:
        await surf.stop()
