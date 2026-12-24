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
    todos = []
    created = []
    activity = []

    def get_state(*, days=5, topic="", selected=""):
        return {"topics": [{"addr": "#0", "title": "t"}], "nodes": [], "days": days,
                "selected": selected, "topic": topic, "pois": []}

    def on_send(text):
        sent.append(text)
        return {"room": "ghost/moss"}

    async def on_translate(addr, lang="zh"):
        translated.append((addr, lang))
        return {"text": "译文", "lang": lang, "cached": False}

    def on_poi(addr, poi_id):
        pois.append((addr, poi_id))
        return "attached"

    def on_todo(todo_id, done):
        todos.append((todo_id, done))
        return {"id": todo_id, "addr": "#0~7", "status": "done" if done else "open"}

    def on_poi_create(label, color, desc, addr):
        created.append((label, color, desc, addr))
        return {"poi": {"id": 9, "label": label, "color": color, "desc": desc}, "attached": "attached"}

    def on_activity(kind, addr="", text=""):
        activity.append((kind, addr, text))

    surf = ResearchSurface(
        host="127.0.0.1", port=0, html_path=html, get_state=get_state,
        room="ghost/moss", on_send=on_send, on_translate=on_translate, on_poi=on_poi,
        on_todo=on_todo, on_poi_create=on_poi_create, on_activity=on_activity,
    )
    await surf.start()
    try:
        async with connect(surf.url.replace("http://", "ws://") + "/ws") as ws:
            first = json.loads(await ws.recv())
            assert first["room"] == "ghost/moss"
            await ws.send(json.dumps({"type": "send", "text": "hello from page"}))
            await ws.send(json.dumps({"type": "translate", "addr": "#0/D1", "lang": "en"}))
            await ws.send(json.dumps({"type": "poi", "addr": "#0/R1", "poi_id": 3}))
            await ws.send(json.dumps({"type": "poi_create", "label": "新标签", "color": "#ffd666",
                                      "desc": "人建的", "addr": "#0/R1"}))
            await ws.send(json.dumps({"type": "todo", "id": 7, "done": True}))
            await ws.send(json.dumps({"type": "refresh"}))
            kinds = {}
            want_activity = {"send", "translate", "poi", "poi_create", "todo", "refresh"}
            for _ in range(60):
                frame = json.loads(await asyncio.wait_for(ws.recv(), 2))
                kinds.setdefault(frame.get("type"), []).append(frame)
                if want_activity <= {k for k, _a, _t in activity} and "poi_create_result" in kinds:
                    if any(x.get("state") == "ok" for x in kinds.get("translation", [])):
                        break
            # drain a moment so trailing state frames can land (not asserted on)
            await asyncio.sleep(0)
            assert sent == ["hello from page"]
            assert kinds["sent"][0]["ok"] is True and kinds["sent"][0]["room"] == "ghost/moss"
            assert translated == [("#0/D1", "en")]
            tr_ok = [x for x in kinds["translation"] if x.get("state") == "ok"][0]
            assert tr_ok["text"] == "译文" and tr_ok["lang"] == "en" and tr_ok["cached"] is False
            assert pois == [("#0/R1", 3)]
            assert created == [("新标签", "#ffd666", "人建的", "#0/R1")]
            assert kinds["poi_create_result"][0]["ok"] is True
            assert todos == [(7, True)]
            kinds_seen = {k for k, _a, _t in activity}
            assert {"send", "translate", "poi", "poi_create", "todo", "refresh"} <= kinds_seen
    finally:
        await surf.stop()
