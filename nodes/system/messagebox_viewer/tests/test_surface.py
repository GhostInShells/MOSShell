import asyncio
import json
import urllib.request

import pytest
from websockets.asyncio.client import connect

from ghoshell_messagebox_viewer.surface import MessageBoxViewerSurface


@pytest.mark.asyncio
async def test_surface_serves_page_state_and_actions(tmp_path):
    html = tmp_path / "index.html"
    html.write_text("<html>ok</html>", encoding="utf-8")
    actions: list[dict] = []

    async def on_action(frame):
        actions.append(frame)

    surf = MessageBoxViewerSurface(
        host="127.0.0.1",
        port=0,
        html_path=html,
        get_state=lambda: {"accounts": [], "rooms": [], "animation": True},
        on_action=on_action,
    )
    await surf.start()
    try:
        body = await asyncio.to_thread(
            lambda: urllib.request.urlopen(surf.url + "/").read().decode("utf-8")
        )
        assert body == "<html>ok</html>"

        api = await asyncio.to_thread(
            lambda: urllib.request.urlopen(surf.url + "/api/state").read().decode("utf-8")
        )
        assert json.loads(api)["animation"] is True

        async with connect(surf.url.replace("http://", "ws://") + "/ws") as ws:
            state = json.loads(await ws.recv())
            assert state["type"] == "state"
            assert state["animation"] is True

            await ws.send(json.dumps({"type": "user.action", "action": "select_room", "room": "r:1"}))
            for _ in range(50):
                if actions:
                    break
                await asyncio.sleep(0.02)
            assert actions and actions[0]["action"] == "select_room"
            assert actions[0]["room"] == "r:1"

            await surf.broadcast({"type": "event", "event": {"msg_id": "m"}})
            frame = json.loads(await ws.recv())
            assert frame["type"] == "event"
    finally:
        await surf.stop()


@pytest.mark.asyncio
async def test_surface_has_no_write_endpoints(tmp_path):
    html = tmp_path / "index.html"
    html.write_text("<html>ok</html>", encoding="utf-8")

    async def on_action(frame):
        pass

    surf = MessageBoxViewerSurface(
        host="127.0.0.1", port=0, html_path=html, get_state=lambda: {}, on_action=on_action
    )
    await surf.start()
    try:
        with pytest.raises(Exception):
            await asyncio.to_thread(
                lambda: urllib.request.urlopen(urllib.request.Request(surf.url + "/send", data=b"x", method="POST"))
            )
    finally:
        await surf.stop()
