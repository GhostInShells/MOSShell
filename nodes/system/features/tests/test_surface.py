import asyncio
import json
import urllib.request

import pytest
from websockets.asyncio.client import connect

from ghoshell_features_node.surface import FeaturesSurface


@pytest.mark.asyncio
async def test_surface_serves_page_and_state_frame(tmp_path):
    html = tmp_path / "index.html"
    html.write_text("<html>ok</html>", encoding="utf-8")
    actions: list[dict] = []

    async def on_action(frame):
        actions.append(frame)

    surf = FeaturesSurface(
        host="127.0.0.1",
        port=0,
        html_path=html,
        get_state=lambda: {"workspace": "w", "features": []},
        on_action=on_action,
    )
    await surf.start()
    try:
        body = await asyncio.to_thread(
            lambda: urllib.request.urlopen(surf.url + "/").read().decode("utf-8")
        )
        assert body == "<html>ok</html>"

        async with connect(surf.url.replace("http://", "ws://") + "/ws") as ws:
            state = json.loads(await ws.recv())
            assert state["type"] == "state"
            assert state["workspace"] == "w"

            await ws.send(json.dumps({"type": "user.action", "action": "select", "name": "a"}))
            for _ in range(50):
                if actions:
                    break
                await asyncio.sleep(0.02)
            assert actions and actions[0]["action"] == "select"

            await surf.broadcast({"type": "detail", "name": "a"})
            detail = json.loads(await ws.recv())
            assert detail["type"] == "detail"
    finally:
        await surf.stop()
