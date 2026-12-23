"""The zhihu channel's `url` notice — the only address the ghost can read.

The web surface binds an ephemeral port; without the notice (and the webview
declaration) nothing could point a screen at it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ghoshell_moss.core.ctml import new_ctml_shell
from ghoshell_zhihu.channel import build_channel
from ghoshell_zhihu.cli import ZhihuCli
from ghoshell_zhihu.store import ZhihuStore

_SKILL_DIR = Path(__file__).resolve().parents[1] / "skill"


def _channel(url):
    return build_channel(ZhihuStore(), ZhihuCli(_SKILL_DIR), url=url)


@pytest.mark.asyncio
async def test_url_is_reported_as_a_named_notice():
    shell = new_ctml_shell()
    shell.main_channel.import_channels(_channel("http://127.0.0.1:5555"))
    async with shell:
        await shell.refresh_metas()
        meta = shell.channel_metas().get("zhihu")
        assert meta is not None
        assert meta.named_notices["url"] == "http://127.0.0.1:5555"


@pytest.mark.asyncio
async def test_url_callable_is_read_at_meta_refresh():
    current = {"url": "http://127.0.0.1:1111"}
    shell = new_ctml_shell()
    shell.main_channel.import_channels(_channel(lambda: current["url"]))
    async with shell:
        await shell.refresh_metas()
        assert shell.channel_metas()["zhihu"].named_notices["url"] == "http://127.0.0.1:1111"
        current["url"] = "http://127.0.0.1:2222"
        await shell.refresh_metas()
        assert shell.channel_metas()["zhihu"].named_notices["url"] == "http://127.0.0.1:2222"
