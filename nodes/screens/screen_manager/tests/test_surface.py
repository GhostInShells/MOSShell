"""表面的两件小事：它读主题文件时认的是"主题名"，不是文件名。

这一层很容易写错而看不出来：名字写错一个后缀，换主题照样成功，只是那一套
"场景"的内容被静默忽略 —— 颜色换过去了，桌上的人没换。
"""

from __future__ import annotations

import json
from pathlib import Path

from ghoshell_screen_manager.audio import MockAudioSource
from ghoshell_screen_manager.model import ScreenModel
from ghoshell_screen_manager.surface import ScreenSurface


def _surface(themes_dir: Path) -> ScreenSurface:
    return ScreenSurface(
        ScreenModel(),
        MockAudioSource(),
        send_signal=lambda _msg: None,
        self_identity="test",
        html_path=Path(__file__),
        themes_dir=themes_dir,
    )


def test_theme_reads_by_name_without_the_suffix(tmp_path: Path):
    """``theme(name)`` 收的是名字（``violet``）；后缀是这一层自己补的。"""
    (tmp_path / "violet.json").write_text(
        json.dumps({"name": "violet", "presence": "works/who.html"}), encoding="utf-8")
    surface = _surface(tmp_path)
    assert surface.themes() == ["violet"]
    assert surface.theme("violet") == {"name": "violet", "presence": "works/who.html"}


def test_theme_refuses_anything_that_is_not_a_bare_name(tmp_path: Path):
    """路径、空名、带层级的名字都不该被当成主题读出来 —— 这是读文件的入口。"""
    (tmp_path / "violet.json").write_text("{}", encoding="utf-8")
    surface = _surface(tmp_path)
    for bad in ("", "../violet", "sub/violet", "/etc/passwd"):
        assert surface.theme(bad) is None


def test_theme_missing_file_is_none_not_an_error(tmp_path: Path):
    surface = _surface(tmp_path)
    assert surface.theme("nope") is None


# -- screen mic: ptt sends once on release, free listening sends clause by clause --

import asyncio
from types import SimpleNamespace

import pytest


def _event(phase: str, text: str = "", clause: str = ""):
    return SimpleNamespace(
        phase=phase,
        text=text,
        clause=SimpleNamespace(text=clause) if clause else None,
    )


async def _astream(events):
    for ev in events:
        yield ev


def _mic_surface():
    said: list[str] = []
    surface = _surface(Path("."))
    surface._say = lambda text, *a, **k: said.append(text)
    return surface, said


@pytest.mark.asyncio
async def test_ptt_publishes_clause_slices_while_holding_and_sends_once_on_tail():
    surface, said = _mic_surface()
    surface._mic_mode = "ptt"
    published: list[str] = []
    surface._publish_clause = published.append
    await surface._mic_loop(_astream([
        _event("clause", "你好", "你好"),
        _event("clause", "世界", "世界"),
        _event("tail", "你好世界"),
    ]))
    # clauses stream out while holding; the tail does not re-publish the whole line
    assert said == ["你好世界"]
    assert published == ["你好", "世界"]


@pytest.mark.asyncio
async def test_free_listening_sends_and_publishes_each_clause():
    surface, said = _mic_surface()
    surface._mic_mode = "free_auto"
    published: list[str] = []
    surface._publish_clause = published.append
    await surface._mic_loop(_astream([
        _event("clause", "第一句", "第一句"),
        _event("clause", "第二句", "第二句"),
        _event("tail", "第一句第二句"),
    ]))
    assert said == ["第一句", "第二句"]
    assert published == ["第一句", "第二句"]


@pytest.mark.asyncio
async def test_free_listening_falls_back_to_tail_when_no_clause_arrived():
    surface, said = _mic_surface()
    surface._mic_mode = "free_auto"
    published: list[str] = []
    surface._publish_clause = published.append
    await surface._mic_loop(_astream([_event("tail", "整段")]))
    assert said == ["整段"]
    assert published == ["整段"]


def test_publish_clause_goes_to_clause_topic_as_user():
    surface, _ = _mic_surface()
    seen = []
    surface._clause_pub = SimpleNamespace(pub=seen.append)
    surface._publish_clause("你好")
    assert len(seen) == 1
    assert seen[0].text == "你好"
    assert seen[0].role == "user"


def test_interrupt_button_sends_an_interrupt_signal():
    sent = []
    surface = ScreenSurface(
        ScreenModel(),
        MockAudioSource(),
        send_signal=sent.append,
        self_identity="test",
        html_path=Path("."),
    )
    surface._interrupt()
    assert len(sent) == 1
    assert sent[0].name == "interrupt"


# -- split page: static assets + version fingerprint --


def _site(tmp_path: Path) -> Path:
    (tmp_path / "web" / "js").mkdir(parents=True)
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    (tmp_path / "web" / "js" / "core.js").write_text("console.log(1)", encoding="utf-8")
    return tmp_path / "index.html"


def test_static_route_serves_web_files_and_refuses_escape(tmp_path: Path):
    html = _site(tmp_path)
    surface = ScreenSurface(
        ScreenModel(), MockAudioSource(), send_signal=lambda _m: None,
        self_identity="test", html_path=html,
    )

    class Conn:
        def respond(self, code, text):
            return ("respond", code, text)

    ok = surface._serve_static(Conn(), "js/core.js")
    assert ok.status_code == 200
    assert ok.body == b"console.log(1)"
    for bad in (
        "../index.html", "/etc/passwd", "js/../index.html", "js/nope.js", "js/core.txt",
    ):
        out = surface._serve_static(Conn(), bad)
        assert out[1] == 404, bad


def test_page_fingerprint_covers_web_assets(tmp_path: Path):
    html = _site(tmp_path)
    surface = ScreenSurface(
        ScreenModel(), MockAudioSource(), send_signal=lambda _m: None,
        self_identity="test", html_path=html,
    )
    v1 = surface._page_ver()
    assert v1
    (tmp_path / "web" / "js" / "core.js").write_text("console.log(2)", encoding="utf-8")
    assert surface._page_ver() != v1


# -- input-box attachments: images become image contents, paths become text lines --


def test_say_with_image_attachment_carries_image_content():
    sent = []
    surface = ScreenSurface(
        ScreenModel(), MockAudioSource(), send_signal=sent.append,
        self_identity="test", html_path=Path("."),
    )
    surface._say("看这张", [
        {"kind": "image", "mime": "image/png", "data": "iVBORw0KGgo="},
        {"kind": "path", "path": "/tmp/a.log"},
    ])
    assert len(sent) == 1
    msg = sent[0].messages[0]
    kinds = [c["type"] for c in msg.contents]
    assert kinds == ["text", "image"]
    assert "看这张" in msg.contents[0]["text"]
    assert "/tmp/a.log" in msg.contents[0]["text"]
    assert msg.contents[1]["source"]["media_type"] == "image/png"
    assert msg.contents[1]["source"]["data"] == "iVBORw0KGgo="


def test_say_with_only_attachment_is_still_a_message():
    sent = []
    surface = ScreenSurface(
        ScreenModel(), MockAudioSource(), send_signal=sent.append,
        self_identity="test", html_path=Path("."),
    )
    surface._say("", [{"kind": "path", "path": "/tmp/x.txt"}])
    assert len(sent) == 1
    assert "/tmp/x.txt" in sent[0].messages[0].contents[0]["text"]


def test_say_with_nothing_is_not_sent():
    sent = []
    surface = ScreenSurface(
        ScreenModel(), MockAudioSource(), send_signal=sent.append,
        self_identity="test", html_path=Path("."),
    )
    surface._say("   ", [])
    assert sent == []


@pytest.mark.asyncio
async def test_mic_partial_carries_clause_text_for_stacked_display():
    surface, said = _mic_surface()
    surface._mic_mode = "ptt"
    sent = []

    async def _fake_send(conn, frame):
        sent.append(frame)

    surface._send = _fake_send
    await surface._mic_loop(_astream([
        _event("partial", "你", ""),
        _event("clause", "你好", "你好"),
        _event("tail", "你好"),
    ]))
    partials = [f for f in sent if f["type"] == "mic_partial"]
    assert [(f["phase"], f["text"], f["clause"]) for f in partials] == [
        ("partial", "你", ""),
        ("clause", "你好", "你好"),
        ("tail", "你好", ""),
    ]
