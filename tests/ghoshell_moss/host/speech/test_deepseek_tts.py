"""DeepSeek TTS — WebSocket 流式 batch + provider 降级选择."""

import asyncio
import json
import logging

import numpy as np
import pytest

from ghoshell_moss.host.providers.tts_service_provider import TTSManagerConfig, TTSServiceProvider
from ghoshell_moss.host.speech.deepseek_tts import DeepSeekTTS, DeepSeekTTSConf
from ghoshell_moss.host.speech.deepseek_tts import tts as tts_mod


class _FakeWS:
    """最小 WS 替身: 先吐 pre_frames, 收到 finish_text 后再吐 post_frames."""

    def __init__(self, pre_frames: list, post_frames: list):
        self._pre = list(pre_frames)
        self._post = list(post_frames)
        self._finish_text_sent = asyncio.Event()
        self.sent: list[str] = []

    async def send(self, data: str) -> None:
        self.sent.append(data)
        try:
            payload = json.loads(data)
        except ValueError:
            return
        if payload.get("event") == "finish_text":
            self._finish_text_sent.set()

    async def __aiter__(self):
        for frame in self._pre:
            yield frame
        await asyncio.wait_for(self._finish_text_sent.wait(), timeout=2.0)
        for frame in self._post:
            yield frame


class _FakeConnectCM:
    def __init__(self, ws: _FakeWS):
        self._ws = ws

    async def __aenter__(self):
        return self._ws

    async def __aexit__(self, *args):
        return False


def _patch_connect(monkeypatch, ws: _FakeWS):
    captured: dict = {}

    def fake_connect(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _FakeConnectCM(ws)

    monkeypatch.setattr(tts_mod, "connect", fake_connect)
    return captured


def _finish(code: str = "success", message: str = "") -> str:
    return json.dumps({"event": "finish", "code": code, "message": message})


@pytest.mark.asyncio
async def test_batch_streams_audio_and_commit(monkeypatch):
    ws = _FakeWS(
        pre_frames=[b"\x01\x00\x02\x00", b"\x03\x00"],
        post_frames=[_finish()],
    )
    captured = _patch_connect(monkeypatch, ws)

    tts = DeepSeekTTS(conf=DeepSeekTTSConf(api_key="sk-test"))
    await tts.start()
    received: list[np.ndarray] = []
    batch = tts.new_batch(batch_id="b1", callback=received.append)
    await batch.start()
    batch.feed("你好")
    batch.feed("世界")
    batch.commit()

    items = [item async for item in batch.items()]
    await batch.wait_done(timeout=2.0)

    audio = np.concatenate([item["audio"] for item in items])
    assert audio.tolist() == [1, 2, 3]
    assert np.concatenate(received).tolist() == [1, 2, 3]
    assert items[-1]["text"]  # 尾帧带尾文本
    assert all(item["sample_rate"] == 24000 for item in items)
    assert all(item["channels"] == 1 for item in items)

    events = [json.loads(s) for s in ws.sent]
    assert events[0] == {"event": "text", "text": "你好"}
    assert events[1] == {"event": "text", "text": "世界"}
    assert events[2] == {"event": "finish_text"}

    assert "voice_id=stella" in captured["url"]
    assert "format=pcm" in captured["url"]
    assert captured["kwargs"]["additional_headers"]["Authorization"] == "Bearer sk-test"


@pytest.mark.asyncio
async def test_batch_error_finish_fails(monkeypatch):
    ws = _FakeWS(
        pre_frames=[],
        post_frames=[_finish("content_filter", "blocked")],
    )
    _patch_connect(monkeypatch, ws)

    tts = DeepSeekTTS(conf=DeepSeekTTSConf(api_key="sk-test"))
    await tts.start()
    batch = tts.new_batch(batch_id="b2")
    await batch.start()
    batch.feed("测试")
    batch.commit()

    with pytest.raises(RuntimeError, match="content_filter"):
        await batch.wait_done(timeout=2.0)


def test_get_info_voices():
    tts = DeepSeekTTS(conf=DeepSeekTTSConf(api_key="sk-test"))
    info = tts.get_info()
    assert info.sample_rate == 24000
    assert "stella" in info.tones
    assert "tide" in info.tones
    assert info.current_tone == "stella"
    tts.use_tone("tide")
    assert tts.current_tone() == "tide"
    with pytest.raises(LookupError):
        tts.use_tone("no-such-voice")


# ── provider 降级选择 ──


def test_resolve_driver_falls_back_to_deepseek():
    conf = TTSManagerConfig().resolve(environ={"DEEPSEEK_API_KEY": "sk-test"})
    assert conf.use == "volcengine_stream_tts_model"
    assert conf.resolve_driver() == "deepseek_tts"


def test_resolve_driver_prefers_volcengine_when_key_present():
    conf = TTSManagerConfig().resolve(environ={
        "SEED_API_KEY": "seed",
        "DEEPSEEK_API_KEY": "sk-test",
    })
    assert conf.resolve_driver() == "volcengine_stream_tts_model"


def test_resolve_driver_raises_without_any_key():
    conf = TTSManagerConfig().resolve(environ={})
    with pytest.raises(ValueError):
        conf.resolve_driver()


class _FakeCon:
    def __init__(self, store, logger):
        self._store = store
        self._logger = logger

    def force_fetch(self, key):
        from ghoshell_moss.contracts.configs import ConfigStore
        from ghoshell_moss.contracts.logger import LoggerItf
        if key is ConfigStore:
            return self._store
        if key is LoggerItf:
            return self._logger
        raise LookupError(key)


def test_provider_factory_falls_back_to_deepseek(tmp_path):
    from ghoshell_moss.contracts.configs import YamlConfigStore
    from ghoshell_moss.contracts.workspace import LocalStorage

    store = YamlConfigStore(LocalStorage(tmp_path), environ={"DEEPSEEK_API_KEY": "sk-test"})
    con = _FakeCon(store, logging.getLogger("test"))
    tts = TTSServiceProvider().factory(con)
    assert isinstance(tts, DeepSeekTTS)
