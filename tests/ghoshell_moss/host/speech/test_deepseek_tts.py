"""DeepSeek TTS — WebSocket 流式 batch + provider 降级选择."""

import asyncio
import json

import numpy as np
import pytest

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
    # 句内文本合并成一条请求 (按句切, 不按 token 切): 句子到 commit 才完整.
    assert events[0] == {"event": "text", "text": "你好世界"}
    assert events[1] == {"event": "finish_text"}
    clauses = batch.clauses()
    assert [c.text for c in clauses] == ["你好世界"]
    assert clauses[0].words[-1].end_time == pytest.approx(3 / 24000)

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


def test_new_batch_tone_selects_that_speakers_voice_id():
    """say(tone="tide") must reach the wire as voice_id=tide, not the current voice_id.

    The regression: `new_batch(tone=...)` chose the speaker conf by tone but then
    took `voice_id` from `self._current_voice` (always the current speaker's id),
    so one-off tone switches were silently pinned to the current speaker.
    """
    tts = DeepSeekTTS(conf=DeepSeekTTSConf(api_key="sk-test"))
    batch = tts.new_batch(tone="tide")
    assert batch._voice_id == "tide"
    assert batch._tone == "tide"
    # a one-off tone does not become the current default
    assert tts.current_tone() == "stella"

    # explicit voice still wins over the tone's speaker default
    batch = tts.new_batch(tone="tide", voice={"voice_id": "stella"})
    assert batch._voice_id == "stella"
    assert tts.new_batch(tone="tide", voice={"voice_id": "custom"})._voice_id == "custom"


def test_new_batch_without_tone_keeps_the_current_voice():
    tts = DeepSeekTTS(conf=DeepSeekTTSConf(api_key="sk-test"))
    tts.use_tone("tide")
    assert tts.current_tone() == "tide"
    assert tts.new_batch()._voice_id == "tide"
    assert tts.new_batch(tone="")._voice_id == "tide"

    tts.set_voice({"voice_id": "stella"})
    assert tts.new_batch()._voice_id == "stella"


def _patch_connect_seq(monkeypatch, ws_list: list):
    """Each connect() call takes the next fake ws (one per sentence)."""
    it = iter(ws_list)

    def fake_connect(url, **kwargs):
        return _FakeConnectCM(next(it))

    monkeypatch.setattr(tts_mod, "connect", fake_connect)


@pytest.mark.asyncio
async def test_sentences_are_separate_requests_with_cumulative_clause_timing(monkeypatch):
    """每个句子一条 TTS 请求; clause 的 end_time 是累计的真实音频时长."""
    ws1 = _FakeWS(pre_frames=[b"\x00\x00" * 2400], post_frames=[_finish()])   # 0.1s @24k
    ws2 = _FakeWS(pre_frames=[b"\x00\x00" * 4800], post_frames=[_finish()])   # 0.2s @24k
    _patch_connect_seq(monkeypatch, [ws1, ws2])

    tts = DeepSeekTTS(conf=DeepSeekTTSConf(api_key="sk-test"))
    await tts.start()
    batch = tts.new_batch(batch_id="b-sentences")
    await batch.start()
    batch.feed("第一句。第二")
    batch.feed("句！")
    batch.commit()

    items = [item async for item in batch.items()]
    await batch.wait_done(timeout=2.0)

    assert len(items) >= 2
    # two sentences → two separate requests, each carrying only its own sentence
    assert [json.loads(x)["text"] for x in ws1.sent if "text" in json.loads(x)] == ["第一句。"]
    assert [json.loads(x)["text"] for x in ws2.sent if "text" in json.loads(x)] == ["第二句！"]
    clauses = batch.clauses()
    assert [c.text for c in clauses] == ["第一句。", "第二句！"]
    assert clauses[0].words[-1].end_time == pytest.approx(0.1)
    assert clauses[1].words[-1].end_time == pytest.approx(0.3)


@pytest.mark.asyncio
async def test_tail_without_punctuation_is_flushed_at_commit(monkeypatch):
    ws = _FakeWS(pre_frames=[b"\x01\x00"], post_frames=[_finish()])
    _patch_connect(monkeypatch, ws)
    tts = DeepSeekTTS(conf=DeepSeekTTSConf(api_key="sk-test"))
    await tts.start()
    batch = tts.new_batch()
    await batch.start()
    batch.feed("没有标点")
    batch.commit()
    _ = [item async for item in batch.items()]
    await batch.wait_done(timeout=2.0)
    assert [json.loads(x)["text"] for x in ws.sent if "text" in json.loads(x)] == ["没有标点"]
    assert [c.text for c in batch.clauses()] == ["没有标点"]
