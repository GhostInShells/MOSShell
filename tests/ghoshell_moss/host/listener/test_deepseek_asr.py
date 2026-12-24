"""DeepSeek ASR — 本地静音判停切句 → WAV → CLAUSE/TAIL + provider 降级选择."""

import asyncio
import contextlib
import io
import logging
import wave

import numpy as np
import pytest

from ghoshell_moss.contracts.asr import ASRWithCorpus, RecognitionPhase, adaptive_noise_gate_factory
from ghoshell_moss.contracts.audio import AudioChunk, AudioFrameMeta
from ghoshell_moss.host.listener.deepseek_asr import DeepSeekASR, DeepSeekASRConf
from ghoshell_moss.host.listener.deepseek_asr import asr as asr_mod
from ghoshell_moss.host.providers.audio_asr_provider import AudioASRProvider

_SR = 16000
#: 一个 100ms 的 16k 单声道帧.
_FRAME = 1600


def _chunk(samples: np.ndarray, rms_db: float, seq: int = 0) -> AudioChunk:
    return AudioChunk(
        seq=seq,
        samples=np.asarray(samples, dtype=np.int16),
        meta=AudioFrameMeta(rms_db=rms_db, is_silent=rms_db < -50.0),
    )


def _voice(seq: int = 0) -> AudioChunk:
    return _chunk(np.ones(_FRAME, dtype=np.int16), -20.0, seq=seq)


def _silence(seq: int = 0) -> AudioChunk:
    return _chunk(np.zeros(_FRAME, dtype=np.int16), -96.0, seq=seq)


async def _chunks(*chunks: AudioChunk):
    for chunk in chunks:
        yield chunk


# ── ASR contract surface ──


def test_get_info_and_configure_expose_local_vad_only():
    asr = DeepSeekASR(DeepSeekASRConf(api_key="sk-test"))
    assert not isinstance(asr, ASRWithCorpus)
    info = asr.get_info()
    assert info.sample_rate == _SR
    assert info.vad_end_window_ms == 800
    assert set(info.params) == {"end_window_size"}
    assert "end_window_size" in info.params_schema["properties"]

    asr.configure({"end_window_size": 1200})
    assert asr.get_info().vad_end_window_ms == 1200
    assert asr.get_info().params["end_window_size"] == 1200


# ── recognition ──


@pytest.mark.asyncio
async def test_silence_cut_sends_wav_and_emits_clause_then_tail(monkeypatch):
    calls: list[tuple] = []

    async def fake_request(base_url, api_key, wav_bytes, timeout):
        calls.append((base_url, api_key, wav_bytes, timeout))
        return "你好"

    monkeypatch.setattr(asr_mod, "_request_asr", fake_request)

    asr = DeepSeekASR(DeepSeekASRConf(api_key="sk-test"))
    segments = []
    stream = asr.recognize(_chunks(*(_voice(i) for i in range(3)), *(_silence(i) for i in range(8))))
    stream.on_segment(segments.append)

    events = [event async for event in stream]
    phases = [event.phase for event in events]
    assert phases == [RecognitionPhase.FIRST, RecognitionPhase.CLAUSE, RecognitionPhase.TAIL]
    assert events[0].text == "你好"
    assert events[1].clause is not None
    assert events[1].clause.text == "你好"
    assert events[2].text == "你好"

    assert len(calls) == 1
    _, api_key, wav_bytes, _ = calls[0]
    assert api_key == "sk-test"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == _SR
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 3 * _FRAME

    assert len(segments) == 1
    assert segments[0].text == "你好"
    assert [c.text for c in segments[0].clauses] == ["你好"]


@pytest.mark.asyncio
async def test_pure_silence_produces_no_events_and_no_request(monkeypatch):
    calls: list[int] = []

    async def fake_request(*args, **kwargs):
        calls.append(1)
        return "不该发生"

    monkeypatch.setattr(asr_mod, "_request_asr", fake_request)

    asr = DeepSeekASR(DeepSeekASRConf(api_key="sk-test"))
    events = [event async for event in asr.recognize(_chunks(*(_silence(i) for i in range(10))))]
    assert events == []
    assert calls == []


@pytest.mark.asyncio
async def test_commit_flushes_clause_and_tail(monkeypatch):
    async def fake_request(*args, **kwargs):
        return "好的"

    monkeypatch.setattr(asr_mod, "_request_asr", fake_request)

    asr = DeepSeekASR(DeepSeekASRConf(api_key="sk-test"))
    gate = asyncio.Event()
    audio_open = asyncio.Event()

    seen: list[int] = []

    def gate_factory():
        def _gate(chunk: AudioChunk) -> AudioChunk | None:
            if chunk.meta.is_silent:
                return None
            seen.append(chunk.seq)
            if len(seen) >= 3:
                gate.set()
            return chunk
        return _gate

    async def audio():
        for i in range(3):
            yield _voice(i)
        await audio_open.wait()

    stream = asr.recognize(audio(), gate_factory=gate_factory)
    events = []

    async def consume():
        async for event in stream:
            events.append(event)

    task = asyncio.create_task(consume())
    try:
        # 门控被调用 ⇒ 该语音帧已进入当前句缓冲 (之后的步骤同步完成).
        await asyncio.wait_for(gate.wait(), timeout=2.0)
        stream.commit()
        for _ in range(100):
            if any(event.phase == RecognitionPhase.TAIL for event in events):
                break
            await asyncio.sleep(0.02)
    finally:
        audio_open.set()
        await stream.close()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    phases = [event.phase for event in events]
    assert phases == [RecognitionPhase.FIRST, RecognitionPhase.CLAUSE, RecognitionPhase.TAIL]
    assert events[2].text == "好的"


# ── provider 降级选择 ──


def _provider(tmp_path, environ):
    from ghoshell_container import Container
    from ghoshell_moss.contracts.configs import ConfigStore, YamlConfigStore
    from ghoshell_moss.contracts.logger import LoggerItf
    from ghoshell_moss.contracts.workspace import LocalStorage
    from ghoshell_moss.host.providers.audio_asr_provider import (
        SeedASRServiceProvider,
        DeepSeekASRServiceProvider,
    )

    store = YamlConfigStore(LocalStorage(tmp_path), environ=environ)
    con = Container()
    con.set(ConfigStore, store)
    con.set(LoggerItf, logging.getLogger("test"))
    # openbox-registered implementation providers: each binds its own class.
    con.register(SeedASRServiceProvider(), DeepSeekASRServiceProvider())
    return AudioASRProvider().factory(con)


def test_asr_provider_falls_back_to_deepseek(tmp_path):
    asr = _provider(tmp_path, {"DEEPSEEK_API_KEY": "sk-test"})
    assert isinstance(asr.current(), DeepSeekASR)
    assert asr.current_provider() == "deepseek_asr"


def test_asr_provider_degrades_to_null_without_any_key(tmp_path):
    from ghoshell_moss.core.asr import NullASR

    asr = _provider(tmp_path, {})
    assert isinstance(asr, NullASR)


def test_asr_provider_stays_volcengine_with_seed_key(tmp_path):
    from ghoshell_moss.host.listener.volcengine_sauc import VolcengineSaucASR

    asr = _provider(tmp_path, {"SEED_API_KEY": "seed-key"})
    assert isinstance(asr.current(), VolcengineSaucASR)


def test_asr_provider_use_env_picks_deepseek(tmp_path):
    asr = _provider(tmp_path, {
        "SEED_API_KEY": "seed-key",
        "DEEPSEEK_API_KEY": "sk-test",
        "MOSS_ASR_PROVIDER": "deepseek_asr",
    })
    assert isinstance(asr.current(), DeepSeekASR)


@pytest.mark.asyncio
async def test_asr_manager_switches_provider_at_runtime(tmp_path):
    asr = _provider(tmp_path, {
        "SEED_API_KEY": "seed-key",
        "DEEPSEEK_API_KEY": "sk-test",
    })
    assert asr.current_provider() == "seed_asr"
    result = await asr.switch("deepseek_asr")
    assert "deepseek_asr" in result
    assert asr.current_provider() == "deepseek_asr"
    assert isinstance(asr.current(), DeepSeekASR)


@pytest.mark.asyncio
async def test_asr_manager_switch_to_unknown_alias_keeps_current(tmp_path):
    asr = _provider(tmp_path, {"DEEPSEEK_API_KEY": "sk-test"})
    with pytest.raises(LookupError, match="nope"):
        await asr.switch("nope")
    assert asr.current_provider() == "deepseek_asr"


@pytest.mark.asyncio
async def test_max_clause_seconds_forces_cut_without_silence(monkeypatch):
    """单句语音超过 max_clause_seconds 时主动切句, 不靠静音."""
    calls: list[bytes] = []

    async def fake_request(base_url, api_key, wav_bytes, timeout):
        calls.append(wav_bytes)
        return f"第{len(calls)}句"

    monkeypatch.setattr(asr_mod, "_request_asr", fake_request)

    conf = DeepSeekASRConf(api_key="sk-test")
    conf.max_clause_seconds = 0.5  # 16k → 8000 samples = 5 帧
    asr = DeepSeekASR(conf)
    stream = asr.recognize(_chunks(*(_voice(i) for i in range(8))))
    events = [event async for event in stream]
    clauses = [e for e in events if e.phase == RecognitionPhase.CLAUSE]
    assert len(clauses) == 2
    assert len(calls) == 2
    # 每段 WAV 都不超过 0.5s (留一帧触发边界)
    for wav_bytes in calls:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnframes() / wf.getframerate() <= 0.5


# ── noise / adaptive gate ──


@pytest.mark.asyncio
async def test_noise_above_old_fixed_threshold_is_gated(monkeypatch):
    """稳态房间噪声高于旧的固定阈值 (-50 dB) 时, 自适应噪声底把它学成静音: 无请求、无事件."""
    calls: list[int] = []

    async def fake_request(*args, **kwargs):
        calls.append(1)
        return "不该发生"

    monkeypatch.setattr(asr_mod, "_request_asr", fake_request)

    asr = DeepSeekASR(DeepSeekASRConf(api_key="sk-test"))
    noise = [_chunk(np.ones(_FRAME, dtype=np.int16), -45.0, seq=i) for i in range(30)]
    events = [event async for event in asr.recognize(_chunks(*noise))]
    assert events == []
    assert calls == []


@pytest.mark.asyncio
async def test_short_speech_burst_is_dropped_without_request(monkeypatch):
    """短于 min_speech_ms 的候选段是 click/pop: 不发请求, 也不产生空 TAIL."""
    calls: list[int] = []

    async def fake_request(*args, **kwargs):
        calls.append(1)
        return "不该发生"

    monkeypatch.setattr(asr_mod, "_request_asr", fake_request)

    asr = DeepSeekASR(DeepSeekASRConf(api_key="sk-test"))
    # 1 帧 = 100ms < 默认 300ms
    events = [event async for event in asr.recognize(
        _chunks(_voice(), *(_silence(i) for i in range(8)))
    )]
    assert events == []
    assert calls == []


@pytest.mark.asyncio
async def test_empty_asr_text_emits_no_event_and_no_tail(monkeypatch):
    """有效语音送识别但返回空文本: 不产生 FIRST/CLAUSE/TAIL, 也不回调 segment."""
    calls: list[int] = []

    async def fake_request(*args, **kwargs):
        calls.append(1)
        return "   "

    monkeypatch.setattr(asr_mod, "_request_asr", fake_request)

    asr = DeepSeekASR(DeepSeekASRConf(api_key="sk-test"))
    segments = []
    stream = asr.recognize(_chunks(
        *(_voice(i) for i in range(3)), *(_silence(i) for i in range(8))
    ))
    stream.on_segment(segments.append)
    events = [event async for event in stream]
    assert events == []
    assert segments == []
    assert len(calls) == 1


def test_adaptive_noise_gate_tracks_background_and_passes_speech():
    gate = adaptive_noise_gate_factory()()
    noise = _chunk(np.ones(_FRAME, dtype=np.int16), -45.0)
    voice = _chunk(np.ones(_FRAME, dtype=np.int16), -20.0)
    # -45 低于初始阈值 (-50 + 8 = -42) → 立即判静音 (旧的固定阈值 -50 会误判为语音)
    assert gate(noise) is None
    for _ in range(20):
        assert gate(noise) is None
    assert gate(voice) is voice
    assert gate(noise) is None
