"""Speech interruption 契约: 被 clear() 掐断的流留下痕迹, 模型能知道说到哪、还剩什么.

缺口: clear() 让流 close() → wait_played() 早退 → play() 正常返回, 和「播完了」
一模一样. 现在只有流自己回答 interruption(); Speech 留着最后一条记录; 报告只裁头尾
几个字.
"""
import asyncio

import numpy as np
import pytest

from ghoshell_moss.channels.speech_channel import SpeechChannel
from ghoshell_moss.contracts.speech import (
    TTS,
    PlaybackSample,
    SpeechClause,
    SpeechInterruption,
    TTSBatch,
    TTSInfo,
    TTSItem,
    Word,
    speech_head,
)
from ghoshell_moss.core.concepts.errors import CommandError, CommandErrorCode
from ghoshell_moss.core.speech.speech_module import (
    SpeechChannelModule,
    interruption_message,
    stopped_message,
)
from ghoshell_moss.core.speech.stream_tts_speech import BaseTTSSpeech
from ghoshell_moss.core.speech.virtual_player import VirtualStreamPlayer


def _pcm(seconds: float, sample_rate: int = 8000) -> np.ndarray:
    samples = int(seconds * sample_rate)
    return (np.sin(np.linspace(0, 2 * np.pi * 440 * seconds, samples)) * 8000).astype(np.int16)


class _ClauseTTSBatch(TTSBatch):
    """两句两段音频: 第一句在第一段 (0.4s) 就播完, 第二句的 clause 永远够不着.

    和 tests/.../host/speech/test_tts_stream_play.py 的 _ClauseTTSBatch 同一套时间轴.
    """

    def __init__(self, batch_id: str = "clause-batch"):
        self._id = batch_id
        self._text = ""
        self._started = False
        self._clauses: list[SpeechClause] = []

    def batch_id(self) -> str:
        return self._id

    def with_callback(self, callback) -> None:
        pass

    def feed(self, text: str) -> None:
        self._text += text

    def commit(self) -> None:
        pass

    async def start(self) -> None:
        self._started = True

    async def close(self) -> None:
        pass

    def is_committed(self) -> bool:
        return True

    def is_closed(self) -> bool:
        return False

    def is_started(self) -> bool:
        return self._started

    async def wait_done(self) -> None:
        pass

    def clauses(self) -> list[SpeechClause]:
        return list(self._clauses)

    async def items(self):
        self._clauses = []
        specs = [("第一句.", 0.4, 0.1), ("第二句.", 0.1, 0.9)]
        for text, audio_seconds, end_time in specs:
            self._clauses.append(
                SpeechClause(
                    text=text,
                    words=[Word.model_validate({"word": text, "endTime": end_time})],
                )
            )
            yield TTSItem(text="", audio=_pcm(audio_seconds), sample_rate=8000,
                          audio_format="s16le", channels=1, tone="", voice={})


class _ShortTTSBatch(_ClauseTTSBatch):
    """一句一段短音频 — 自然播到尽头."""

    def __init__(self, batch_id: str = "short-batch"):
        super().__init__(batch_id)

    async def items(self):
        self._clauses = []
        self._clauses.append(
            SpeechClause(
                text="一句.",
                words=[Word.model_validate({"word": "一句.", "endTime": 0.1})],
            )
        )
        yield TTSItem(text="", audio=_pcm(0.1), sample_rate=8000,
                      audio_format="s16le", channels=1, tone="", voice={})


class _ClauseTTS(TTS):
    def __init__(self, batch_cls=_ClauseTTSBatch):
        self._info = TTSInfo(sample_rate=8000, channels=1)
        self._batch_cls = batch_cls

    def new_batch(self, batch_id: str = "", *, callback=None, tone=None, voice=None) -> TTSBatch:
        return self._batch_cls(batch_id or "clause-batch")

    async def clear(self) -> None:
        pass

    def get_info(self) -> TTSInfo:
        return self._info

    def use_tone(self, config_key: str) -> None:
        pass

    def current_tone(self) -> str:
        return ""

    def set_voice(self, config: dict) -> None:
        pass

    def get_voice(self) -> dict:
        return {}

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        pass


def test_speech_head_takes_the_first_tokens_verbatim():
    assert speech_head("第一句.第二句.", 4) == "第一句."
    assert speech_head("hello world, again", 2) == "hello world"
    assert speech_head("", 4) == ""
    assert speech_head("abc", 0) == ""


def test_stopped_message_reports_unsaid_only_when_known():
    samples = [PlaybackSample(duration=1.5)]
    base = stopped_message(samples, "第一句.")
    assert "stopped at" in base
    assert "unsaid" not in base

    with_unsaid = stopped_message(samples, "第一句.", "第二句.")
    assert with_unsaid.startswith(base)
    assert "words unsaid: 第二句.…" in with_unsaid


def test_interruption_message_is_a_one_line_progress():
    record = SpeechInterruption(
        played_seconds=1.5, played_text="第一句.", unplayed_text="第二句.",
    )
    line = interruption_message(record)
    assert line.startswith("played 1.5s")
    assert "stopped at" in line
    assert "words unsaid: 第二句.…" in line


@pytest.mark.asyncio
async def test_cleared_stream_leaves_played_and_unplayed_report():
    """插话 clear 掐在半句 — 流必须留下「说到哪、还剩什么」."""
    player = VirtualStreamPlayer(sample_rate=8000, channels=1)
    speech = BaseTTSSpeech(player=player, tts=_ClauseTTS())
    await speech.start()

    stream = speech.new_segment()
    stream.feed("第一句.第二句.")
    stream.commit()
    play_task = asyncio.create_task(stream.play([]))
    for _ in range(400):
        if stream.played_text():
            break
        await asyncio.sleep(0.01)
    assert stream.played_text() == "第一句.", "测试前提: 第一句要真的播完"

    await speech.clear()
    await asyncio.wait_for(play_task, timeout=2.0)

    record = stream.interruption()
    assert record is not None, "被 clear 掐掉的流必须留下记录"
    assert record.played_text == "第一句."
    assert record.unplayed_text == "第二句."
    assert record.played_seconds > 0.0
    assert speech.last_interruption() is not None
    await speech.close()


@pytest.mark.asyncio
async def test_stream_played_to_the_end_reports_no_interruption():
    player = VirtualStreamPlayer(sample_rate=8000, channels=1)
    speech = BaseTTSSpeech(player=player, tts=_ClauseTTS(_ShortTTSBatch))
    await speech.start()

    stream = speech.new_segment()
    stream.feed("一句.")
    stream.commit()
    await stream.play([])

    assert stream.interruption() is None
    assert speech.last_interruption() is None
    await speech.close()


@pytest.mark.asyncio
async def test_state_line_reports_the_cut_and_clears_when_the_next_line_starts():
    """状态行是状态不是事件: 没有活流但上一句被掐 → cut 行; 下一句开口 → 清掉."""
    player = VirtualStreamPlayer(sample_rate=8000, channels=1)
    speech = BaseTTSSpeech(player=player, tts=_ClauseTTS())
    await speech.start()
    module = SpeechChannelModule(speech=speech)

    stream = speech.new_segment()
    stream.feed("第一句.第二句.")
    stream.commit()
    play_task = asyncio.create_task(stream.play([]))
    for _ in range(400):
        if stream.played_text():
            break
        await asyncio.sleep(0.01)
    await speech.clear()
    await asyncio.wait_for(play_task, timeout=2.0)

    messages = await module.get_context_messages()
    text = "\n".join(m.to_content_string() for m in messages)
    assert "last line cut" in text
    assert "第一句." in text

    speech.new_segment()
    messages = await module.get_context_messages()
    text = "\n".join(m.to_content_string() for m in messages)
    assert "last line cut" not in text
    await speech.close()


@pytest.mark.asyncio
async def test_say_command_reports_stopped_with_unsaid_when_cleared():
    """say 被 clear 掐断要报 STOPPED(301) 带进度 — 不是和播完一样的一句 played."""
    player = VirtualStreamPlayer(sample_rate=8000, channels=1)
    speech = BaseTTSSpeech(player=player, tts=_ClauseTTS())
    await speech.start()
    channel = SpeechChannel(name="speech", description="test", speech=speech)

    async def chunks():
        yield "第一句.第二句."

    say_task = asyncio.create_task(channel.say(chunks()))
    for _ in range(400):
        if any(s.played_text() for s in speech.streams()):
            break
        await asyncio.sleep(0.01)
    assert any(s.played_text() for s in speech.streams()), "测试前提: 第一句要真的播完"

    await speech.clear()
    with pytest.raises(CommandError) as exc:
        await asyncio.wait_for(say_task, timeout=2.0)
    assert exc.value.code == CommandErrorCode.STOPPED
    assert "stopped at" in str(exc.value)
    assert "unsaid" in str(exc.value)
    await speech.close()
