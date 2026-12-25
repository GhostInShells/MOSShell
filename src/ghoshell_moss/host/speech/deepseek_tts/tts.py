"""DeepSeek TTS 实现 — WebSocket 流式语音合成。

协议 (官方文档 https://api-docs.deepseek.com/zh-cn/guides/tts/):
  - 连 wss://api.deepseek.com/v1/tools/tts?voice_id=stella|tide&format=pcm
    鉴权: Connection header `Authorization: Bearer <DEEPSEEK_API_KEY>`
  - 文本消息: {"event": "text", "text": "..."}; 最后 {"event": "finish_text"}
  - 二进制帧: 24 kHz / 16-bit signed / mono raw PCM
  - 结束文本消息: {"event": "finish", "code": "success" | 错误码, "message": "..."}

DeepSeek 的分句在服务端不可见 (无 clause 事件), 所以 clauses() 恒为空.
"""
import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any, Optional
from urllib.parse import urlencode, urlsplit, urlunsplit

import numpy as np
from ghoshell_common.contracts import LoggerItf
from websockets import connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK

from ghoshell_moss.contracts.speech import (
    TTS,
    AudioFormat,
    SpeechClause,
    TTSAudioCallback,
    TTSBatch,
    TTSInfo,
    TTSItem,
    Word,
    speech_tail,
)
from ghoshell_moss.core.helpers.asyncio_utils import ThreadSafeEvent
from ghoshell_moss.message import unique_id

from .config import DeepSeekTTSConf, DeepSeekVoiceConf

__all__ = [
    "DeepSeekTTS",
    "DeepSeekTTSBatch",
]


def _build_ws_url(conf: DeepSeekTTSConf, voice_id: str) -> str:
    """ws_url 上拼查询参数 (voice_id / format=pcm / filter_markdown)."""
    parts = urlsplit(conf.ws_url)
    query = dict(
        voice_id=voice_id,
        format="pcm",
        filter_markdown="true" if conf.filter_markdown else "false",
    )
    encoded = urlencode(query)
    merged = f"{parts.query}&{encoded}" if parts.query else encoded
    return urlunsplit((parts.scheme, parts.netloc, parts.path, merged, parts.fragment))


#: 句子边界 — 中文/英文句读 + 换行; 英文句点只有跟空白才算 (avoid 3.14 / e.g.).
_SENTENCE_END = re.compile(r"[。！？!?；;\n]+|\.(?=\s)")


def _next_sentence_end(buf: str) -> int:
    """Where the first complete sentence ends in ``buf`` (index after boundary), -1 if none."""
    m = _SENTENCE_END.search(buf)
    return m.end() if m else -1


class DeepSeekTTSBatch(TTSBatch):
    """一个 DeepSeek TTS 会话 = 一个 batch; 每个句子一条 WebSocket 请求.

    DeepSeek TTS 没有服务端分句事件 (clauses() 原本恒空). 这里把文本按句切段,
    一句一个合成请求、顺序合成顺序播放; 每句的音频时长写成该句 SpeechClause 的
    words[].end_time (累计), 让说侧在真实播放边界触发 clause, 而不是按文本标点预切.
"""

    def __init__(
            self,
            *,
            loop: Optional[asyncio.AbstractEventLoop],
            conf: DeepSeekTTSConf,
            api_key: str,
            voice_id: str,
            batch_id: str = "",
            tone: str = "",
            voice: dict[str, Any] | None = None,
            logger: LoggerItf,
            callback: Optional[TTSAudioCallback] = None,
    ):
        self._conf = conf
        self._api_key = api_key
        self._voice_id = voice_id
        self._loop = loop
        self._tone = tone
        self._voice = voice or {}
        self._logger = logger
        self._callback = callback

        self._batch_id = batch_id or unique_id()
        self._committed = False
        self._full_text = ""
        self._exception: Optional[Exception] = None

        self._started = ThreadSafeEvent()
        self._done = ThreadSafeEvent()
        self._chunks: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self._sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._pending_text = ""
        self._clauses: list[SpeechClause] = []
        self._clause_seconds = 0.0
        self._task: Optional[asyncio.Task] = None
        self._sentinel_sent = False
        self._log_prefix = f"[DeepSeekTTSBatch][id={self._batch_id} tone={self._tone}]"

    # ── TTSBatch contract ──

    def batch_id(self) -> str:
        return self._batch_id

    def with_callback(self, callback: TTSAudioCallback) -> None:
        self._callback = callback

    def feed(self, text: str) -> None:
        if self._done.is_set() or not text:
            return
        self._call_in_loop(self._feed_in_loop, text)

    def _feed_in_loop(self, text: str) -> None:
        self._full_text += text
        self._pending_text += text
        while True:
            end = _next_sentence_end(self._pending_text)
            if end < 0:
                break
            sentence = self._pending_text[:end].strip()
            self._pending_text = self._pending_text[end:]
            if sentence:
                self._sentence_queue.put_nowait(sentence)

    def commit(self) -> None:
        if self._committed:
            return
        self._committed = True
        self._logger.info("%s committed", self._log_prefix)
        self._call_in_loop(self._enqueue_tail)

    def _enqueue_tail(self) -> None:
        tail = self._pending_text.strip()
        self._pending_text = ""
        if tail:
            self._sentence_queue.put_nowait(tail)
        self._sentence_queue.put_nowait(None)

    def clauses(self) -> list[SpeechClause]:
        """每句一个 SpeechClause — words[].end_time 是该句结束时的累计音频秒数."""
        return list(self._clauses)

    def is_committed(self) -> bool:
        return self._committed

    def is_closed(self) -> bool:
        return self._done.is_set()

    def is_started(self) -> bool:
        return self._started.is_set()

    async def start(self) -> None:
        if self._started.is_set():
            return
        self._loop = asyncio.get_running_loop()
        self._started.set()
        self._task = asyncio.create_task(self._run())

    async def wait_done(self, timeout: float | None = None):
        if timeout is not None and timeout > 0.0:
            await asyncio.wait_for(self._done.wait(), timeout=timeout)
        else:
            await self._done.wait()
        if self._exception is not None:
            raise self._exception

    async def close(self) -> None:
        if self._done.is_set():
            return
        self._done.set()
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._put_sentinel()
        self._logger.info("%s closed", self._log_prefix)

    async def items(self) -> AsyncIterator[TTSItem]:
        if not self._started.is_set():
            return
        prev_chunk: Optional[np.ndarray] = None
        while True:
            chunk = await self._chunks.get()
            if chunk is None:
                if prev_chunk is not None:
                    yield self._make_item(prev_chunk, tail_text=True)
                return
            if prev_chunk is not None:
                yield self._make_item(prev_chunk, tail_text=False)
            prev_chunk = chunk

    def fail(self, err: Exception) -> None:
        if self._exception is None:
            self._exception = err
        self._done.set()
        self._put_sentinel()

    # ── internals ──

    def _call_in_loop(self, fn, *args) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is loop:
                fn(*args)
            else:
                loop.call_soon_threadsafe(fn, *args)
        else:
            fn(*args)

    def _put_sentinel(self) -> None:
        if self._sentinel_sent:
            return
        self._sentinel_sent = True
        try:
            self._chunks.put_nowait(None)
        except RuntimeError:
            # 没有运行中的 loop 时 put_nowait 也可以; 这里兜底只防极端竞态.
            pass

    def _make_item(self, audio: np.ndarray, *, tail_text: bool) -> TTSItem:
        return TTSItem(
            tone=self._tone,
            voice=self._voice,
            audio_format=AudioFormat.PCM_S16LE.value,
            channels=1,
            sample_rate=self._conf.sample_rate,
            audio=audio,
            text=speech_tail(self._full_text) if tail_text else "",
        )

    async def _run(self) -> None:
        try:
            while True:
                sentence = await self._sentence_queue.get()
                if sentence is None:
                    break
                await self._run_sentence(sentence)
            self._done.set()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not self._done.is_set():
                self.fail(e)
        finally:
            self._done.set()
            self._put_sentinel()

    async def _run_sentence(self, sentence: str) -> None:
        """Synthesize one sentence over its own WebSocket request; record its clause."""
        url = _build_ws_url(self._conf, self._voice_id)
        headers = {"Authorization": f"Bearer {self._api_key}"}
        samples = 0
        async with connect(
                url,
                additional_headers=headers,
                open_timeout=self._conf.request_timeout,
        ) as ws:
            send_task = asyncio.create_task(self._send_sentence(ws, sentence))
            try:
                async for message in ws:
                    if isinstance(message, (bytes, bytearray)):
                        data = bytes(message)
                        if len(data) % 2 != 0:
                            data = data[: len(data) - 1]
                        if not data:
                            continue
                        np_chunk = np.frombuffer(data, dtype=np.int16)
                        samples += len(np_chunk)
                        if self._callback is not None:
                            self._callback(np_chunk)
                        self._chunks.put_nowait(np_chunk)
                        continue
                    try:
                        data = json.loads(message)
                    except (TypeError, ValueError):
                        self._logger.warning("%s ignore non-JSON message", self._log_prefix)
                        continue
                    if data.get("event") == "finish":
                        code = data.get("code", "")
                        if code != "success":
                            msg = data.get("message", "")
                            self._logger.error(
                                "%s finish with error %s: %s", self._log_prefix, code, msg
                            )
                            raise RuntimeError(f"DeepSeek TTS failed: {code}: {msg}")
                        break
            finally:
                if not send_task.done():
                    send_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await send_task
        duration = samples / float(self._conf.sample_rate) if self._conf.sample_rate else 0.0
        start = self._clause_seconds
        end = start + duration
        self._clause_seconds = end
        if sentence.strip():
            # No word timings from DeepSeek: one synthetic word spanning the sentence's
            # own audio duration, so the speech layer aligns the clause to real playback.
            self._clauses.append(SpeechClause(
                text=sentence,
                words=[Word.model_validate({
                    "word": sentence,
                    "startTime": start,
                    "endTime": end,
                })],
            ))

    async def _send_sentence(self, ws, sentence: str) -> None:
        try:
            await ws.send(json.dumps({"event": "text", "text": sentence}))
            await ws.send(json.dumps({"event": "finish_text"}))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.fail(e)


class DeepSeekTTS(TTS):
    """DeepSeek 原生 TTS — 每个 batch 一条 WebSocket."""

    def __init__(
            self,
            *,
            conf: DeepSeekTTSConf | None = None,
            logger: LoggerItf | None = None,
    ):
        self._logger = logger or logging.getLogger("moss")
        self._log_prefix = "[DeepSeekTTS]"

        self._conf = conf or DeepSeekTTSConf()
        self._api_key = self._conf.unwrap_env(self._conf.api_key)
        self._current_speaker: str = self._conf.default_speaker
        self._current_speaker_conf: DeepSeekVoiceConf = self._conf.default_speaker_conf()
        self._current_voice: dict[str, Any] = {"voice_id": self._current_speaker_conf.voice_id}

        self._running_loop: Optional[asyncio.AbstractEventLoop] = None
        self._starting = False
        self._started = False
        self._closing = False
        self._closed_event = ThreadSafeEvent()
        self._active_batches: set[DeepSeekTTSBatch] = set()

    # ── TTS contract ──

    def get_info(self) -> TTSInfo:
        return self._conf.to_tts_info(self._current_speaker)

    def use_tone(self, config_key: str) -> None:
        if config_key not in self._conf.speakers:
            raise LookupError(f"voice '{config_key}' not found")
        self._current_speaker = config_key
        self._current_speaker_conf = self._conf.speakers[config_key].model_copy(deep=True)
        self._current_voice = {"voice_id": self._current_speaker_conf.voice_id}

    def current_tone(self) -> str:
        return self._current_speaker

    def set_voice(self, config: dict[str, Any]) -> None:
        if isinstance(config, dict) and config.get("voice_id"):
            self._current_voice = {"voice_id": str(config["voice_id"])}

    def get_voice(self) -> dict[str, Any]:
        return dict(self._current_voice)

    def new_batch(
            self,
            batch_id: str = "",
            *,
            callback: TTSAudioCallback | None = None,
            voice: dict[str, Any] | None = None,
            tone: str | None = None,
    ) -> TTSBatch:
        if self._closing:
            raise RuntimeError("TTS is closed")
        loop = self._running_loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
        speaker_conf = self._current_speaker_conf
        # An explicit speaker wins over the remembered voice: the tone selects the
        # speaker conf AND that speaker's default voice_id. `_current_voice` already
        # carries the current speaker's voice_id, so taking it verbatim would pin
        # every one-off `say(tone=...)` back to the current speaker (tide → stella).
        if tone:
            speaker_conf = self._conf.speakers.get(tone, speaker_conf)
        effective_voice = dict(self._current_voice)
        if tone and tone in self._conf.speakers:
            effective_voice["voice_id"] = speaker_conf.voice_id
        if voice:
            effective_voice.update(voice)
        voice_id = effective_voice.get("voice_id") or speaker_conf.voice_id
        batch = DeepSeekTTSBatch(
            loop=loop,
            conf=self._conf,
            api_key=self._api_key,
            voice_id=voice_id,
            batch_id=batch_id,
            tone=tone or self._current_speaker,
            voice=effective_voice,
            logger=self._logger,
            callback=callback,
        )
        self._active_batches.add(batch)
        return batch

    async def start(self) -> None:
        if self._starting:
            return
        self._starting = True
        self._running_loop = asyncio.get_running_loop()
        self._started = True
        self._logger.info("%s started", self._log_prefix)

    async def clear(self) -> None:
        batches = list(self._active_batches)
        self._active_batches.clear()
        for batch in batches:
            await batch.close()

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        await self.clear()
        self._closed_event.set()
        self._logger.info("%s closed", self._log_prefix)
