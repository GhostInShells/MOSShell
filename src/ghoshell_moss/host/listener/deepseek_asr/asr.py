"""DeepSeek ASR 实现 — 整段音频 HTTP 识别 + 本地静音判停。

DeepSeek `/v1/tools/asr` 不支持流式: 一次请求发送完整 16-bit PCM WAV / Ogg Opus
(≤8 MiB, ≤120s), 返回完整文本, 没有 partial。为了对齐 ``ASR`` 契约的流式事件,
这里做一层适配:

  - 默认门控用 ``adaptive_noise_gate_factory``: 跟踪房间噪声底 (noise floor),
    阈值 = 噪声底 + margin dB, 所以高于任何固定阈值的稳态背景噪声会被学成静音;
  - 用 chunk.meta (门控结果) + 采样计数做本地静音判停: 连续静音达
    ``end_window_size`` 判定一句结束 → 打包 WAV → POST /v1/tools/asr →
    发 ``CLAUSE``;
  - 候选段短于 ``min_speech_ms`` 按瞬时噪声丢弃 (无请求、无事件);
  - commit() 或音频耗尽时, 把未送出的当前句收尾; 只有产出有效文本的 segment
    才发 ``TAIL`` 并回调 (空识别结果不产生事件);
  - ``FIRST`` 在该 segment 的第一句文本产出时发一次; **不伪造 ``PARTIAL``**。
"""
import asyncio
import contextlib
import inspect
import io
import logging
import time
import wave
from collections.abc import AsyncIterable, Awaitable, Callable
from typing import Optional

import httpx
import numpy as np
from ghoshell_common.contracts import LoggerItf
from ghoshell_common.helpers import uuid

from ghoshell_moss.contracts.asr import (
    ASR,
    ASRInfo,
    AudioGate,
    AudioGateFactory,
    RecognitionClause,
    RecognitionEvent,
    RecognitionPhase,
    RecognitionSegment,
    RecognitionStream,
    adaptive_noise_gate_factory,
)
from ghoshell_moss.contracts.audio import AudioChunk

from .config import DeepSeekASRConf, DeepSeekASRParams

__all__ = ["DeepSeekASR"]


def _pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int, channels: int = 1, bits: int = 16) -> bytes:
    """int16 PCM → 内存 WAV (16-bit little-endian)."""
    pcm = np.asarray(samples).ravel()
    if pcm.dtype != np.int16:
        pcm = pcm.astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(max(1, channels))
        wf.setsampwidth(max(1, bits // 8))
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


async def _request_asr(
        base_url: str,
        api_key: str,
        wav_bytes: bytes,
        timeout: float,
) -> str:
    """POST /v1/tools/asr, 返回识别文本. 测试可 monkeypatch 本函数."""
    url = base_url.rstrip("/") + "/v1/tools/asr"
    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"file": ("speech.wav", wav_bytes, "audio/wav")}
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, headers=headers, files=files)
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("text", "") or "")


class DeepSeekASR(ASR):
    """DeepSeek 原生 ASR — 无流式 partial, 纯降级实现."""

    def __init__(
            self,
            config: DeepSeekASRConf | None = None,
            *,
            logger: Optional[LoggerItf] = None,
    ):
        self._config = (config or DeepSeekASRConf()).model_copy(deep=True)
        self._api_key = self._config.resolved_api_key()
        self._logger = logger or logging.getLogger("moss")
        self._log_prefix = "[DeepSeekASR]"
        self._closed = False
        self._error_callback: Optional[Callable[[Exception], None]] = None

    # ── ASR contract ──

    def get_info(self) -> ASRInfo:
        return ASRInfo(
            sample_rate=self._config.sample_rate,
            bits=self._config.bits,
            channel=self._config.channel,
            vad_end_window_ms=self._config.params.end_window_size,
            params_schema=DeepSeekASRParams.model_json_schema(),
            params=self._config.params.model_dump(),
        )

    def configure(self, params: dict) -> None:
        self._config.params = DeepSeekASRParams.model_validate(params)

    def on_error(self, callback: Callable[[Exception], None]) -> None:
        self._error_callback = callback

    def recognize(
            self,
            audio_chunks: AsyncIterable[AudioChunk],
            *,
            stream_id: str | None = None,
            gate_factory: AudioGateFactory | None = None,
    ) -> RecognitionStream:
        if self._closed:
            raise RuntimeError("ASR is closed")
        return _DeepSeekRecognitionStream(
            config=self._config,
            api_key=self._api_key,
            audio_chunks=audio_chunks,
            stream_id=stream_id,
            gate_factory=gate_factory or adaptive_noise_gate_factory(),
            logger=self._logger,
            log_prefix=self._log_prefix,
            error_callback=self._error_callback,
        )

    async def close(self) -> None:
        self._closed = True
        self._logger.info("%s closed", self._log_prefix)


class _DeepSeekRecognitionStream(RecognitionStream):
    """一条识别流 = 整条音频输入; 本地静音判停切句, 每句一次 HTTP 识别."""

    def __init__(
            self,
            *,
            config: DeepSeekASRConf,
            api_key: str,
            audio_chunks: AsyncIterable[AudioChunk],
            stream_id: str | None,
            gate_factory: AudioGateFactory,
            logger: LoggerItf,
            log_prefix: str,
            error_callback: Optional[Callable[[Exception], None]],
    ):
        self._config = config
        self._api_key = api_key
        self._audio_chunks = audio_chunks
        self._gate_factory = gate_factory
        self._logger = logger
        self._log_prefix = log_prefix
        self._error_callback = error_callback

        self._stream_id = stream_id or uuid()
        self._queue: asyncio.Queue[RecognitionEvent | None] = asyncio.Queue()
        self._ingress: asyncio.Queue[AudioChunk | None] = asyncio.Queue()

        self._self_loop: Optional[asyncio.AbstractEventLoop] = None
        self._started = False
        self._session_task: Optional[asyncio.Task] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._commit_event = asyncio.Event()
        self._input_done = False
        self._closed = False
        self._fatal_error: Optional[Exception] = None

        self._on_segment_callback: Optional[Callable[[RecognitionSegment], None]] = None
        self._event_creating_callbacks: list[Callable[[RecognitionEvent], Awaitable[None] | None]] = []

        # 每 segment 的状态.
        self._segment_id = uuid()
        self._gate: AudioGate = self._gate_factory()
        self._seg_speech: list[np.ndarray] = []
        self._seg_audio: list[np.ndarray] = []
        self._seg_clauses: list[RecognitionClause] = []
        self._segment_text = ""
        self._first_emitted = False
        self._silence_samples = 0
        self._elapsed_samples = 0
        self._clause_start_sample = 0
        self._buffered_samples = 0
        self._min_speech_samples = int(
            max(0.0, self._config.min_speech_ms) * self._config.sample_rate / 1000.0
        )

    # ── RecognitionStream contract ──

    @property
    def stream_id(self) -> str:
        return self._stream_id

    def on_segment(self, callback: Callable[[RecognitionSegment], None]) -> None:
        self._on_segment_callback = callback

    def on_event_creating(
            self,
            callback: Callable[[RecognitionEvent], Awaitable[None] | None],
    ) -> None:
        self._event_creating_callbacks.append(callback)

    def commit(self) -> None:
        """结束当前 segment: 收尾当前句 → TAIL → 切段."""
        if self._closed:
            return
        loop = self._self_loop
        if loop is not None and loop.is_running():
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is loop:
                self._commit_event.set()
            else:
                loop.call_soon_threadsafe(self._commit_event.set)
        else:
            self._commit_event.set()

    async def close(self) -> None:
        self._closed = True
        for task in (self._session_task, self._reader_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (self._session_task, self._reader_task):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    def is_input_done(self) -> bool:
        return self._input_done

    def __aiter__(self) -> RecognitionStream:
        return self

    async def __anext__(self) -> RecognitionEvent:
        if not self._started:
            self._started = True
            self._self_loop = asyncio.get_running_loop()
            self._session_task = asyncio.create_task(self._run_session())
        result = await self._queue.get()
        if result is None:
            if self._fatal_error is not None:
                raise self._fatal_error
            raise StopAsyncIteration
        return result

    # ── session ──

    async def _read_audio(self) -> None:
        try:
            async for chunk in self._audio_chunks:
                if self._closed:
                    break
                await self._ingress.put(chunk)
        finally:
            self._ingress.put_nowait(None)

    async def _run_session(self) -> None:
        self._reader_task = asyncio.create_task(self._read_audio())
        pending_get: Optional[asyncio.Task] = None
        try:
            while not self._closed:
                if self._commit_event.is_set():
                    self._commit_event.clear()
                    await self._flush_and_cut()
                    if self._input_done:
                        break
                    continue

                if pending_get is None:
                    pending_get = asyncio.create_task(self._ingress.get())
                commit_wait = asyncio.create_task(self._commit_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        {pending_get, commit_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not commit_wait.done():
                        commit_wait.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await commit_wait

                if commit_wait in done and pending_get not in done:
                    # 走 loop 顶部处理 commit; pending_get 留到下一轮.
                    continue

                item = pending_get.result()
                pending_get = None
                if item is None:
                    self._input_done = True
                    await self._flush_and_cut()
                    break
                await self._process_chunk(item)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._fatal_error = e
            self._report_error(e)
        finally:
            if pending_get is not None and not pending_get.done():
                pending_get.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending_get
            reader = self._reader_task
            if reader is not None and not reader.done():
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader
            self._queue.put_nowait(None)

    # ── audio processing ──

    def _frame_count(self, samples: np.ndarray) -> int:
        channels = max(1, self._config.channel)
        return samples.size // channels

    def _end_window_samples(self) -> int:
        return max(1, int(self._config.params.end_window_size * self._config.sample_rate / 1000))

    async def _process_chunk(self, chunk: AudioChunk) -> None:
        samples = np.asarray(chunk.samples).ravel()
        n = self._frame_count(samples)
        if n <= 0:
            return
        self._elapsed_samples += n

        gated = self._gate(chunk)
        if gated is None:
            # 门控丢弃 = 静音帧: 累计静音, 达到阈值即切句.
            self._silence_samples += n
            if self._seg_speech and self._silence_samples >= self._end_window_samples():
                await self._finalize_clause()
            return

        g_samples = np.asarray(gated.samples).ravel()
        if g_samples.dtype != np.int16:
            g_samples = g_samples.astype(np.int16)
        g_n = self._frame_count(g_samples)
        if not self._seg_speech:
            self._clause_start_sample = self._elapsed_samples - g_n
        self._silence_samples = 0
        self._seg_speech.append(g_samples)
        self._seg_audio.append(g_samples)
        self._buffered_samples += g_n
        max_samples = int(self._config.max_clause_seconds * self._config.sample_rate)
        if max_samples > 0 and self._buffered_samples >= max_samples:
            # 单句超过 API 时长上限前主动切句, 避免整段请求被 400/413 拒绝.
            await self._finalize_clause()

    async def _finalize_clause(self) -> None:
        if not self._seg_speech:
            self._silence_samples = 0
            return
        samples = np.concatenate(self._seg_speech)
        self._seg_speech = []
        self._buffered_samples = 0
        self._silence_samples = 0
        if self._min_speech_samples > 0 and self._frame_count(samples) < self._min_speech_samples:
            # 候选段太短 (click/pop): 视为瞬时噪声, 不发请求也不发事件.
            return
        start_ms = int(self._clause_start_sample / self._config.sample_rate * 1000)
        end_ms = int(self._elapsed_samples / self._config.sample_rate * 1000)

        wav_bytes = _pcm_to_wav_bytes(
            samples,
            sample_rate=self._config.sample_rate,
            channels=self._config.channel,
            bits=self._config.bits,
        )
        try:
            text = await _request_asr(
                self._config.base_url,
                self._api_key,
                wav_bytes,
                self._config.request_timeout,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._report_error(e)
            return
        text = (text or "").strip()
        if not text:
            return

        clause = RecognitionClause(
            text=text,
            start_ms=start_ms,
            end_ms=end_ms,
            created=time.time(),
        )
        self._seg_clauses.append(clause)
        self._segment_text = self._segment_text + text

        # FIRST: 该 segment 第一次有文本 — 契约里 FIRST 就是「第一份非空文本」.
        if not self._first_emitted:
            self._first_emitted = True
            await self._emit(RecognitionEvent(
                stream_id=self._stream_id,
                segment_id=self._segment_id,
                phase=RecognitionPhase.FIRST,
                text=self._segment_text,
            ))

        await self._emit(RecognitionEvent(
            stream_id=self._stream_id,
            segment_id=self._segment_id,
            phase=RecognitionPhase.CLAUSE,
            text=self._segment_text,
            clause=clause,
        ))

    async def _flush_and_cut(self) -> None:
        """收尾当前句 (若还有未送识别语音) → TAIL → 切段 → 进入下一 segment.

        没有有效文本就不交付: 纯静音 / 纯噪声 / ASR 空结果都不发 TAIL, 也不回调 on_segment.
        """
        if self._seg_speech:
            await self._finalize_clause()
        if not self._segment_text:
            self._advance_segment()
            return
        tail = RecognitionEvent(
            stream_id=self._stream_id,
            segment_id=self._segment_id,
            phase=RecognitionPhase.TAIL,
            text=self._segment_text,
        )
        self._queue.put_nowait(tail)
        self._cut_segment()
        self._advance_segment()

    # ── segment ──

    def _cut_segment(self) -> None:
        audio = (
            np.concatenate(self._seg_audio)
            if self._seg_audio
            else np.array([], dtype=np.int16)
        )
        segment = RecognitionSegment(
            id=self._segment_id,
            stream_id=self._stream_id,
            text=self._segment_text,
            start_ms=0,
            end_ms=int(self._elapsed_samples / self._config.sample_rate * 1000),
            sample_rate=self._config.sample_rate,
            bits=self._config.bits,
            channel=self._config.channel,
            audio=audio,
            offset_ms=0,
            clauses=list(self._seg_clauses),
            created=time.time(),
        )
        if self._on_segment_callback is not None:
            try:
                self._on_segment_callback(segment)
            except Exception:
                self._logger.exception("%s on_segment callback failed", self._log_prefix)

    def _advance_segment(self) -> None:
        self._segment_id = uuid()
        self._gate = self._gate_factory()
        self._seg_speech = []
        self._seg_audio = []
        self._seg_clauses = []
        self._segment_text = ""
        self._first_emitted = False
        self._silence_samples = 0
        self._elapsed_samples = 0
        self._clause_start_sample = 0
        self._buffered_samples = 0

    # ── event dispatch ──

    async def _emit(self, event: RecognitionEvent) -> None:
        """FIRST / CLAUSE 事件先走 on_event_creating 钩子, 再入队."""
        await self.dispatch_event_creating(event)
        self._queue.put_nowait(event)

    async def dispatch_event_creating(self, event: RecognitionEvent) -> None:
        for cb in list(self._event_creating_callbacks):
            try:
                if inspect.iscoroutinefunction(cb):
                    await cb(event)
                else:
                    await asyncio.to_thread(cb, event)
            except Exception:
                self._logger.exception("%s on_event_creating callback failed", self._log_prefix)

    def _report_error(self, e: Exception) -> None:
        self._logger.error("%s recognition error: %s", self._log_prefix, e)
        if self._error_callback is not None:
            try:
                self._error_callback(e)
            except Exception:
                self._logger.exception("%s error callback failed", self._log_prefix)
