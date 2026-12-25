"""Screen speech — the core ``TTSSpeech`` whose sink is the screen page.

The screen's voice reuses the core speech implementation (``SpeechChannelModule`` →
``say(chunks__)``, streaming synthesis, progress, interruption, mute): only the
player differs. ``PageAudioPlayer`` forwards each synthesized PCM chunk to the page
as a ``speech_chunk`` frame as soon as it arrives (so the first sound is heard
without waiting for the whole line to synthesize), then sends a ``speech_end``
marker and waits for the page's ``speech_done`` acknowledgement — the page is the
audio device here, so its clock decides when the utterance is really over.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import re
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from ghoshell_moss.contracts.audio import resample as _resample
from ghoshell_moss.contracts.speech import (
    AudioFormat,
    PlaybackSample,
    StreamAudioPlayer,
    TTSSpeech,
)
from ghoshell_moss.core.speech import BaseTTSSpeech

__all__ = ["PageAudioPlayer", "build_page_speech", "clause_fallback_bridge"]

#: 播放样本的回调节拍: 5Hz, 与 AudioSampleTopic 的消费节奏一致.
PACE_INTERVAL = 0.2


class PageAudioPlayer(StreamAudioPlayer):
    """A stream player whose audio device is the browser page."""

    audio_type = AudioFormat.PCM_S16LE
    channels = 1
    sample_rate = 0

    def __init__(self, *, surface: Any, logger: Any = None):
        self._surface = surface
        self._logger = logger or logging.getLogger("moss")
        self._chunks: dict[str, dict] = {}
        self._observers: list[Callable[[PlaybackSample], None]] = []
        self._on_play: list[Callable[[np.ndarray], None]] = []
        self._on_play_done: list[Callable[[], None]] = []
        self._out: asyncio.Queue[dict | None] | None = None
        self._sender: asyncio.Task | None = None
        self._playing = False
        self._closed = False
        # 按真实播放节奏回调观察者的队列: (pcm int16, stream_id, fragment_id, text)
        self._pace_pending: deque[tuple[np.ndarray, str, str, str]] = deque()
        self._pace_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._sender is None:
            self._out = asyncio.Queue()
            self._sender = asyncio.create_task(self._send_loop(), name="screen-speech-sender")

    async def _send_loop(self) -> None:
        assert self._out is not None
        while True:
            frame = await self._out.get()
            if frame is None:
                return
            try:
                await self._surface.broadcast(frame)
            except Exception:  # noqa: BLE001 — a gone page must not kill the player
                self._logger.debug("screen speech frame dropped", exc_info=True)

    async def close(self) -> None:
        await self.clear()
        if self._sender is not None and self._out is not None:
            self._out.put_nowait(None)
            with contextlib.suppress(Exception):
                await self._sender
            self._sender = None
        self._closed = True

    async def clear(self) -> None:
        self._chunks.clear()
        self._cancel_pacing()
        if self._out is not None:
            self._out.put_nowait({"type": "speech_stop"})
        self._playing = False

    # -- playback pacing ---------------------------------------------------
    #
    # Observers (AudioSampleTopic: rain / mouth / command play progress) must
    # follow the page's real playback clock, not TTS synthesis time. `add()`
    # gets chunks as fast as synthesis produces them; the pacer hands them to
    # observers in PACE_INTERVAL slices with that much sleep between them.

    def _cancel_pacing(self) -> None:
        self._pace_pending.clear()
        task = self._pace_task
        self._pace_task = None
        if task is not None and not task.done():
            task.cancel()

    def _ensure_pacing(self) -> None:
        if self._pace_task is not None and not self._pace_task.done():
            return
        if not self._pace_pending:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:          # no loop (tests calling sync): cannot pace
            return
        self._pace_task = loop.create_task(self._pace_loop(), name="screen-speech-pace")

    def _take_pace_slice(self, size: int):
        if not self._pace_pending:
            return None
        samples, stream_id, fragment_id, text = self._pace_pending.popleft()
        if samples.size > size:
            self._pace_pending.appendleft((samples[size:], stream_id, fragment_id, text))
            samples = samples[:size]
        return samples, stream_id, fragment_id, text

    def _emit_sample(self, samples: np.ndarray, stream_id: str,
                     fragment_id: str, text: str) -> None:
        if not samples.size or not self.sample_rate:
            return
        f = samples.astype(np.float32) / 32768.0
        rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(f * f))), 1e-10)))
        sample = PlaybackSample(
            pcm=samples.tobytes(),
            segment_id=stream_id,
            fragment_id=fragment_id,
            text=text,
            timestamp=time.time(),
            duration=samples.size / self.sample_rate,
            sample_rate=self.sample_rate,
            rms_db=rms_db,
            peak=float(np.max(np.abs(f))),
        )
        for callback in list(self._observers):
            with contextlib.suppress(Exception):
                callback(sample)

    async def _pace_loop(self) -> None:
        try:
            while self._pace_pending:
                slice_n = max(1, int(self.sample_rate * PACE_INTERVAL)) if self.sample_rate else 0
                if slice_n <= 0:
                    break
                piece = self._take_pace_slice(slice_n)
                if piece is None:
                    break
                samples, stream_id, fragment_id, text = piece
                await asyncio.sleep(samples.size / self.sample_rate)
                self._emit_sample(samples, stream_id, fragment_id, text)
        except asyncio.CancelledError:
            pass
        finally:
            if self._pace_task is asyncio.current_task():
                self._pace_task = None

    def add(
            self,
            chunk: np.ndarray,
            *,
            audio_type: AudioFormat,
            rate: int,
            channels: int = 1,
            stream_id: str = "",
            fragment_id: str = "",
            text: str = "",
    ) -> float:
        if self._closed:
            return time.time()
        samples = np.asarray(chunk)
        if audio_type == AudioFormat.PCM_F32LE:
            samples = (samples * 32767).astype(np.int16)
        else:
            samples = samples.astype(np.int16)
        if self.sample_rate == 0:
            self.sample_rate = int(rate)
            self.channels = int(channels)
        if int(rate) != self.sample_rate:
            samples = _resample(samples, origin_rate=int(rate), target_rate=self.sample_rate)
        sid = stream_id or "page-speech"
        entry = self._chunks.setdefault(sid, {"parts": [], "text": [], "duration": 0.0})
        entry["parts"].append(samples)
        entry["text"].append(text or "")
        entry["duration"] += len(samples) / self.sample_rate if self.sample_rate else 0.0
        total = sum(e["duration"] for e in self._chunks.values())
        self._playing = True
        for callback in list(self._on_play):
            with contextlib.suppress(Exception):
                callback(samples)
        # Playback samples are paced like the page actually plays them: queue the
        # chunk and let the pacer hand observers 5Hz slices over its duration.
        # (The page's ack still decides when the line is really over.)
        if samples.size and self.sample_rate:
            self._pace_pending.append((samples, stream_id, fragment_id, text))
            self._ensure_pacing()
        if self._out is not None and samples.size:
            self._out.put_nowait({
                "type": "speech_chunk",
                "speech_id": sid,
                "rate": int(self.sample_rate),
                "channels": int(self.channels),
                "data": base64.b64encode(samples.tobytes()).decode("ascii"),
            })
        return time.time() + total

    def observe(self, callback: Callable[[PlaybackSample], None]) -> Callable[[], None]:
        self._observers.append(callback)

        def _dispose() -> None:
            with contextlib.suppress(ValueError):
                self._observers.remove(callback)
        return _dispose

    def on_play(self, callback: Callable[[np.ndarray], None]) -> Callable[[], None]:
        self._on_play.append(callback)

        def _dispose() -> None:
            with contextlib.suppress(ValueError):
                self._on_play.remove(callback)
        return _dispose

    def on_play_done(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._on_play_done.append(callback)

        def _dispose() -> None:
            with contextlib.suppress(ValueError):
                self._on_play_done.remove(callback)
        return _dispose

    def is_playing(self) -> bool:
        return self._playing

    def is_closed(self) -> bool:
        return self._closed

    async def wait_play_done(self, timeout: float | None = None) -> None:
        if not self._chunks:
            return
        stream_id = ""
        duration = 0.0
        for sid, entry in self._chunks.items():
            stream_id = sid
            duration += entry["duration"]
        speech_id = stream_id or "page-speech"
        waiter = self._surface.add_speech_waiter(speech_id)
        try:
            if self._out is not None:
                self._out.put_nowait({"type": "speech_end", "speech_id": speech_id})
            wait_timeout = timeout if timeout is not None else duration + 15.0
            try:
                await asyncio.wait_for(waiter.wait(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                self._logger.warning(
                    "screen speech: page did not acknowledge playback of %s within %.1fs",
                    speech_id, wait_timeout,
                )
            except asyncio.CancelledError:
                # interrupted / cleared while the page is still playing: cut the page.
                if self._out is not None:
                    self._out.put_nowait({"type": "speech_stop"})
                raise
        finally:
            self._surface.discard_speech_waiter(speech_id, waiter)
            self._playing = False
            self._cancel_pacing()
        for callback in list(self._on_play_done):
            with contextlib.suppress(Exception):
                callback()
        self._chunks.clear()

def build_page_speech(*, surface: Any, tts: Any, logger: Any = None) -> TTSSpeech:
    """Wrap the host TTS into a ``TTSSpeech`` that speaks through the screen page."""
    player = PageAudioPlayer(surface=surface, logger=logger)
    return BaseTTSSpeech(player=player, tts=tts, logger=logger)


@contextlib.asynccontextmanager
async def clause_fallback_bridge(
        speech: Any,
        *,
        topics: Any,
        speaker_id: str = "",
        speaker_name: str = "",
        creator: str = "",
):
    """Publish one ClauseTopic(role='ghost') at segment end when TTS gives no clauses.

    The shared ``clause_topic_bridge`` fires on ``speech.on_clause``, which is aligned
    to word-timed TTS clauses. Some TTS providers (e.g. DeepSeek TTS) report no
    clauses at all, so that callback never fires and the ghost's speech never reaches
    ClauseTopic — no danmaku, no conversation trail. The segment callback still runs
    at the end of every utterance with the full spoken text; this bridge fills exactly
    that gap, and stays silent when the provider does produce clauses.
    """
    from ghoshell_moss.types.topics.audio import ClauseTopic

    publisher = topics.model_publisher(
        creator=creator or f"ghost/{speaker_name}",
        model=ClauseTopic,
    )
    await publisher.__aenter__()

    def _on_segment(segment: Any) -> None:
        if getattr(segment, "clauses", None):
            return
        if getattr(segment, "interrupted", False):
            return
        text = str(getattr(segment, "text", "") or "").strip()
        if not text:
            return
        publisher.pub(ClauseTopic(
            text=text,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            role="ghost",
        ))

    disposer = speech.on_segment(_on_segment)
    try:
        yield
    finally:
        disposer()
        await publisher.__aexit__(None, None, None)


_SENTENCE_BOUNDARY = re.compile(r"[^。！？!?；;\n]*[。！？!?；;\n]+")


@contextlib.asynccontextmanager
async def clause_text_bridge(
        speech: Any,
        *,
        topics: Any,
        speaker_id: str = "",
        speaker_name: str = "",
        creator: str = "",
):
    """Publish the ghost's words as ``ClauseTopic(role='ghost')`` the moment the text arrives.

    DEPRECATED (2026-12-25): this is the "fake clause" path — it cuts on punctuation
    before synthesis/playback, so every clause lands at the same instant. DeepSeek TTS
    now emits real playback-aligned clauses by synthesizing sentence-by-sentence; use
    ``clause_topic_bridge`` (+ ``clause_fallback_bridge``) instead.

    The older ``clause_topic_bridge`` fires on ``on_clause``, which is aligned to playback;
    providers without word-timed clauses never fire it at all, and its segment fallback
    only reaches ClauseTopic after the whole line has finished playing. Text is enough to
    show the words — it does not have to wait for the sound. This bridge listens to
    ``speech.on_text`` (fired as text is fed, before synthesis/playback), cuts on sentence
    punctuation, and publishes each finished sentence at once; whatever is left is
    flushed when the segment ends (unless the line was interrupted before it was said).
    """
    from ghoshell_moss.types.topics.audio import ClauseTopic

    publisher = topics.model_publisher(
        creator=creator or f"ghost/{speaker_name}",
        model=ClauseTopic,
    )
    await publisher.__aenter__()

    pending: list[str] = []

    def _publish(text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        publisher.pub(ClauseTopic(
            text=text,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            role="ghost",
        ))

    def _on_text(chunk: str) -> None:
        if not chunk:
            return
        pending.append(chunk)
        buf = "".join(pending)
        # 完整分句先发；最后一个残段留到下一块或 segment 结束。
        matches = list(_SENTENCE_BOUNDARY.finditer(buf))
        if matches:
            for m in matches:
                _publish(m.group(0))
            pending[:] = [buf[matches[-1].end():]]

    def _on_segment(segment: Any) -> None:
        if getattr(segment, "interrupted", False):
            pending.clear()
            return
        _publish("".join(pending))
        pending.clear()

    dispose_text = speech.on_text(_on_text)
    dispose_segment = speech.on_segment(_on_segment)
    try:
        yield
    finally:
        dispose_text()
        dispose_segment()
        await publisher.__aexit__(None, None, None)
