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
import time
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

__all__ = ["PageAudioPlayer", "build_page_speech"]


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
        if self._out is not None:
            self._out.put_nowait({"type": "speech_stop"})
        self._playing = False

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
        parts: list[np.ndarray] = []
        texts: list[str] = []
        stream_id = ""
        duration = 0.0
        for sid, entry in self._chunks.items():
            parts.extend(entry["parts"])
            texts.append("".join(entry["text"]))
            stream_id = sid
            duration += entry["duration"]
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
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
        # The page has actually finished playing: report one sample for the utterance so
        # played seconds and clause alignment mean something on the host too.
        if audio.size and self.sample_rate:
            f = audio.astype(np.float32) / 32768.0
            rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(f * f))), 1e-10)))
            sample = PlaybackSample(
                pcm=audio.tobytes(),
                segment_id=stream_id,
                fragment_id="",
                text="".join(texts),
                timestamp=time.time(),
                duration=duration,
                sample_rate=self.sample_rate,
                rms_db=rms_db,
                peak=float(np.max(np.abs(f))),
            )
            for callback in list(self._observers):
                with contextlib.suppress(Exception):
                    callback(sample)
        for callback in list(self._on_play_done):
            with contextlib.suppress(Exception):
                callback()
        self._chunks.clear()


def build_page_speech(*, surface: Any, tts: Any, logger: Any = None) -> TTSSpeech:
    """Wrap the host TTS into a ``TTSSpeech`` that speaks through the screen page."""
    player = PageAudioPlayer(surface=surface, logger=logger)
    return BaseTTSSpeech(player=player, tts=tts, logger=logger)
