"""Screen speech — the core ``TTSSpeech`` whose sink is the screen page.

The screen's voice reuses the core speech implementation (``SpeechChannelModule`` →
``say(chunks__)``, streaming synthesis, progress, interruption, mute): only the
player differs. ``PageAudioPlayer`` collects one utterance's PCM and hands it to the
page as a single WAV over the WS ``speech_audio`` frame, then waits for the page to
acknowledge that it finished playing (``speech_done``). The page is the audio device
here, so its clock is the truth — the host does not guess playback duration.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import time
import wave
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
    """A stream player whose audio device is the browser page.

    One utterance (all chunks added for a stream) is sent as one WAV — chunked
    streaming is not needed when the page can decode a whole blob in one Audio
    element; what matters is that we wait for the page's ``speech_done`` before
    saying the utterance is over.
    """

    audio_type = AudioFormat.PCM_S16LE
    channels = 1
    sample_rate = 0

    def __init__(self, *, surface: Any, logger: Any = None):
        self._surface = surface
        self._logger = logger or logging.getLogger("moss")
        self._chunks: dict[str, dict] = {}
        self._seq = 0
        self._current_id = ""
        self._observers: list[Callable[[PlaybackSample], None]] = []
        self._on_play: list[Callable[[np.ndarray], None]] = []
        self._on_play_done: list[Callable[[], None]] = []
        self._playing = False
        self._closed = False

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        await self.clear()
        self._closed = True

    async def clear(self) -> None:
        self._chunks.clear()
        try:
            await self._surface.broadcast({"type": "speech_stop"})
        except Exception:  # noqa: BLE001 — a gone page must not break clear
            pass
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
        entry = self._chunks.setdefault(stream_id, {"parts": [], "text": [], "duration": 0.0})
        entry["parts"].append(samples)
        entry["text"].append(text or "")
        entry["duration"] += len(samples) / self.sample_rate if self.sample_rate else 0.0
        total = sum(e["duration"] for e in self._chunks.values())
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

    def _wav_bytes(self, audio: np.ndarray) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(int(self.channels))
            wf.setsampwidth(2)
            wf.setframerate(int(self.sample_rate))
            wf.writeframes(audio.tobytes())
        return buf.getvalue()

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
        self._seq += 1
        speech_id = f"{stream_id}#{self._seq}"
        self._current_id = speech_id
        self._playing = True
        for callback in list(self._on_play):
            with contextlib.suppress(Exception):
                callback(audio)
        waiter = self._surface.add_speech_waiter(speech_id)
        try:
            await self._surface.speech_audio(self._wav_bytes(audio), speech_id=speech_id)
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
                with contextlib.suppress(Exception):
                    await self._surface.broadcast({"type": "speech_stop"})
                raise
        finally:
            self._surface.discard_speech_waiter(speech_id, waiter)
            self._playing = False
            self._current_id = ""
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
