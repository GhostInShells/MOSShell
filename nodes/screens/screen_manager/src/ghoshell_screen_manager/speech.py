"""Screen speech — the core ``TTSSpeech`` whose sink is the screen page.

The screen's voice reuses the core speech implementation (``SpeechChannelModule`` →
``say(chunks__)``, streaming synthesis, progress, interruption, mute): only the
player differs. ``PageAudioPlayer`` is a ``BaseAudioStreamPlayer`` that "plays" by
pushing each PCM chunk to the page as a ``speech_audio`` frame (the page's Audio
queue), while the base class still paces it in real time — so played seconds,
clause alignment and stopped-progress mean the same thing on both sides.
"""

from __future__ import annotations

import asyncio
import io
import wave
from typing import Any

import numpy as np

from ghoshell_moss.contracts.speech import TTSSpeech
from ghoshell_moss.core.speech import BaseTTSSpeech
from ghoshell_moss.core.speech.base_player import BaseAudioStreamPlayer

__all__ = ["PageAudioPlayer", "build_page_speech"]


class PageAudioPlayer(BaseAudioStreamPlayer):
    """A stream player whose audio device is the browser page."""

    def __init__(self, *, surface: Any, sample_rate: int, channels: int = 1, logger: Any = None):
        super().__init__(sample_rate=sample_rate, channels=channels, logger=logger)
        self._surface = surface
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        # remember the loop the worker thread will schedule broadcasts on
        self._loop = asyncio.get_running_loop()
        await super().start()

    def _audio_stream_start(self):
        pass

    def _audio_stream_stop(self):
        pass

    def _audio_stream_write(self, data: np.ndarray):
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        samples = np.asarray(data, dtype=np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(int(self.channels))
            wf.setsampwidth(2)
            wf.setframerate(int(self.sample_rate))
            wf.writeframes(samples.tobytes())
        asyncio.run_coroutine_threadsafe(self._surface.speech_audio(buf.getvalue()), loop)

    async def clear(self) -> None:
        await super().clear()
        try:
            await self._surface.broadcast({"type": "speech_stop"})
        except Exception:  # noqa: BLE001 — a page that is gone must not break clear
            pass

    async def close(self) -> None:
        try:
            await self._surface.broadcast({"type": "speech_stop"})
        except Exception:  # noqa: BLE001
            pass
        await super().close()


def build_page_speech(*, surface: Any, tts: Any, logger: Any = None) -> TTSSpeech:
    """Wrap the host TTS into a ``TTSSpeech`` that speaks through the screen page."""
    info = tts.get_info()
    player = PageAudioPlayer(
        surface=surface,
        sample_rate=int(info.sample_rate),
        channels=int(info.channels),
        logger=logger,
    )
    return BaseTTSSpeech(player=player, tts=tts, logger=logger)
