"""Screen speech — the core TTSSpeech whose player is the page's Audio queue."""

import asyncio
import io
import wave

import numpy as np
import pytest

from ghoshell_screen_manager.speech import PageAudioPlayer


class _Surface:
    def __init__(self):
        self.frames = []
        self.audio = []

    async def speech_audio(self, data, mime="audio/wav"):
        self.audio.append((data, mime))

    async def broadcast(self, frame):
        self.frames.append(frame)


@pytest.mark.asyncio
async def test_page_audio_player_pushes_wav_frames_to_the_page():
    """Each player write arrives as a speech_audio WAV frame — and clear stops the page."""
    surface = _Surface()
    player = PageAudioPlayer(surface=surface, sample_rate=16000, channels=1)
    player._loop = asyncio.get_running_loop()

    player._audio_stream_write(np.zeros(1600, dtype=np.int16))
    await asyncio.sleep(0.02)

    assert len(surface.audio) == 1
    data, mime = surface.audio[0]
    assert mime == "audio/wav"
    with wave.open(io.BytesIO(data)) as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getnframes() == 1600

    await player.clear()
    assert surface.frames[-1] == {"type": "speech_stop"}
