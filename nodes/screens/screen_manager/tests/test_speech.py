"""Screen speech — the core TTSSpeech whose player is the page's Audio queue."""

import asyncio
import io
import wave

import numpy as np
import pytest

from ghoshell_moss.contracts.speech import AudioFormat
from ghoshell_screen_manager.speech import PageAudioPlayer


class _Surface:
    def __init__(self):
        self.frames = []
        self.audio = []
        self._waiters = {}

    def add_speech_waiter(self, speech_id):
        event = asyncio.Event()
        self._waiters.setdefault(speech_id, []).append(event)
        return event

    def discard_speech_waiter(self, speech_id, event):
        waiters = self._waiters.get(speech_id)
        if waiters and event in waiters:
            waiters.remove(event)

    def _speech_done(self, speech_id):
        for event in self._waiters.pop(speech_id, []):
            event.set()

    async def speech_audio(self, data, mime="audio/wav", speech_id=""):
        self.audio.append((data, mime, speech_id))

    async def broadcast(self, frame):
        self.frames.append(frame)


@pytest.mark.asyncio
async def test_page_audio_player_sends_one_wav_and_waits_for_the_page_ack():
    surface = _Surface()
    player = PageAudioPlayer(surface=surface)
    for i in range(2):
        player.add(
            np.zeros(800, dtype=np.int16), audio_type=AudioFormat.PCM_S16LE,
            rate=16000, channels=1, stream_id="s1", text="hi " if i == 0 else "there",
        )
    samples = []
    player.observe(samples.append)

    task = asyncio.create_task(player.wait_play_done(timeout=2.0))
    await asyncio.sleep(0.02)

    # one whole WAV for the utterance, not a chunk per add
    assert len(surface.audio) == 1
    data, mime, speech_id = surface.audio[0]
    assert mime == "audio/wav" and speech_id
    with wave.open(io.BytesIO(data)) as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getnframes() == 1600
    # nothing is reported as played until the page says it finished
    assert samples == []

    surface._speech_done(speech_id)
    await asyncio.wait_for(task, 1.0)
    assert len(samples) == 1
    assert samples[0].duration == pytest.approx(1600 / 16000)
    assert samples[0].text == "hi there"


@pytest.mark.asyncio
async def test_page_audio_player_clear_stops_the_page():
    surface = _Surface()
    player = PageAudioPlayer(surface=surface)
    player._current_id = "s1#1"
    await player.clear()
    assert surface.frames[-1] == {"type": "speech_stop"}
