"""Screen speech — the core TTSSpeech whose player streams chunks to the page."""

import asyncio

import numpy as np
import pytest

from ghoshell_moss.contracts.speech import AudioFormat
from ghoshell_screen_manager.speech import PageAudioPlayer


class _Surface:
    def __init__(self):
        self.frames = []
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

    async def broadcast(self, frame):
        self.frames.append(frame)


@pytest.mark.asyncio
async def test_page_audio_player_streams_chunks_then_waits_for_the_page_ack():
    surface = _Surface()
    player = PageAudioPlayer(surface=surface)
    await player.start()
    samples = []
    player.observe(samples.append)
    for i in range(2):
        player.add(
            np.zeros(800, dtype=np.int16), audio_type=AudioFormat.PCM_S16LE,
            rate=16000, channels=1, stream_id="s1", text="hi " if i == 0 else "there",
        )
    task = asyncio.create_task(player.wait_play_done(timeout=2.0))
    await asyncio.sleep(0.02)

    kinds = [f["type"] for f in surface.frames]
    assert kinds == ["speech_chunk", "speech_chunk", "speech_end"]
    assert surface.frames[0]["speech_id"] == "s1"
    assert surface.frames[0]["rate"] == 16000
    assert surface.frames[-1]["speech_id"] == "s1"
    # each chunk reports a playback sample as it is added (feeds AudioSampleTopic)
    assert len(samples) == 2
    assert sum(s.duration for s in samples) == pytest.approx(1600 / 16000)
    assert "".join(s.text for s in samples) == "hi there"

    # the line is only over once the page acknowledges
    assert not task.done()
    surface._speech_done("s1")
    await asyncio.wait_for(task, 1.0)
    await player.close()


@pytest.mark.asyncio
async def test_page_audio_player_clear_stops_the_page():
    surface = _Surface()
    player = PageAudioPlayer(surface=surface)
    await player.start()
    await player.clear()
    await asyncio.sleep(0.02)
    assert surface.frames[-1] == {"type": "speech_stop"}
    await player.close()
