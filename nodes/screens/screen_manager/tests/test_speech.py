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
    # playback samples are paced over the chunks' real duration (feeds AudioSampleTopic)
    deadline = asyncio.get_running_loop().time() + 1.0
    while len(samples) < 2 and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.02)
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


@pytest.mark.asyncio
async def test_clause_fallback_bridge_publishes_segment_when_tts_has_no_clauses():
    """TTS without word-timed clauses still reaches ClauseTopic at segment end."""
    from types import SimpleNamespace

    from ghoshell_screen_manager.speech import clause_fallback_bridge

    class _Publisher:
        def __init__(self):
            self.published = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        def pub(self, topic):
            self.published.append(topic)

    class _Topics:
        def __init__(self):
            self.publisher = _Publisher()

        def model_publisher(self, *, creator, model):
            return self.publisher

    class _Speech:
        def __init__(self):
            self.cbs = []

        def on_segment(self, cb):
            self.cbs.append(cb)

            def _dispose():
                if cb in self.cbs:
                    self.cbs.remove(cb)
            return _dispose

    speech = _Speech()
    topics = _Topics()
    async with clause_fallback_bridge(
        speech, topics=topics, speaker_id="p", speaker_name="moss", creator="ghost/moss",
    ):
        speech.cbs[0](SimpleNamespace(text="你好", clauses=[], interrupted=False))
        speech.cbs[0](SimpleNamespace(text="有分句", clauses=[object()], interrupted=False))
        speech.cbs[0](SimpleNamespace(text="被打断", clauses=[], interrupted=True))
    assert len(topics.publisher.published) == 1
    topic = topics.publisher.published[0]
    assert topic.text == "你好"
    assert topic.role == "ghost"
    assert topic.speaker_name == "moss"


@pytest.mark.asyncio
async def test_clause_text_bridge_publishes_sentences_as_text_arrives():
    """ClauseTopic goes out before playback: as soon as a sentence's text is fed."""
    from ghoshell_screen_manager.speech import clause_text_bridge

    class _Publisher:
        def __init__(self):
            self.published = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        def pub(self, topic):
            self.published.append(topic)

    class _Topics:
        def __init__(self):
            self.publisher = _Publisher()

        def model_publisher(self, *, creator, model):
            return self.publisher

    class _Speech:
        def __init__(self):
            self.text_cbs = []
            self.seg_cbs = []

        def on_text(self, cb):
            self.text_cbs.append(cb)

            def _d():
                if cb in self.text_cbs:
                    self.text_cbs.remove(cb)
            return _d

        def on_segment(self, cb):
            self.seg_cbs.append(cb)

            def _d():
                if cb in self.seg_cbs:
                    self.seg_cbs.remove(cb)
            return _d

    from types import SimpleNamespace

    speech = _Speech()
    topics = _Topics()
    async with clause_text_bridge(
        speech, topics=topics, speaker_id="p", speaker_name="moss", creator="ghost/moss",
    ):
        speech.text_cbs[0]("第一句先到。第二句还没")   # sentence one out immediately, no playback
        assert [t.text for t in topics.publisher.published] == ["第一句先到。"]
        speech.text_cbs[0]("说完")
        assert [t.text for t in topics.publisher.published] == ["第一句先到。"]
        speech.seg_cbs[0](SimpleNamespace(text="第二句还没说完", clauses=[], interrupted=False))
        assert [t.text for t in topics.publisher.published] == ["第一句先到。", "第二句还没说完"]
        assert topics.publisher.published[0].role == "ghost"
        assert topics.publisher.published[0].speaker_name == "moss"
        # an interrupted segment flushes nothing left over
        speech.text_cbs[0]("这句没说完")
        speech.seg_cbs[0](SimpleNamespace(text="这句没说完", clauses=[], interrupted=True))
        assert len(topics.publisher.published) == 2
