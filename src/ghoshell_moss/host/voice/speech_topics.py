"""Speech-side topic bridges — a ``TTSSpeech``'s words and voice, on the shared bus.

Any speech that can be heard should be visible to the other nodes too: the host's
own voice (``InterleavedVoice``) and a node's own voice (the screen's ``say``) both
publish the same two topics:

- ``ClauseTopic(role='ghost')`` — one finalized clause as it is spoken;
- ``AudioSampleTopic(role='ghost')`` — the player's audio samples, ~5 Hz, for
  waveform / spectrum consumers (a screen background, a live2d mouth).

Details may be lossier than a native audio device (a node's player reports chunks
rather than device callbacks), but the topic shape is the same everywhere.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any, Callable, Optional

import janus
import numpy as np

from ghoshell_moss.contracts.audio import (
    AUDIO_SAMPLE_INTERVAL,
    LatestAudioWindow,
    compute_spectrum,
)
from ghoshell_moss.contracts.speech import (
    PlaybackSample,
    SpeechClause,
    TTSSpeech,
)
from ghoshell_moss.types.topics import AudioSampleTopic, ClauseTopic

__all__ = ["clause_topic_bridge", "audio_sample_topic_bridge"]


@contextlib.asynccontextmanager
async def clause_topic_bridge(
        speech: TTSSpeech,
        *,
        topics: Any,
        speaker_id: str = "",
        speaker_name: str = "",
        creator: str = "",
        on_clause: Optional[Callable[[str], None]] = None,
):
    """Publish each spoken clause as ``ClauseTopic(role='ghost')``.

    ``on_clause`` is an optional extra sink for the clause text (the host's listener
    feeds its ASR corpus through it).
    """
    publisher = topics.model_publisher(
        creator=creator or f"ghost/{speaker_name}",
        model=ClauseTopic,
    )
    queue: janus.Queue = janus.Queue()

    def _on_clause(clause: SpeechClause) -> None:
        queue.sync_q.put_nowait(ClauseTopic(
            text=clause.text,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            role='ghost',
        ))

    async def _drain() -> None:
        while True:
            topic = await queue.async_q.get()
            publisher.pub(topic)
            if on_clause is not None:
                on_clause(topic.text)

    await publisher.__aenter__()
    disposer = speech.on_clause(_on_clause)
    drain_task = asyncio.create_task(_drain())
    try:
        yield
    finally:
        disposer()
        drain_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await drain_task
        await publisher.__aexit__(None, None, None)


@contextlib.asynccontextmanager
async def audio_sample_topic_bridge(
        speech: TTSSpeech,
        *,
        topics: Any,
        creator: str = "",
        role: str = "ghost",
):
    """Publish the player's playback samples as ``AudioSampleTopic`` at ~5 Hz."""
    player = speech.player()
    sample_rate = getattr(player, "sample_rate", 0) or 24000
    publisher = topics.model_publisher(
        creator=creator or "ghost/speech",
        model=AudioSampleTopic,
    )
    window = LatestAudioWindow()

    def _on_sample(sample: PlaybackSample) -> None:
        if not sample.pcm:
            return
        window.append(np.frombuffer(sample.pcm, dtype=np.int16))

    async def _emit() -> None:
        while True:
            await asyncio.sleep(AUDIO_SAMPLE_INTERVAL)
            pcm = window.take()
            if pcm is None:
                continue
            spectrum = compute_spectrum(pcm)
            publisher.pub(AudioSampleTopic(
                role=role,
                sample_rate=sample_rate,
                duration=len(pcm) / sample_rate if sample_rate else 0.0,
                rms_db=spectrum.rms_db,
                peak=spectrum.peak,
                spectrum_bins=spectrum.spectrum_bins,
                n_spectrum_bins=len(spectrum.spectrum_bins),
                waveform=spectrum.waveform,
                n_waveform=len(spectrum.waveform),
            ))

    await publisher.__aenter__()
    disposer = player.observe(_on_sample)
    emit_task = asyncio.create_task(_emit())
    try:
        yield
    finally:
        disposer()
        emit_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await emit_task
        await publisher.__aexit__(None, None, None)
