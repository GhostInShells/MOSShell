"""A reused Volcengine TTS connection must not mix sessions.

The provider keeps one websocket across many batches; each batch is a session with its
own id. A previous session's tail message can still arrive after the next session has
started. The receive loop must drop anything not addressed to the current batch.
"""
import asyncio

import numpy as np

from ghoshell_moss.host.speech.volcengine_tts import tts as volc
from ghoshell_moss.host.speech.volcengine_tts.config import VolcengineTTSConf
from ghoshell_moss.host.speech.volcengine_tts.protocol import EventType, Message, MsgType


def test_stale_session_audio_is_not_appended_to_the_current_batch(monkeypatch):
    async def scenario():
        service = volc.VolcengineTTS(conf=VolcengineTTSConf())
        service._running_loop = asyncio.get_running_loop()
        batch = service.new_batch(batch_id="current")
        await batch.start()

        current_audio = np.array([1, 2, 3, 4], dtype=np.int16).tobytes()
        stale_audio = np.array([9, 9, 9, 9], dtype=np.int16).tobytes()
        messages = [
            Message(type=MsgType.AudioOnlyServer, session_id="previous", payload=stale_audio),
            Message(type=MsgType.AudioOnlyServer, session_id="current", payload=current_audio),
            Message(type=MsgType.FullServerResponse, event=EventType.SessionFinished, session_id="current"),
        ]

        async def fake_receive(_connection):
            return messages.pop(0)

        monkeypatch.setattr(volc, "receive_message", fake_receive)

        await service._receive_batch_audio_from_server(batch, connection=None)
        await batch.close()

        audio = [item["audio"] async for item in batch.items()]
        return np.concatenate(audio) if audio else np.array([], dtype=np.int16)

    heard = asyncio.run(scenario())
    assert heard[:4].tolist() == [1, 2, 3, 4]
    assert 9 not in heard.tolist()
