import threading
import time
from queue import Empty, Queue
from typing import Optional

from ghoshell_moss.message import unique_id

from ghoshell_moss.contracts.speech import Speech, SpeechStream, SpeechInterruption
from ghoshell_moss.core.helpers.asyncio_utils import ThreadSafeEvent


class MockSpeechStream(SpeechStream):
    def __init__(
        self,
        speech_outputs: list[str],
        id: str = "",
        typing_sleep: float = 0.0,
        speech_id: str = "",
    ):
        super().__init__(id=id or unique_id())
        self.speech_id = speech_id
        self.speech_outputs = speech_outputs
        self.outputs = []
        self.output_queue = Queue()
        self.output_done_event = ThreadSafeEvent()
        self._start_synthesizing = ThreadSafeEvent()
        self.output_buffer = ""
        self.output_started = False
        self.typing_sleep = typing_sleep
        self._interrupted = False

    async def close(self):
        self.close_sync()

    def close_sync(self):
        if self.output_done_event.is_set():
            return
        # 输出循环还没走到尽头就被关了 — 这是一次打断.
        self._interrupted = True
        self.output_done_event.set()

    def interruption(self) -> SpeechInterruption | None:
        if not self._interrupted:
            return None
        return SpeechInterruption(
            stream_id=self.id,
            played_seconds=0.0,
            played_text="".join(self.outputs),
            unplayed_text=None,
            at=time.time(),
        )

    def _buffer(self, text: str) -> None:
        self.output_queue.put_nowait(text)

    def _commit(self) -> None:
        self.output_queue.put_nowait(None)

    async def fail(self, err: Exception) -> None:
        pass

    async def start_play(self) -> None:
        if self.output_started:
            return
        self.output_started = True
        t = threading.Thread(target=self._output_loop, daemon=True)
        t.start()

    def is_closed(self) -> bool:
        return self.output_done_event.is_set()

    def _output_loop(self) -> None:
        try:
            content_is_not_empty = False
            while not self.output_done_event.is_set():
                if not self._start_synthesizing.is_set():
                    if not self._start_synthesizing.wait_sync(0.1):
                        continue
                try:
                    self.output_queue.empty()
                    item = self.output_queue.get(block=True, timeout=0.1)
                except Empty:
                    continue

                if item is None:
                    break
                elif not item:
                    continue
                self.output_buffer += item
                if content_is_not_empty:
                    self.outputs.append(item)
                elif self.output_buffer.strip():
                    self.outputs.append(self.output_buffer)
                    content_is_not_empty = True
                if item.strip() and self.typing_sleep > 0.0:
                    time.sleep(self.typing_sleep)
        finally:
            self.output_done_event.set()
            self.speech_outputs.append("".join(self.outputs))

    def buffered(self) -> str:
        return self.output_buffer

    async def wait_played(self) -> None:
        await self.output_done_event.wait()

    async def start_synthesis(self) -> None:
        self._start_synthesizing.set()


class MockSpeech(Speech):
    def __init__(self, typing_sleep: float = 0.0):
        self._streams: dict[str, MockSpeechStream] = {}
        self._outputs = []
        self._closed = ThreadSafeEvent()
        self._typing_sleep = typing_sleep
        self._uid = unique_id()
        self._last_interruption: SpeechInterruption | None = None

    def last_interruption(self) -> SpeechInterruption | None:
        return self._last_interruption

    def new_segment(self, *, batch_id: Optional[str] = None) -> SpeechStream:
        self._last_interruption = None
        stream = MockSpeechStream(
            self._outputs,
            id=batch_id,
            typing_sleep=self._typing_sleep,
            speech_id=self._uid,
        )
        stream_id = stream.id
        if stream_id in self._streams:
            existing_stream = self._streams[stream_id]
            existing_stream.close_sync()
        self._streams[stream_id] = stream
        return stream

    def streams(self) -> list[SpeechStream]:
        return [s for s in self._streams.values() if not s.output_done_event.is_set()]

    def is_running(self) -> bool:
        return True

    def outputted(self) -> list[str]:
        result = self._outputs.copy()
        return result

    async def clear(self) -> list[str]:
        outputs = []
        for stream in self._streams.values():
            await stream.close()
            record = stream.interruption()
            if record is not None:
                self._last_interruption = record
        for stream_output in self._outputs:
            outputs.append(stream_output)
        self._streams.clear()
        self._outputs.clear()
        return outputs

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        self._closed.set()

    async def wait_closed(self) -> None:
        await self._closed.wait()
