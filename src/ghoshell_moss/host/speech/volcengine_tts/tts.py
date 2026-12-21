import asyncio
import contextlib

import logging
from collections import deque
from typing import Any, Optional, AsyncIterator, ClassVar

import numpy as np
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.message import unique_id
from websockets import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK

from ghoshell_moss.contracts.speech import TTS, TTSAudioCallback, TTSBatch, TTSInfo, TTSItem, SpeechClause, speech_tail
from ghoshell_moss.core.helpers.asyncio_utils import ThreadSafeEvent
from ghoshell_moss.host.speech.volcengine_tts.protocol import (
    MsgType,
    cancel_session,
    finish_connection,
    finish_session,
    receive_message,
    start_connection,
    start_session,
    task_request,
    wait_for_event,
)
from .config import *

__all__ = [
    "ChineseVoiceEmotion",
    "EnglishVoiceEmotion",
    "SpeakerConf",
    "SpeakerInfo",
    "SpeakerTypes",
    "VoiceConf",
    "VolcengineTTS",
    "VolcengineTTSBatch",
    "VolcengineTTSConf",
]


class VolcengineTTSBatch(TTSBatch):
    instance_count: ClassVar[int] = 0

    def __init__(
            self,
            *,
            loop: asyncio.AbstractEventLoop,
            speaker: SpeakerConf,
            batch_id: str = "",
            channels: int,
            audio_format: str,
            sample_rate: int,
            voice: dict | None,
            tone: str,
            logger: LoggerItf,
            callback: Optional[TTSAudioCallback] = None,
            start_buffer_ms: float = 0.0,
            tail_silence_ms: float = 0.0,
    ):
        self._speaker_conf = speaker
        self.callback = callback
        self.tone = tone
        self.voice: dict | None = voice
        self.channel = channels
        self.audio_format = audio_format
        self.sample_rate = sample_rate
        self._start_buffer_ms = start_buffer_ms
        self._tail_silence_ms = tail_silence_ms
        self.committed = False
        self.done = ThreadSafeEvent()
        self.text_buffer = ""
        self.exception: Optional[Exception] = None
        self._started = ThreadSafeEvent()
        self._running_loop = loop
        self._has_valid_text = False
        self._batch_id = batch_id or unique_id()
        self._text_lock = asyncio.Lock()
        self._chunks: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self.texts: asyncio.Queue[str | None] = asyncio.Queue()
        self._clauses: list[SpeechClause] = []
        self._log_prefix = f"[VolcTTSBatch][id={batch_id}  voice={self.voice} tone={self.tone}]"
        self._logger = logger
        VolcengineTTSBatch.instance_count += 1

    def speaker(self) -> SpeakerConf:
        conf = self._speaker_conf.model_copy()
        if self.voice is not None:
            voice_conf = VoiceConf(**self.voice)
            conf.voice = voice_conf
        return conf

    def __del__(self):
        # 检查内存泄漏.
        VolcengineTTSBatch.instance_count -= 1

    async def append(self, audio: np.ndarray) -> None:
        await self._chunks.put(audio)

    def append_clause(self, clause: SpeechClause) -> None:
        self._clauses.append(clause)

    def clauses(self) -> list[SpeechClause]:
        return list(self._clauses)

    def batch_id(self) -> str:
        return self._batch_id

    async def start(self) -> None:
        self._started.set()

    def is_started(self) -> bool:
        return self._started.is_set()

    async def wait_started(self) -> None:
        if self._started.is_set():
            return
        elif self.done.is_set():
            return
        wait_started_task = asyncio.create_task(self._started.wait())
        wait_done_task = asyncio.create_task(self.done.wait())
        done, pending = await asyncio.wait([wait_started_task, wait_done_task], return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        _ = await asyncio.gather(wait_started_task, wait_done_task, return_exceptions=True)

    async def items(self) -> AsyncIterator[TTSItem]:
        if not self._started:
            return
        chunks = self._chunks
        # 预缓冲: 攒够 start_buffer_ms 的样本再吐出首块, 避免起播断流劈音.
        start_samples = int(self.sample_rate * self._start_buffer_ms / 1000)
        buffered: list[np.ndarray] = []
        buffered_n = 0
        while buffered_n < start_samples:
            audio = await chunks.get()
            if audio is None:
                # 流短于预缓冲窗口 — 整体放一帧, 附尾文本 + 尾静音.
                if buffered:
                    yield self._make_item(np.concatenate(buffered), tail_text=True)
                return
            buffered.append(audio)
            buffered_n += len(audio)

        for audio in buffered:
            yield self._make_item(audio, tail_text=False)

        # 正常 one-chunk lookahead; 最后一帧附尾文本 + 尾静音 (拿不到 text-音频对齐时).
        prev_audio = None
        while True:
            audio = await chunks.get()
            if audio is None:
                if prev_audio is not None:
                    yield self._make_item(prev_audio, tail_text=True)
                return
            if prev_audio is not None:
                yield self._make_item(prev_audio, tail_text=False)
            prev_audio = audio

    def _make_item(self, audio: np.ndarray, *, tail_text: bool) -> TTSItem:
        if tail_text:
            audio = self._pad_tail(audio)
        return TTSItem(
            tone=self.tone,
            voice=self.voice,
            audio_format=self.audio_format,
            channels=self.channel,
            sample_rate=self.sample_rate,
            audio=audio,
            text=speech_tail(self.text_buffer) if tail_text else "",
        )

    def _pad_tail(self, audio: np.ndarray) -> np.ndarray:
        n = int(self.sample_rate * self._tail_silence_ms / 1000)
        if n <= 0:
            return audio
        pad = np.zeros(n if audio.ndim == 1 else (n, audio.shape[1]), dtype=audio.dtype)
        return np.concatenate([audio, pad])

    def with_callback(self, callback: TTSAudioCallback) -> None:
        self.callback = callback

    def fail(self, reason: str) -> None:
        self.exception = RuntimeError(reason)
        self.done.set()
        self.commit()

    def feed(self, text: str):
        if self.done.is_set():
            return
        self.text_buffer += text
        # 已经有过数据了.
        if self._has_valid_text:
            self._logger.debug("%s feed text `%s`", self._log_prefix, text)
            self._running_loop.call_soon_threadsafe(self.texts.put_nowait, text)
        # 这里只能 lstrip
        elif stripped := self.text_buffer.lstrip():
            self._logger.debug("%s feed first legal text `%s`", self._log_prefix, stripped)
            self._running_loop.call_soon_threadsafe(self.texts.put_nowait, stripped)
            self._has_valid_text = True

    def commit(self):
        self.committed = True
        self._logger.info("%s batch commited", self._log_prefix)
        self._running_loop.call_soon_threadsafe(self.texts.put_nowait, None)

    def is_closed(self) -> bool:
        return self.done.is_set()

    def is_committed(self) -> bool:
        return self.committed

    async def close(self) -> None:
        if self.done.is_set():
            return
        self.commit()
        self.done.set()
        self._logger.info("%s batch close. instances count: %d", self._log_prefix, self.instance_count)
        self._chunks.put_nowait(None)

    async def wait_done(self, timeout: float | None = None):
        if timeout is not None and timeout > 0.0:
            await asyncio.wait_for(self.done.wait(), timeout=timeout)
        else:
            await self.done.wait()
        # 抛出异常.
        if self.exception is not None:
            raise self.exception


class VolcengineTTS(TTS):
    """
    火山引擎实现的流式 tts
    todo: 将它放到独立线程中运行.
    """

    def __init__(
            self,
            *,
            conf: VolcengineTTSConf | None = None,
            logger: LoggerItf | None = None,
    ):
        self.logger = logger or logging.getLogger("moss")
        self._log_prefix = "[VolcengineTTS] "

        # ---- 配置状态 --- #
        # 当前生成的 Batches.
        self._conf = conf or VolcengineTTSConf()
        self._current_speaker: str = self._conf.default_speaker
        self._current_speaker_conf: SpeakerConf = self._conf.default_speaker_conf()

        # --- runtime --- #
        self._starting = False
        self._started = True
        self._running_loop: Optional[asyncio.AbstractEventLoop] = None
        self._main_loop_task: Optional[asyncio.Task] = None
        self._closing_event = ThreadSafeEvent()
        self._closed_event = ThreadSafeEvent()

        self._tts_connection_conf = self._current_speaker_conf

        self._pending_batches_queue: asyncio.Queue[VolcengineTTSBatch | None] = asyncio.Queue()
        self._unfinished_batches: deque[VolcengineTTSBatch] = deque()
        self._running_batch: Optional[VolcengineTTSBatch] = None
        self._has_any_batch_event = asyncio.Event()

        self._consume_pending_batches_task: Optional[asyncio.Task] = None
        self._default_tts_info = self.get_info()

    def get_info(self) -> TTSInfo:
        return self._conf.to_tts_info(self._current_speaker)

    def use_tone(self, config_key: str) -> None:
        if config_key not in self._conf.speakers:
            raise LookupError(f"The voice {config_key} not found")
        conf = self._conf.speakers[config_key]
        self.logger.info("%s Using tone %s", self._log_prefix, config_key)
        self._current_speaker = config_key
        self._current_speaker_conf = conf.model_copy(deep=True)

    def current_tone(self) -> str:
        return self._current_speaker

    def set_voice(self, config: dict[str, Any]) -> None:
        voice = VoiceConf(**config)
        self._current_speaker_conf.voice = voice
        self.logger.info("%s set current vocie %s", self._log_prefix, config)

    def get_voice(self) -> dict[str, Any]:
        return self._current_speaker_conf.voice.model_dump()

    def _check_running(self) -> None:
        if not self._started or self._closing_event.is_set():
            raise RuntimeError("TTS is closed")

    def new_batch(
            self,
            batch_id: str = "",
            *,
            callback: TTSAudioCallback | None = None,
            voice: dict[str, Any] | None = None,
            tone: str | None = None,
    ) -> TTSBatch:
        self._check_running()
        self.logger.info("%s create new tts batch %s", self._log_prefix, batch_id)
        batch = self._create_batch(batch_id, callback, voice, tone)
        self._pending_batches_queue.put_nowait(batch)
        self._has_any_batch_event.set()
        return batch

    def _create_batch(
            self,
            batch_id: str = "",
            callback: TTSAudioCallback | None = None,
            voice: dict[str, Any] | None = None,
            tone: str | None = None,
    ) -> VolcengineTTSBatch:
        speaker_conf = self._current_speaker_conf
        if tone is not None and tone != self.current_tone():
            speaker_conf = self._conf.speakers.get(tone, speaker_conf)
        tts_batch = VolcengineTTSBatch(
            loop=self._running_loop,
            speaker=speaker_conf,
            voice=voice,
            tone=tone or self._current_speaker,
            batch_id=batch_id,
            callback=callback,
            logger=self.logger,
            audio_format=self._default_tts_info.audio_format,
            channels=self._default_tts_info.channels,
            sample_rate=self._default_tts_info.sample_rate,
            start_buffer_ms=self._conf.start_buffer_ms,
            tail_silence_ms=self._conf.tail_silence_ms,
        )
        return tts_batch

    async def _main_loop(self):
        """tts main connection loop"""
        # 没有关闭前, 一直执行这个循环.
        while not self._closing_event.is_set():
            task = None
            batch = None
            try:
                if len(self._unfinished_batches) > 0:
                    batch = self._unfinished_batches.popleft()
                else:
                    # 等待到有 batch 存在.
                    await self._has_any_batch_event.wait()
                    if self._pending_batches_queue.empty():
                        # 发现实际上没有 batch.
                        self._has_any_batch_event.clear()
                        continue
                    # 等待一个 connection loop 完成. 要求不会抛出任何异常. 除了 cancel.
                    batch = await self._pending_batches_queue.get()
                    if batch is None:
                        # 拿到毒丸.
                        break
                # 这个 loop 会持续消费 batch, 直到超过等待时间还没有新 batch 为止.
                task = asyncio.create_task(self._start_consuming_batch_loop(batch))
                # 创建一个可以 cancel 的 task. 它自己应该不要抛出 cancel 异常.
                self._consume_pending_batches_task = task
                # 阻塞等待这个消费循环结束.
                await task
            except asyncio.CancelledError:
                # 不需要记录.
                self.logger.info("%s TTS cancelled", self._log_prefix)
                pass
            except Exception as e:
                self.logger.error("%s TTS main loop got exception: %s", self._log_prefix, e)
            finally:
                if task is not None and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                # make sure batch is closed
                if batch is not None and not batch.is_closed():
                    await batch.close()
                self._consume_pending_batches_task = None
                self.logger.info("%s TTS main loop is closed", self._log_prefix)
                self._consume_pending_batches_task = None

    async def _start_consuming_batch_loop(self, batch: VolcengineTTSBatch):
        try:
            if batch.is_closed():
                # 已经被关闭了.
                return
            speaker = batch.speaker()
            # 当前火山的 resource id
            resource_id = speaker.resource_id or self._conf.resource_id
            connection_id = unique_id()
            header = self._conf.gen_header(connection_id=connection_id, resource_id=resource_id)
            url = self._conf.url
            # 创建初始连接. header 含 app-key / access-key, 日志必须脱敏.
            redacted = {k: ("***" if "key" in k.lower() else v) for k, v in header.items()}
            self.logger.info("%s prepare to connect to %s with header %s", self._log_prefix, url, redacted)
            async with connect(url, additional_headers=header) as ws:
                # 建连确认.
                await start_connection(ws)
                self.logger.debug("%s start connection %s", self._log_prefix, connection_id)
                # 接受确认的事件. 完成握手.
                await wait_for_event(
                    ws,
                    MsgType.FullServerResponse,
                    EventType.ConnectionStarted,
                )
                self.logger.debug("%s connection %s started", self._log_prefix, connection_id)

                # 消费完第一个 batch.
                goon = await self._consume_batch_in_connection(batch, connection=ws, current_resource_id=resource_id)
                # 消费后续的 batch.
                if goon:
                    await self._consume_pending_batches(connection=ws, resource_id=resource_id)
                # 全部结束了, 就退出来. 等待外层继续调度.
                self.logger.info("%s consume batch loop %s is done", self._log_prefix, connection_id)
                # 发送退出信号. 不等待握手了.
                await finish_connection(ws)

        except ConnectionClosedOK:
            self.logger.info("%s TTS connection closed ok", self._log_prefix)
        except ConnectionClosed:
            self.logger.info("%s TTS connection closed", self._log_prefix)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.logger.exception("%s Consume batch loop failed: %s", self._log_prefix, e)
        finally:
            self.logger.info("%s consuming batch loop done", self._log_prefix)

    async def _consume_batch_in_connection(
            self,
            batch: VolcengineTTSBatch,
            connection: ClientConnection,
            current_resource_id: str,
    ) -> bool:
        if batch.is_closed():
            return True
        batch_id = batch.batch_id()
        try:
            self._running_batch = batch
            # 阻塞等待到 batch 被允许开始.
            await batch.wait_started()
            resource_id = batch._speaker_conf.resource_id or current_resource_id
            if resource_id != current_resource_id:
                # 连接不一致, 将未完成的 batch 入队, 关闭整个连接.
                self._unfinished_batches.append(batch)
                return False

            session = self._conf.to_session(batch.speaker())
            # 开启 session.
            await start_session(
                connection,
                session.to_payload_bytes(),
                batch_id,
            )
            # 等待拿到 session 启动的事件.
            msg = await wait_for_event(connection, MsgType.FullServerResponse, EventType.SessionStarted)
            self.logger.info("%s receive session connected %s", self._log_prefix, msg)
            # 开始发送文本的流程.
            send_task = asyncio.create_task(self._send_batch_text_to_server(batch, session, connection))
            # 开始接受音频的流程.
            receive_task = asyncio.create_task(self._receive_batch_audio_from_server(batch, connection))
            # 等两个都完成, 才能进入下一步.
            send_and_receive = asyncio.gather(send_task, receive_task, return_exceptions=True)
            # 等待 done.
            batch_closed = asyncio.create_task(batch.wait_done())
            done, pending = await asyncio.wait([send_and_receive, batch_closed], return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()

            # batch 被提前关闭了.
            if batch_closed in done:
                self.logger.info("%s batch %s closed before send and receive", self._log_prefix, batch_id)
                # 取出 batch.wait_done() 抛出的异常, 否则这个 task 的异常会一直无人认领,
                # 在 gc 时触发 "Task exception was never retrieved".
                closed_exc = batch_closed.exception()
                if closed_exc is not None:
                    self.logger.error("%s batch %s closed with error: %s", self._log_prefix, batch_id, closed_exc)
                send_and_receive.cancel()
                send_task.cancel()
                receive_task.cancel()
                # gather future 取消后同样要 await 掉, 否则它的 CancelledError 也会
                # 以 "exception was never retrieved" 形式在 gc 时冒出来.
                with contextlib.suppress(asyncio.CancelledError):
                    await send_and_receive
                return False

            result = await send_and_receive
            for r in result:
                if isinstance(r, Exception):
                    self.logger.exception("%s Batch task failed: %s", self._log_prefix, r)

            # 正常完成返回 true
            return True
        except asyncio.CancelledError:
            self.logger.info("%s Consume batch cancelled", self._log_prefix)
            return False
        except ValueError as e:
            self.logger.exception("%s Consume batch failed: %s", self._log_prefix, e)
            return False
        finally:
            # 保证必须要关闭 batch.
            if not batch.is_closed():
                await batch.close()
            self._running_batch = None

    async def _send_batch_text_to_server(
            self,
            batch: VolcengineTTSBatch,
            session: Session,
            connection: ClientConnection,
    ) -> None:
        batch_id = batch.batch_id()
        try:
            self.logger.info("%s start to send text of batch %s", self._log_prefix, batch_id)
            first = True
            while not batch.is_closed():
                # 发送文本.
                await asyncio.sleep(0)
                text = await batch.texts.get()
                if text is None:
                    # 拿到了毒丸.
                    self.logger.info("%s get text from batch %s finished", self._log_prefix, batch_id)
                    break
                self.logger.debug("%s send text %r of batch %s", self._log_prefix, text, batch_id)
                if first:
                    self.logger.info("%s send first text of batch %s", self._log_prefix, batch_id)
                    first = False

                # 发送给服务端.
                payload = session.to_request_payload_bytes(text)
                await task_request(
                    connection,
                    payload,
                    session_id=batch_id,
                )
            if batch.committed:
                await finish_session(connection, batch_id)
            else:
                # 提前被中断了, 都没有正确提交.
                await cancel_session(connection, batch_id)

        except asyncio.CancelledError:
            pass
        except (ConnectionClosedOK, ConnectionClosed):
            raise
        except Exception as e:
            self.logger.exception("%s Send batch text failed: %s", self._log_prefix, e)
            batch.fail(str(e))
        finally:
            self.logger.info("%s batch %s send text done", self._log_prefix, batch_id)

    async def _receive_batch_audio_from_server(
            self,
            batch: VolcengineTTSBatch,
            connection: ClientConnection,
    ) -> None:
        batch_id = batch.batch_id()
        callback = batch.callback
        try:
            first = True
            while not batch.is_closed():
                await asyncio.sleep(0)
                msg = await receive_message(connection)
                self.logger.debug("%s session %s receive message %s", self._log_prefix, batch_id, msg)
                if msg.session_id and msg.session_id != batch_id:
                    # 长连接会被复用: 上一个 session 的尾包可能此刻才到, 不能拼进当前 batch.
                    self.logger.info(
                        "%s batch %s drop stale message from session %s (type=%s)",
                        self._log_prefix,
                        batch_id,
                        msg.session_id,
                        msg.type,
                    )
                    continue
                if msg.type == MsgType.Error:
                    self.logger.error(
                        "%s batch %s received error message %s",
                        self._log_prefix,
                        batch_id,
                        msg,
                    )
                    # 服务端报错意味着这一批音频不完整, 标记 batch 失败, 让下游 wait_done 能感知.
                    batch.fail(f"TTS server returned error message: {msg}")
                    break
                elif msg.type == MsgType.FullServerResponse:
                    if msg.event in {EventType.SessionFinished, EventType.SessionCanceled}:
                        self.logger.info("%s session finished %s", self._log_prefix, batch_id)
                        # break the loop
                        break
                    elif msg.event == EventType.TTSSentenceStart:
                        pass
                    elif msg.event == EventType.TTSSentenceEnd:
                        pass
                    elif msg.event == EventType.TTSSubtitle:
                        clause = SpeechClause.model_validate_json(msg.payload)
                        batch.append_clause(clause)

                if msg.type == MsgType.AudioOnlyServer:
                    # 首包
                    audio_data = msg.payload
                    if first:
                        self.logger.info("%s receive first audio of batch %s", self._log_prefix, batch_id)
                        first = False
                    if len(audio_data) > 0:
                        # todo: 先写死是 int16
                        np_data = np.frombuffer(audio_data, dtype=np.int16)
                        if callback:
                            callback(np_data)
                        # 给 batch 自己添加音频信息.
                        await batch.append(np_data)
            self.logger.info("%s batch %s receive task done", self._log_prefix, batch_id)
        except asyncio.CancelledError:
            pass
        except (ConnectionClosedOK, ConnectionClosed) as e:
            # 和发送侧保持一致: 连接在接收中途断开是异常情况, 不能静默吞掉.
            self.logger.info(
                "%s Receive batch %s interrupted by closed connection: %s",
                self._log_prefix,
                batch_id,
                e,
            )
            raise
        except Exception as e:
            self.logger.exception("%s Receive batch %s audio failed: %s", self._log_prefix, batch_id, e)
            raise e
        finally:
            self.logger.info("%s Receive batch %s audio done", self._log_prefix, batch_id)

    async def _consume_pending_batches(self, connection: ClientConnection, resource_id: str) -> None:
        while not self._closing_event.is_set():
            # 尝试获取一个最新的 batch.
            try:
                # 等待下一个 batch, 直到超时为止. 超时后关闭 connection, 避免浪费服务端.
                batch = await asyncio.wait_for(self._pending_batches_queue.get(), timeout=self._conf.disconnect_on_idle)
                # 完成对这个 batch 的执行.
                goon = await self._consume_batch_in_connection(batch, connection, resource_id)
                if not goon:
                    # 这个 loop 不行了, 要从头开始运行.
                    break
            except asyncio.TimeoutError:
                # 超时还没拿到新的 batch, tts 就关闭 connection 了.
                self.logger.info(
                    "%s close connection after disconnect timeout %s",
                    self._log_prefix,
                    self._conf.disconnect_on_idle,
                )
                return

    async def clear(self) -> None:
        self._check_running()
        # 清空通知事件.
        self._has_any_batch_event.clear()
        # 清空老队列.
        old_queue = self._pending_batches_queue
        self._pending_batches_queue = asyncio.Queue()
        # 取消运行中的消费对象.
        if self._consume_pending_batches_task is not None:
            self._consume_pending_batches_task.cancel()
        # 设置所有元素为废弃. 速度应该挺快的.
        while not old_queue.empty():
            batch = await old_queue.get()
            await batch.close()

    async def start(self) -> None:
        if self._starting:
            return
        self._starting = True
        self._running_loop = asyncio.get_running_loop()
        self._main_loop_task = asyncio.create_task(self._main_loop())
        self._started = True

    async def close(self) -> None:
        if self._closing_event.is_set():
            return
        self.logger.info("%s closing...", self._log_prefix)
        self._closing_event.set()
        self._pending_batches_queue.put_nowait(None)
        if self._main_loop_task is not None:
            self._main_loop_task.cancel()
            try:
                await self._main_loop_task
            except asyncio.CancelledError:
                pass
            finally:
                self._main_loop_task = None
        self._closed_event.set()
