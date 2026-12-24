"""Speech contract — audio capture, playback, and streaming speech interfaces."""

import asyncio
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Callable, AsyncIterable
from typing_extensions import TypedDict

import numpy as np
from pydantic import BaseModel, Field

__all__ = [
    "AudioFormat",
    "Speech",
    "SpeechStream",
    "StreamAudioPlayer",
    "PlaybackSample",
    "TTS",
    "TTSItem",
    "TTSAudioCallback",
    "TTSBatch",
    "TTSInfo",
    "TTSSpeech",
    "Word",
    "SpeechClause",
    "SpeechSegment",
    "split_speech_tokens",
    "speech_tail",
    "speech_head",
    "SpeechInterruption",
]

# 中文无空格, text.split() 会把整句中文当成 1 个 token; 用正则把英文单词 + 每个 CJK 字符拆开,
# 中英混排都能得出合理计数. 供 backends 附"尾帧文本"与 stopped_message 计数共用.
_WORD_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")
_TAIL_WORDS = 6


def split_speech_tokens(text: str) -> list[str]:
    """切 token 只为计数 — 切完不再拼回文本, 拼接会改变原文. 要回显请用 speech_tail."""
    return _WORD_RE.findall(text)


def speech_tail(text: str, n: int = _TAIL_WORDS) -> str:
    """取文本尾部的最后 n 个 token (中英混排, 中文按字符计), 原样切片保留原文.

    token 只用来定位起点: 中文逐字成 token, 若按 token 重新拼接会插入原文本没有的空格
    ("已经" → "已 经"), 所以这里切原串而不是 join tokens.
    """
    matches = list(_WORD_RE.finditer(text))
    if not matches:
        return ""
    start = matches[-n].start() if n <= len(matches) else matches[0].start()
    return text[start:].strip()


def speech_head(text: str, n: int = _TAIL_WORDS) -> str:
    """取文本头部的前 n 个 token (中英混排, 中文按字符计), 原样切片保留原文.

    ``speech_tail`` 的对称物: token 只用来定位终点, 切原串而不是 join tokens,
    否则中文会被插入原文本没有的空格.
    """
    if n <= 0:
        return ""
    matches = list(_WORD_RE.finditer(text))
    if not matches:
        return ""
    end = matches[n - 1].end() if n <= len(matches) else len(text)
    return text[:end].strip()


class SpeechInterruption(BaseModel):
    """一段话被打断时留下的痕迹: 说到哪了, 还剩什么没说.

    诚实约定与 ``played_text()`` / ``unplayed()`` 一致: ``""`` / ``None`` 是「这个实现
    给不出」, 不是「没有」. 不设 reason 字段 —— 谁掐的 (clear / replace / barge-in /
    cancel) 是掐的一方知道的, 不是流知道的.
    """

    stream_id: str = ""
    played_seconds: float = 0.0
    played_text: str = ""
    unplayed_text: str | None = None
    at: float = 0.0


class SpeechStream(ABC):
    """
    Speech 创建的单个 Stream.
    Shell 发送文本的专用模块. 是对语音或文字输出的高阶流式抽象, 用来解决模型输出的文本流式转换成语音的需求.
    一个 speech 可以同时创建多个 stream, 但执行 tts 的顺序按先后排列.
    """

    def __init__(
            self,
            id: str,  # 所有文本片段都有独立的全局唯一id, 通常是 command_token.part_id
            *,
            committed: bool = False,  # 是否完成了这个 stream 的提交
    ):
        self.id = id
        self.committed = committed
        self._text_callbacks: list[Callable[[str], None]] = []

    @property
    def stream_id(self) -> str:
        return self.id

    def on_text(self, callback: Callable[[str], None]) -> Callable[[], None]:
        """注册文本回调: 每当有文本片段进入本 stream (feed 时) 回调一次.

        与 ``on_clause`` 的区别是时间点: 这里不等合成、更不等播放 —— 纯文本
        一进入流就能看见 (字幕/弹幕不需要等声音播到那一句).
        """
        self._text_callbacks.append(callback)

        def _dispose() -> None:
            if callback in self._text_callbacks:
                self._text_callbacks.remove(callback)
        return _dispose

    def feed(self, text: str, *, complete: bool = False) -> None:
        """
        添加文本片段到输出流里.
        由于文本可以通过 tts 生成语音, 而 tts 有独立的耗时, 所以通常一边解析 command token 一边 buffer 到 tts 中.
        而音频允许播放的时间则会靠后, 必须等上一段完成后才能开始播放下一段.

        :param text: 文本片段
        :type complete: 输出流是否已经结束.
        """
        if self.committed:
            # 不 buffer.
            return
        if text:
            # 文本不为空.
            self._buffer(text)
            for callback in list(self._text_callbacks):
                callback(text)
        if complete:
            # 提交.
            self.commit()

    @abstractmethod
    async def fail(self, err: Exception) -> None:
        """
        根据异常的类型, 决定 stream 是否要终止.
        """
        pass

    @abstractmethod
    def _buffer(self, text: str) -> None:
        """
        真实的 buffer 逻辑,
        """
        pass

    def commit(self) -> None:
        """
        必须可重入.
        """
        if self.committed:
            return
        self.committed = True
        self._commit()

    @abstractmethod
    def _commit(self) -> None:
        """真实的结束 stream 讯号. 如果 stream 通过 tts 实现, 这个讯号会通知 tts 完成输出."""
        pass

    @abstractmethod
    def buffered(self) -> str:
        """
        返回已经缓冲的文本内容, 可能经过了加工.
        """
        pass

    def unplayed(self) -> str | None:
        """还没说出口的文本 —— 判断「这段话还剩多长」用的那个数.

        与 ``played_text()`` 同一套诚实约定: ``None`` 表示这个实现给不出, 而不是
        「没有剩余」。给不出就是给不出, 调用方不许拿空串冒充零。
        """
        return None

    def played_text(self) -> str:
        """已经被真实播放出去的文本; 拿不到 text↔音频对齐时返回空串.

        与 ``buffered()`` (已喂入文本, 领先于播放) 相对: 这里只算真的播出声的那部分,
        因此可以当作"听者听到了什么"的记账。本方法只报对齐结果, 不做任何降级 —
        空串即"这个实现给不出", 由调用方决定用什么近似替代.
        """
        return ""

    def interruption(self) -> 'SpeechInterruption | None':
        """被提前掐断时留下的痕迹; 走到尽头 (或本实现不报) 返回 None.

        只有流自己知道它有没有走到尽头 —— 所以「是不是被打断」的判据在这里, 不在
        ``is_closed()`` 上 (后者把「说完了」和「被掐了」混成一件事).
        """
        return None

    def on_sample(self, callback: Callable[['PlaybackSample'], None]) -> Callable[[], None]:
        """注册 sample 回调: 播放真实样本时回调 callback. 返回 disposer 移除回调.

        默认 no-op (返回空 disposer, 不收样本): 不产生真实播放样本的实现
        (如 NullSpeech) 无需覆盖; 产生样本的实现 (如 TTSSpeechStream) 应覆盖,
        只回调属于本 stream (stream_id 匹配) 的样本.
        """
        return lambda: None

    def on_clause(self, callback: Callable[['SpeechClause'], None]) -> Callable[[], None]:
        """注册本 stream 的 clause 回调: 每句真的播完了才回调一次. 返回 disposer.

        与 ``Speech.on_clause`` 同名同理, 差别只在范围: 那个跨所有 segment, 这个只属于
        本 stream——并发出声时进度不会串台. 默认 no-op (拿不到字幕对齐的实现无需覆盖).
        """
        return lambda: None

    @abstractmethod
    async def wait_played(self) -> None:
        """
        阻塞等待到播放完成或结束. start & commit & play & closed 四元条件构成.
        - commit: 文本被全部提交.
        - synthesis: 允许开始 tts 合成. 文本没提交完, 也可以开始解析.
        - play: 允许音频开始播放.
        以上三个参数可以乱序调用.
        为何如此呢?

        1. 纯流式交互中, 文本输入, tts 解析, 音频播放三者均为并行的.
        2. 新的 Stream 只有在 Play 的时候, 才会关闭上一个 Stream. 所以上一个 Stream 未完成, 新的 Stream 也可以 synthesis
        3. 文本没有完成 commit 时, synthesis 和 play 都不能结束.
        4. close 时, 所有流程一起结束.

        - close 如果 stream 关闭了, 则等待也终止.
        """
        pass

    @abstractmethod
    async def start_synthesis(self) -> None:
        """
        允许开始解析输入文本.
        要求这个函数可重入.
        """
        pass

    @abstractmethod
    async def start_play(self) -> None:
        """
        允许播放声音. 在允许播放声音的同时, 上一个 Stream 必须被关闭.
        """
        pass

    @abstractmethod
    async def close(self):
        """
        关闭, 结束 speech stream.
        要求这个函数可重入.
        """
        pass

    @abstractmethod
    def is_closed(self) -> bool:
        """
        是否已经运行结束.
        """
        pass

    async def play(
            self,
            sample_callback: list['PlaybackSample'] | Callable[['PlaybackSample'], None] | None = None,
    ) -> None:
        """
        播放文本的完整生命周期.

        :param sample_callback: 非空时, 真实播放样本会追加到此列表 (或回调), 供调用方
            (如 command) 读取"实际播出了什么、播了多久". play 结束 (正常/异常/取消) 都会摘除注册.
        """
        if self.is_closed():
            return
        disposer = None
        if isinstance(sample_callback, list):
            sample_callback = sample_callback.append
        if sample_callback is not None:
            disposer = self.on_sample(sample_callback)
        try:
            async with self:
                # 不会主动 commit.
                # 如果没有开始解析, 这时要开启.
                await self.start_synthesis()
                # 如果没有允许播放, 这时要允许播放.
                await self.start_play()
                await self.wait_played()
        finally:
            if disposer:
                disposer()

    async def speak(self, chunks__: AsyncIterable[str], samples: list['PlaybackSample'] | None = None) -> None:
        """
        完整的生命周期展示 (code as prompt): 从 iterable 喂文本并流式播放.

        :param samples: 非空时, 真实播放样本会追加到此列表 (与 play() 同).
            speak 结束 (正常/异常/取消) 都会摘除注册.
        """
        disposer = None
        if samples is not None:
            disposer = self.on_sample(samples.append)
        try:
            async with self:
                # 开启解析
                await self.start_synthesis()
                # 开启执行.
                await self.start_play()
                async for chunk in chunks__:
                    self.feed(chunk)
                # speak 会保证 commit.
                self.commit()
                await self.wait_played()
        finally:
            if disposer:
                disposer()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if exc_val is not None:
            await self.fail(exc_val)
        await self.close()

    @abstractmethod
    def close_sync(self) -> None:
        """
        需要支持同步调用.
        """
        pass


class Speech(ABC):
    """
    文本输出模块. 通常和语音输出模块结合.
    """

    @abstractmethod
    def new_segment(self, *, batch_id: Optional[str] = None) -> SpeechStream:
        """
        创建一个新的输出流, 第一个 stream 应该设置为 play
        """
        pass

    def on_clause(self, callback: Callable[['SpeechClause'], None]) -> Callable[[], None]:
        """注册 clause 结果回调: 每句说出的 clause 播放完成时回调一次.

        对齐听侧 ``RecognitionEvent.clause`` (文本). 默认 no-op (返回空 disposer).
        产生 clause 结果的实现 (TTSSpeech) 覆写, 由真实播放样本对齐触发 (非 TTS 返回即触发).
        """
        return lambda: None

    def on_text(self, callback: Callable[[str], None]) -> Callable[[], None]:
        """注册文本回调: 每段进入说话流的文本片段在合成/播放之前就回调一次.

        给"纯文本先到"的消费者 (如字幕/弹幕): clause 对齐可能等播放, on_text 不等.
        默认 no-op; TTSSpeech 覆写并转发到每个 stream 的 on_text.
        """
        return lambda: None

    def on_segment(self, callback: Callable[['SpeechSegment'], None]) -> Callable[[], None]:
        """注册 segment 结果回调: 一个 segment (一个 say) 播放结束时回调一次.

        对齐听侧 ``RecognitionSegment`` (文本 + 音频存储单位). 默认 no-op.
        """
        return lambda: None

    @abstractmethod
    def streams(self) -> list[SpeechStream]:
        """还活着的输出流 —— 已经交出、还没播完的那些.

        这是「我现在还有多少话没出口」的唯一来源. 抽象在这里而不是让调用方去问具体
        后端: 谁来持有流, 谁就负责回答; 拿不到的实现在这里没有第二种说法.
        """
        pass

    @abstractmethod
    def is_running(self) -> bool:
        pass

    @abstractmethod
    async def clear(self) -> list[str]:
        """
        清空所有输出中的 output
        """
        pass

    def last_interruption(self) -> 'SpeechInterruption | None':
        """最近一次被打断的说话留下的记录; 没有 (或本实现不报) 就是 None.

        状态而非事件: 下一句开口时替换/清掉, 不是被读一次就清.
        """
        return None

    @abstractmethod
    async def start(self) -> None:
        pass

    @abstractmethod
    async def close(self) -> None:
        pass

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    @abstractmethod
    async def wait_closed(self) -> None:
        pass

    async def run_until_closed(self) -> None:
        async with self:
            await self.wait_closed()


class AudioFormat(Enum):
    PCM_S16LE = "s16le"
    PCM_F32LE = "float32le"


@dataclass
class PlaybackSample:
    """Player 实际播放的可感知样本.

    携带原始 PCM (int16 bytes)、拼接身份 (stream_id + fragment_id)、该片段对应的
    文本 (text, 自解释真实播放内容)、时间/时长, 以及轻量响度摘要 (rms_db + peak).
    消费方按需做 FFT / 频谱分析, 或用 text 对齐"当前真实播出的文本".

    计算发生在音频真正写入设备的时刻 (_audio_worker 写路径), 不是 add 入队时刻.
    """

    pcm: bytes = b""
    segment_id: str = ""
    fragment_id: str = ""
    text: str = ""
    timestamp: float = 0.0
    duration: float = 0.0
    sample_rate: int = 0
    rms_db: float = 0.0
    peak: float = 0.0


class StreamAudioPlayer(ABC):
    """
    音频播放的极简抽象.
    底层可能是 miniaudio, pulseaudio 或者别的实现.
    """

    audio_type: AudioFormat
    channels: int
    sample_rate: int

    @abstractmethod
    async def start(self) -> None:
        """
        启动 audio player.
        """
        pass

    @abstractmethod
    async def close(self) -> None:
        """
        关闭连接
        """
        pass

    async def __aenter__(self):
        await self.start()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    @abstractmethod
    async def clear(self) -> None:
        """
        清空当前输入的可播放片段, 立刻终止当前的播放内容.
        """
        pass

    @abstractmethod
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
        """
        添加音频片段. 关于音频的参数, 用来方便做转码 (根据底层实现判断转码的必要性)

        注意: 这个接口是非阻塞的, 通常会立刻返回. 方便提前把流式的音频片段都 buffer 好.

        :param chunk: audio chunk
        :param audio_type: audio type (for resample)
        :param rate: audio rate (for resample)
        :param channels: audio channels
        :param stream_id: 可选的流标识. 相同 stream_id 的片段属于同一个播放流,
            消费方 (如 speech_storage) 用它分组拼接. 缺省为空串.
        :param fragment_id: 可选的片段身份 (通常是自增整数). 发送方传入, 消费方
            用它对齐 observe() 回调, 判断哪些片段拼接到一起. 缺省为空串.
        :param text: 该音频片段对应的文本. 随片段透传到 PlaybackSample.text,
            让观察者能对齐"当前真实播出的文本"而不必在外部维护映射. 缺省为空串.
        :return: 返回一个 second 为单位的时间戳, 每一个音频片段插入后, 会根据音频播放的时间计算一个新的播放结束时间.
        """
        pass

    @abstractmethod
    def observe(
            self,
            callback: Callable[[PlaybackSample], None],
    ) -> Callable[[], None]:
        """
        注册一个实际播放可感知观察者 (全局, 非 stream 作用域).

        callback 会在任何音频片段真正写入设备时被调用, 携带 PlaybackSample —
        其中 pcm 为原始 int16 bytes, stream_id / fragment_id / text 与 add() 时传入的一致,
        供消费方对齐拼接, 或自行按需做 FFT/频谱分析 (CLI / Screen-node / speech_storage).

        返回 unsubscribe 函数, 调用后观察者被移除. stream 生命周期不属于 player —
        何时结束由明确知道它的治理层 (speech 或外层控制 clear 的节点) 管理.
        """
        pass

    @abstractmethod
    async def wait_play_done(self, timeout: float | None = None) -> None:
        """
        等待所有输入的音频片段播放结束.
        实际上可能是阻塞到这个结束时间.
        """
        pass

    @abstractmethod
    def is_playing(self) -> bool:
        """
        返回当前是否在播放.
        有可能在运行中, 但没有任何音频输入.
        """
        pass

    @abstractmethod
    def is_closed(self) -> bool:
        """
        音频输入是否已经关闭了.
        """
        pass

    @abstractmethod
    def on_play(self, callback: Callable[[np.ndarray], None]) -> Callable[[], None]:
        """注册播放参考帧回调 (真实写入设备的那一帧), 返回 disposer (调用即摘除)."""
        raise NotImplementedError

    @abstractmethod
    def on_play_done(self, callback: Callable[[], None]) -> Callable[[], None]:
        """注册播放结束回调, 返回 disposer (调用即摘除)."""
        raise NotImplementedError


class TTSInfo(BaseModel):
    """
    反映出 tts 生成音频的参数, 用于播放时做数据的转换.
    """

    sample_rate: int = Field(description="音频的采样率")
    """音频片段的 rate"""

    channels: int = Field(default=1, description="音频的通道数")

    audio_format: str = Field(
        default=AudioFormat.PCM_S16LE.value,
        description="音频的默认格式, 还没设计好所有类型.",
    )

    voice_schema: Optional[dict] = Field(default=None, description="声音的 schema, 通常用来给模型看")

    tones: dict[str, str] = Field(default_factory=dict, description="tone name and description")
    current_tone: str = Field(default="", description="当前的声音")


_SampleRate = int
_Channels = int
TTSAudioCallback = Callable[[np.ndarray], None]


class TTSItem(TypedDict):
    """
    tts item 的数据.
    """

    text: str
    audio: np.ndarray  # 音频片段.
    sample_rate: int  # 对齐 sample rate
    audio_format: str  # 对齐 AudioFormat
    channels: int  # 对齐 Channels.
    tone: str  # 对齐 tone
    voice: dict  # 对齐 voice


class Word(BaseModel):
    """一个字的时间戳: 文本 + 起止时间 + 置信度.

    时间单位是秒 (float, 服务端原值). 字段走 snake_case, JSON 输入用 camelCase
    别名 (服务端返回 startTime/endTime). 注意: 听侧 ``RecognitionClause`` 用毫秒 (start_ms/end_ms),
    说侧这里用秒 — 两侧单位不同, 对齐时按需换算.
    """

    word: str = ""
    start_time: float = Field(default=0.0, alias="startTime", description="开始时间 (秒)")
    end_time: float = Field(default=0.0, alias="endTime", description="结束时间 (秒)")
    confidence: float = 0.0


class SpeechClause(BaseModel):
    """说侧一句 clause — 文本 + 字级时序 + 时间戳.

    由 TTS 服务端分句 (标点驱动) 产出, 一句一个. ``words[].start_time/end_time``
    是 session 内连续时间 (秒), 可对齐真实播放时长 (见 SpeechSegment 的切分).
    """

    text: str = ""
    words: list[Word] = Field(default_factory=list)
    timestamp: float = Field(default=0.0, description="该句播放完成时的墙钟时间 (秒)")


class SpeechSegment(BaseModel):
    """说侧一个 segment 的结果 — 音频存储单位 (文本 + clauses + 音频 buffer + 中断标记).

    ``stream = 1 segment``, ``segment = n clause``. ``audio`` 是 int16 PCM 字节,
    供监听方按需存文件 / 回放 (例如"说一句, 存下来, 以后播放").
    """

    segment_id: str = ""
    timestamp: float = Field(default=0.0, description="segment 播放结束时的墙钟时间 (秒)")
    text: str = ""
    clauses: list[SpeechClause] = Field(default_factory=list)
    audio: bytes = Field(default=b"", description="合成音频 int16 PCM, 供存储/回放")
    sample_rate: int = Field(default=0, description="audio 的采样率")
    channels: int = Field(default=1, description="audio 的声道数")
    interrupted: bool = False


class TTSBatch(ABC):
    """
    流式 tts 的批次. 简单解释一下批次的含义.

    假设有云端的 TTS 服务, 可以流式地解析 tts, 这样会创建一个 connection, 比如 websocket connection.
    这个 connection 并不是只能解析一段文本,  它可以分批 (可能并行, 可能不并行) 解析多段文本, 生成多个音频流.

    而这里的 tts batch, 就是用来理解多个音频流已经阻塞生成完毕.
    """

    @abstractmethod
    def batch_id(self) -> str:
        """
        唯一 id.
        """
        pass

    @abstractmethod
    def with_callback(self, callback: TTSAudioCallback) -> None:
        """
        设置一个 callback 取代已经存在的.
        当音频数据生成后, 就会直接回调这个 callback.
        """
        pass

    @abstractmethod
    def feed(self, text: str):
        """
        提交新的文本片段.
        """
        pass

    @abstractmethod
    def commit(self):
        """
        结束文本片段的提交. tts 应该要能生成文本完整的音频.
        """
        pass

    @abstractmethod
    async def start(self) -> None:
        """
        正式启动 Batch 的 TTS 过程.
        """
        pass

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    @abstractmethod
    async def close(self) -> None:
        """
        结束这个 batch.
        """
        pass

    @abstractmethod
    def is_committed(self) -> bool:
        """
        是否提交了文本.
        """
        pass

    @abstractmethod
    def is_closed(self) -> bool:
        """
        是否运行结束.
        """
        pass

    @abstractmethod
    def is_started(self) -> bool:
        """
        开始运行 tts 逻辑.
        """
        pass

    @abstractmethod
    async def items(self) -> AsyncIterable[TTSItem]:
        """
        返回生成的音频片段.
        :return AsyncIterable[TTSItem]: 音频片段.
        """
        pass

    def clauses(self) -> list[SpeechClause]:
        """本 batch 服务端分句产出的 clause (一句一个). 默认空 — 无字幕能力的实现不覆盖."""
        return []

    @abstractmethod
    async def wait_done(self, timeout: float | None = None):
        """
        阻塞等待这个 batch 结束. 包含两种情况:
        1. closed: 被提前关闭.
        2. done: 按逻辑顺序是先完成 commit 后, 再完成 tts, 才能算 done.
        """
        pass


class TTS(ABC):
    """
    实现一个可拆卸的 TTS 模块, 用来解析文本到语音.
    名义上是 Stream TTS, 实际上也可以不是.
    要求支持 asyncio 的 api, 但具体实现可以配合多线程.
    """

    @abstractmethod
    def new_batch(
            self,
            batch_id: str = "",
            *,
            callback: TTSAudioCallback | None = None,
            tone: str | None = None,
            voice: dict | None = None,
    ) -> TTSBatch:
        """
        创建一个 batch.
        这个 batch 有独立的生命周期阻塞逻辑 (wait until done)
        可以用来感知到 tts 是否已经完成了.
        完成的音频数据会发送给 callback. callback 应该要立刻播放音频.
        """
        pass

    @abstractmethod
    async def clear(self) -> None:
        """
        清空所有进行中的 tts batch.
        """
        pass

    @abstractmethod
    def get_info(self) -> TTSInfo:
        """
        返回 TTS 的配置项.
        这些配置项应该决定了 tts 的音色, 效果, 音量, 语速等各种参数. 每种不同实现, 底层的参数也会不一样.
        """
        pass

    @abstractmethod
    def use_tone(self, config_key: str) -> None:
        """
        选择一个配置好的音色.
        :param config_key: 与 tts_info 中一致.
        """
        pass

    @abstractmethod
    def current_tone(self) -> str:
        pass

    @abstractmethod
    def set_voice(self, config: dict[str, Any]) -> None:
        """
        设置一个临时的 voice config.
        """
        pass

    @abstractmethod
    def get_voice(self) -> dict[str, Any]:
        """
        返回当前的 voice 配置.
        """
        pass

    @abstractmethod
    async def start(self) -> None:
        """
        启动 tts 服务. 理论上一创建 Batch 就会尽快进行解析.
        """
        pass

    @abstractmethod
    async def close(self) -> None:
        """
        关闭 tts 服务.
        """
        pass

    async def __aenter__(self):
        await self.start()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


class TTSSpeech(Speech, ABC):
    """
    支持 TTS 的 speech.
    同样也能提供各种特殊的 command.
    """

    @abstractmethod
    def tts(self) -> TTS:
        pass

    @abstractmethod
    def player(self) -> StreamAudioPlayer:
        pass

    @abstractmethod
    def new_tts_stream(self, batch: TTSBatch) -> SpeechStream:
        pass
