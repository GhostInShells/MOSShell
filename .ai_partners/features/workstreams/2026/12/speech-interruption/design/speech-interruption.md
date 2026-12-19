# Speech Interruption — 抽象设计

状态: 提案（abstraction only，未写实现）。

## 1. 问题

`say` 的等待里只有两条能分出结果的收场路径：

| 路径 | 结果 | 模型看到什么 |
|---|---|---|
| 播完 | `play()` 正常返回 | `played 3.2s` |
| 被 `asyncio` cancel（interrupt / scope close） | `CancelledError` → `CommandUtil.reraise_stopped(...)` | STOPPED(301)：`played 3.2s, 15 words, stopped at ...尾字` |
| **被 `Speech.clear()` 掐掉** | **`play()` 正常返回** | **`played 3.2s`（和播完一模一样）** |

第三条是缺口。`clear()` 的调用点很多，且都是日常路径：

- `say(replace=True)` 的 prepare（`speech_module.py:239`）
- `clear_speech` 的 prepare（`speech_module.py:406`）
- `ctml_shell._clear()`（`ctml_shell.py:752`）
- 人插话的 barge-in（`host/voice/interleaved.py:129`、`host/listener/controller.py:_cut_speech`）
- `Speech.close()`（关停）
- 新流 `start_play()` 关掉 `_last_stream`（`stream_tts_speech.py:256`）

链路：`Speech.clear()` → `TTSSpeechStream.close()` 置 `_closed_event` → `wait_played()` 早退
（`stream_tts_speech.py:103-105`）→ `play()` 正常返回 → `say` 走 `return played_message(samples)`。

**结果**：模型以为这句话说完了。它不知道后半句被吞了，也不知道说到哪、还剩什么。

**探针已证**（临时脚本，TTSSpeechStream + 带 clause 的假 batch + VirtualStreamPlayer）：
播到一半 `await stream.close()` → `play()` 正常返回 `None`（不抛），
`played_text() == "第一句."`、`buffered() == "第一句.第二句."`；而正常播完时 `_play_done_event`
已经 set —— 这个事件是「播放循环跑到了尽头」的内部事实，可以当打断判据。

## 2. 契约今天知道什么

- `is_closed()`：把「说完了」和「被掐了」混成一件事。
- `played_text()`：clause 对齐给出的**真正播出口**的文本；没有对齐能力的后端返回 `""`。
- `unplayed()`：还没出口的文本。`TTSSpeechStream` 的实现是「有对齐就在 buffered 上切掉 played，
  否则返回整个 buffered」——**没有对齐时，正常播完也返回整个 buffered**（docstring 自认「保守的偏高」）。
  所以它不是打断判据，只能是状态行里「还有多少没说」的上界。
- `buffered()`：已喂入文本（领先于播放）。
- `SpeechSegment.interrupted`（`stream_tts_speech.py:212`）：`_clause_cursor < len(clauses)`，
  只喂给 `on_segment` 回调，且没有 clause 的后端永远是 False。
- `Speech.clear() -> list[str]`：每个被清流的 `buffered()`（MockSpeech 是 outputs），
  实际只有一个消费者：`clear_speech` 回执里的 `len()`。
- `clear()` 之后 `Speech` 把流扔光（`_streams.clear()`、`_last_stream = None`），什么都不留。

## 3. 设计

### 3.1 原则

**只有流自己知道它有没有走到尽头。** 所以契约只加一个问题，由流在结束时回答：

```python
SpeechStream.interruption() -> SpeechInterruption | None
```

- 返回记录 = 「我没把话说完就被停掉了，这是我留下的东西」；
- 返回 `None` = 「我正常走到了尽头」——或不实现这个能力的实现（默认 `return None`，
  它的行为与今天一致：被掐时读作正常结束）。

不另设「是不是被打断」的布尔：`interruption() is not None` 就是那个答案，同时给出细节，一个概念。

### 3.2 记录：`SpeechInterruption`

```python
class SpeechInterruption(BaseModel):
    """一段话被打断时留下的痕迹：说到哪了，还剩什么没说。"""
    stream_id: str = ""
    played_seconds: float = 0.0        # 真写入设备的样本时长之和
    played_text: str = ""              # 真播出口的文本 (clause 对齐); "" = 这个实现给不出
    unplayed_text: str | None = None   # 还没出口的文本; None = 说不清 (不是"没有")
    at: float = 0.0                    # 被打断的墙钟时间
```

诚实约定沿用 `played_text()` / `unplayed()` 那套：`""` / `None` 是「给不出」，不是「没有」。
不设 `reason` 字段：谁掐的（clear / replace / barge-in / cancel）是掐的一方知道的，不是流知道的。

### 3.3 流怎么回答

`TTSSpeechStream`：

- `close()` 入口：如果 `_play_done_event` 还没 set，说明播放循环没走到尽头 → `self._interrupted = True`；
  **必须在 cancel `_playing_loop_task` 之前**置位，这样 `_play_loop` 的 finally 里 `_emit_segment`
  也能看到它。
- 自然结束路径：`_play_loop` 的 finally 先 set `_play_done_event`，之后 `__aexit__` 才调 `close()` →
  `_interrupted` 仍是 False → `interruption() is None`。
- `interruption()` 组记录：
  - `played_seconds = self._played_duration`（`_accumulate_sample` 一直在按真实样本累加，不依赖 clause）；
  - `played_text = self.played_text()`；
  - `unplayed_text`：**只在有 clause 对齐时算**——`clauses = batch.clauses()` 非空且
    `buffered().startswith(played_text)` 时取 `buffered()[len(played_text):]`，否则 `None`。
    不复用 `unplayed()` 的老实性漏洞（无对齐 = 要整个 buffered）。
- `SpeechSegment.interrupted` 改成同一个 `_interrupted` 标志（单一事实源），其余不变。

`MockSpeechStream`：`close_sync()` 时若 `output_done_event` 未 set → `_interrupted = True`；
`played_seconds = 0.0`、`played_text` 取 join(outputs)、`unplayed_text = None`（mock 说不清）。
`NullSpeechStream` 不覆写（永远 None）。

### 3.4 Speech 留下什么

```python
Speech.last_interruption() -> SpeechInterruption | None      # 默认 None
```

- `BaseTTSSpeech.clear()`：关流之后，每条被清的流取 `s.interruption()`，最后一个非 None 的记成
  `_last_interruption`（`clear()` 的返回值和 `clear_speech` 的回执不变）。
- `new_tts_stream()`（新的一句开口）把 `_last_interruption` 清掉 —— 被打断的是「上一句」，
  下一句开始后它不再是 speech 的最新事实。
- 状态行的读取时机是每帧（`get_context_messages` 是 hot/per-frame），所以这是一个**状态**，
  不是事件：不取出、不清空，靠「下一句开口」自然替换。

### 3.5 报告的形状

沿用 `stopped_message` / `speech_progress` 的裁字既有约定（`speech_tail`，按 token 切、切原串）：

- 新增 `speech_head(text, n=_TAIL_WORDS)`：`speech_tail` 的对称物，取头部 n 个 token。
- `stopped_message(samples, played_text="", unplayed_text=None)` 尾部追加一段，**只在
  unplayed_text 已知时出现**：

```
played 3.2s, 15 words, stopped at ...最后几个字; 8 words unsaid: 开头几个字…
```

没有 unsaid 的旧场景（cancel 路径拿不到对齐）字符串一字不变。
状态行另给 `interruption_message(record)`（没有 samples，秒数取 `record.played_seconds`）。

### 3.6 在哪里露出来

**(a) 命令的结果**——`say` / `__content__` / `SpeechChannel.say`：

```python
try:
    await chunks__.play(samples.append)
except asyncio.CancelledError:
    CommandUtil.reraise_stopped(stopped_message(samples, chunks__.played_text()))
record = chunks__.interruption()
if record is not None:
    CommandUtil.reraise_stopped(
        stopped_message(samples, record.played_text, record.unplayed_text)
    )
```

`CommandErrorCode.STOPPED`（301）是既有的「被中断但携带进度」档：notifiable、不触发 observe。
`say` 的 docstring 本来就写着 "On interruption raises a STOPPED error carrying progress"。

**(b) per-turn 的 `<speech>` 状态行**（`SpeechChannelModule._speech_state_line`）：
活着流为空、但 `speech.last_interruption()` 非 None 时，给一行：

```
speech: nothing speaking — last line cut: played 3.2s, 15 words, stopped at ...尾字; 8 words unsaid: 开头字…
```

有活流时一行不变。下一句开口后 `last_interruption` 已清，这行自然消失。

### 3.7 什么不变

- `say(replace=...)` 的默认值（仍是 False）——翻开是抽象站住之后的单独决定。
- `_SpeechProgress` 心跳、`speech_progress`、`_PROGRESS_BEAT`。
- `clear_speech` 的回执文案与 `Speech.clear() -> list[str]` 的签名（`ctml_shell._clear`、
  `_clear_speech_partial` 都还在用）。
- `clear_speech` / `replace` 的 prepare 阶段语义。
- `unplayed()` 的现有语义（状态行里的上界）。
- `say_partial` 的 `replace` 清场逻辑。

## 4. 契约 diff（精确）

```python
# ghoshell_moss/contracts/speech.py

__all__ += ["SpeechInterruption", "speech_head"]

def speech_head(text: str, n: int = _TAIL_WORDS) -> str:
    """取文本头部的前 n 个 token（speech_tail 的对称物），原样切片保留原文。"""

class SpeechInterruption(BaseModel):
    stream_id: str = ""
    played_seconds: float = 0.0
    played_text: str = ""
    unplayed_text: str | None = None
    at: float = 0.0

class SpeechStream(ABC):
    def interruption(self) -> SpeechInterruption | None:
        """被提前掐断时的痕迹；走到尽头（或本实现不报）返回 None。"""
        return None

class Speech(ABC):
    def last_interruption(self) -> SpeechInterruption | None:
        """最近一次被打断的说话留下的记录；没有就是 None。"""
        return None
```

`speech_module.py`：

```python
def stopped_message(samples, played_text: str = "", unplayed_text: str | None = None) -> str: ...
def interruption_message(record: SpeechInterruption) -> str: ...
```

## 5. 实现计划

1. `contracts/speech.py`：`speech_head`、`SpeechInterruption`、`SpeechStream.interruption` 默认、
   `Speech.last_interruption` 默认、`__all__`。
2. `core/speech/stream_tts_speech.py`：`_interrupted` 标志（`close()` 里在 cancel 之前判定）；
   `interruption()`；`BaseTTSSpeech._last_interruption` + `clear()` 收记录 + `new_tts_stream` 复位
   + `last_interruption()`；`_emit_segment` 的 `interrupted` 改用同一标志。
3. `core/speech/speech_module.py`：`stopped_message` 加 `unplayed_text`；`interruption_message`；
   `say` / `__content__` 在 `play()` 之后查 `interruption()`；`_speech_state_line` 的 cut 分支。
4. `channels/speech_channel.py`：`SpeechChannel.say` 同样在 `speak()` 之后查 `interruption()`。
5. `core/speech/mock.py`：`MockSpeechStream._interrupted` + `interruption()`；`MockSpeech.last_interruption()`。
6. 测试（按 tests/CLAUDE.md：只测契约行为）：
   - 用 `_ClauseTTSBatch` 的流：播到一半 `clear()` → `interruption()` 非 None，`played_text` /
     `unplayed_text` 正确；正常播完 → `None`。
   - `say` 命令：被 `clear()` 掐 → STOPPED(301)，消息带 `stopped at` 与 `unsaid`；正常 → `played`。
   - 状态行：clear 之后出现 cut 行；下一句开始后消失。
   - `speech_head`。
7. docstring：`say` 仍说 “on interruption raises STOPPED with progress”，补一句「被 replace/clear 掐断也算」。

## 6. 风险与留给 ego 的开放点

- **unplayed_text 的诚实**：只在 clause 对齐时填，否则 `None`。没有字幕能力的后端，报告里就
  只有秒数和 played 的尾字，没有 unsaid 的开头 —— 我们认为这比「报整个 buffered」诚实。
- **状态行要不要加 cut 行**：我们提议加（是状态、靠下一句自然清）；它和 STOPPED 的命令结果
  在下一帧里重复一次信息。不减的好处是：命令结果在 scope close / cancel 之类的路径里可能
  没有回到模型手里，状态行还在。
- **`last_interruption` 由 `new_tts_stream` 复位**，而不是「被状态行读一次就清」——
  `get_context_messages` 是 per-frame 的，读一次就清会变成猜触发次数。
- **`_play_done_event` 作为「播完了吗」的判据**：它和「文本是否全部播出」不是同一个断言
  （clause 缺席时无法比较），但它是流内部的物理事实（播放循环有没有跑完）。
- **`SpeechSegment.interrupted` 换语义**：从 `_clause_cursor < len(clauses)` 变成 `_interrupted`；
  无 clause 的后端从「永远 False」变成能报。
- **`replace` 变默认值**：等这套落地、观察过一轮真机再说。
