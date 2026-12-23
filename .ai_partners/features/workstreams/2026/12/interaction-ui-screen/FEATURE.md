---
title: Interaction Ui Screen
status: in-progress
priority: P2
created: 2026-12-23
updated: 2026-12-23
depends: []
milestone:
description: >-
  screen 的交互 UI —— 右下角输入/输出控制（模式选择 + 三态输入 + 打断），以及
  vision / camera / speech 的界面反馈。
---

# Interaction Ui Screen

## Motivation

屏幕是 ghost 和人的主交互面；今天（12-23）从零长出了 vision（截图）、camera
（浏览器摄像头小窗）、speech（屏幕自己的 TTS）三件能力。它们各自带了一套临时的按钮/提示，
缺一个统一的交互设计：谁在听、谁在说、怎么打断、模式怎么切。

这里的交互**只属于 screen**，不影响主路的 speech / listener channel。

## Design Index

- 屏幕本体：`nodes/screens/screen_manager/`（`index.html` + `src/ghoshell_screen_manager/`）
- 今天的实现 commits（bilibili 之外的 screen 部分）：`26d69921`、`917c76a5`、`ec4e00dc`、`27a186fe`

## Key Decisions

### 今天已做的（12-23，可回退的初版）

1. **vision**：`webview_screen.vision.screenshot` 走 getDisplayMedia 共享当前标签页 →
   截下整屏（含 iframe）→ `observe_image`；`vision.ask(kind=screen|camera)` 让 ghost
   主动申请授权（页面右上角弹出「ghost 想截屏 / 想用摄像头」的按钮）；截图时右上角闪
   1.6s 缩略图；授权后 hover 顶栏 vision 图标开抽屉列截图，点开大图。
2. **camera**：顶栏相机按钮 → getUserMedia 小窗（可拖、可收起、可关），只在本机页面。
3. **speech / mic**：右下角麦克风按钮，hover 浮动模式切换（按住 / 聆听 / 记录）。
   - `speech` 子通道：`say(text)` 用宿主 IoC 的 `TTS` 合成 WAV，WS 推给页面 Audio 队列播放。
   - mic：页面用 WebAudio 把麦克风降采样成 16k mono PCM16，WS 推给节点，节点用宿主
     IoC 的 `ASR` 开 `recognize()` 流；`clause` 逐句、`tail` 收尾。
   - 三种模式初版：`ptt`（按住说，松开发）、`free_auto`（自由聆听，VAD 分句即发）、
     `free_manual`（自由聆听，只记录，按发送）。free 模式有配套按钮（打断 / 发送）。

### 目标设计（thirdgerb 12-23 晚定，待做）

**两个按钮**：右下角一个交互大按钮 + 上面一个模式选择按钮（点开出现条状四选一，
但 ASR 输入（语音输入法）已弃用，实际三种 / 可留第四格做扩展）。

模式（点击模式选择切换）：

1. **自由聆听**：右下角大图标是（略大的）话筒。ghost 用 `screen.speech` 说话时它变成
   打断方框，点击打断 ghost；ASR 一有输入也打断（网页 speech 被掐）。
   自由聆听按 ASR 分句发送，且要进 clause topic 等，让对话页面能看到信息。
2. **push-to-talk**：ghost 说话时它变成打断图标。按住时旁边显示聆听中的 TTS（实时文字），
   松开就发送。
3. **静音输入**（打字）：旁边出现对话输入框，可直接打字输入。
4. **语音输入（asr 输入法）**：弃用 —— 不如用豆包输入法等系统输入法。

三种模式共同点：当你（ghost）说话时，点击大按钮就掐断网页的播音（页面 speech）；
下行 `screen.speech.say(chunks__, ???)` 是否双向打断，取决于是否用 WS 做了
stream player 套进这套逻辑。

**今天先保留的临时做法**（待这套设计落地后替换）：hover 缩小版模式切换（三个小按钮）；
没有统一大按钮/打断图标切换；自由聆听未接 clause topic；静音输入（打字）走的是旧的
`drawer` say 那一路。

## Exploration paths

- 12-23 白天：vision/ camera / speech / mic 都是「先用最直的路做出来」：
  getDisplayMedia 截屏（iframe 里的页面能截到）、WebAudio PCM16 → ASR、TTS batch →
  WAV → page Audio。
- 试过让页面用 Web Speech：决定改为复用宿主 IoC 的 TTS / ASR，页面只做播放与采集。
- 字幕「张冠李戴」是 B 站 player/v2 无 WBI 被风控降级（explorer 查出），与 screen 无关。

## Methods

- 页面 → 节点：同一个 WS。`speech_audio` 下行 WAV(base64)；`mic_start{ mode }` /
  `mic_audio{ data }` / `mic_stop` / `mic_send` 上行；`mic_partial` / `mic_final` /
  `mic_error` 下行。`_mic_loop` 里分句发送逻辑按 mode 走。
- 打断：`stopSpeech()` 清空页面 Audio 队列并暂停当前 `Audio` 对象。
- 节点侧 IoC：`matrix.container.get(TTS)` / `get(ASR)`（openbox providers 提供了）。

## Implementation Notes

- screen 节点重启会清掉手动开的窗口（adopted 会重新来）；通道 gated faces 需要重新
  `mount_child`（stage / vision / speech / windows）。
- 页面文件改动会被 `_watch_rev` 检测并在 1.5s 内广播 reload；Python 改动要重启节点。
- `_mic_loop` 曾在 `tail` 时把整段 accumulated text 又 say 一次，导致重复，已修
  （clause 已发则 tail 不兜底）。
- 需要重新设计时：真要做 clause topic 广播，看 `TopicClauseFeed` 的用法（clauses.py）。
