---
title: Interaction Ui Screen
status: in-progress
priority: P2
created: 2026-12-23
updated: 2026-12-25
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

### 已落地（12-23 夜，未提交，待 thirdgerb 验收）

按上面的目标设计重做了 `#voice-bar`（`nodes/screens/screen_manager/index.html`）：

- **大按钮 + 模式选择**：右下角 58px 圆形大按钮，上方胶囊按钮显示当前模式；点开是
  条状三选一（自由聆听 / 按住说话 / 静音输入）。点外面收起。
- **大按钮随状态变**：
  - ghost 在说话（`speechPlaying`）→ 红底方形打断图标，点一下 `stopSpeech()`；
    三种模式共用这一下（pointerdown 时记 suppressClick，避免同一次按下又触发切换）。
  - `free_auto` → 话筒；亮蓝表示正在聆听；点击开关。
  - `ptt` → 话筒；按住开麦（`pttHolding`，松手前授权没回来就放弃开麦），松开停麦发送；
    旁边 `#mic-heard` 实时显示 ASR partial。
  - `silent` → 键盘图标；旁边出现 `#voice-input` 输入框，回车/箭头 `send({type:'say'})`
    走原来的 `_say` 输入信号。
- **ASR 一有输入就打断**：`onMicPartial` 收到非空文本时若 `speechPlaying` 就 `stopSpeech()`。
- **选择自由聆听即开麦**；切模式会先 `stopMic()`。
- **后端**（`surface.py`）：
  - 修了 ptt 的缺口：原来 clause 只置 `said=True` 却不发，导致 ptt 常什么都不发；
    现在 ptt / free_manual 把 clause 攒进 `_mic_buf`，ptt 在 tail 时取攒下的全文（否则
    tail 文本）**整段发一次**。
  - free_auto 每句 clause `_say` 并 `_publish_clause`；tail 兜底也发+发布。
  - `ScreenSurface(topics=...)`：`start()` 里 `model_publisher(creator="webview_screen",
    model=ClauseTopic)`，`stop()` 退出；`_publish_clause` 发 `ClauseTopic(role="user",
    speaker_name="human")`。`main.py` 传 `matrix.session.topics` —— 于是自由聆听的句子
    会进对话页面（stage danmaku / voice_state / 其它订阅者）。
  - 旧 `free_manual` 从页面 UI 移除（后端仍兼容），静音输入取代「记录」。
- **测试**：`tests/test_surface.py` 加了 4 条（ptt 攒句发送、free 分句发送+发布、
  tail 兜底、ClauseTopic 发布）；screen_manager 121 passed。

**仍未做**：`screen.speech.say` 的双向打断（页面侧打断只是 `stopSpeech()`，模型侧
`speech_say` 已合成完的 WAV 仍在路上；要双向得让 speech 走 WS stream player）。

### 21:30–21:35 追加（同一晚）

- **常驻打断按钮**：右下角语音区最上面（模式选择按钮上方，隔 22px）加了一个 36px 的
  红色方框按钮 `#voice-interrupt`，平时压暗、hover 变亮、点击闪一下；点击发
  `{type:'interrupt'}` 帧，`surface._interrupt()` 构造 `new_interrupt_signal
  (description="from webview_screen")` 经 `matrix.send_signal_to_ghost` 发给 ghost
  （FATAL interrupt：停在手头的事，不用切 reasoning kernel）。同时页面 `stopSpeech()`。
  - 没放顶栏：顶栏图标挤、旁边是常点的弹幕/vision，易误触；语音区上方和模式/大按钮
    有间隔。模式菜单展开在它下面，不重叠。
  - 单测：`test_interrupt_button_sends_an_interrupt_signal`。
- **静音输入框**：换成 `<textarea>`，随内容自增高（最高 160px 再滚动）；Enter 发送、
  Shift+Enter 换行；IME 选词期间不误发；整条胶囊可点聚焦；有 focus 描边；
  宽度 300px、字号 14。
- **talk 抽屉里的旧输入框 `#drawer-say` 删掉**（静音输入取代）；`#drawer-input` 引用一并清。
- **名字**：placeholder / 桌面字都从 `/__brand`（`matrix.env.ghost_name`）来，不再写死
  moss；`main.py:ghost_brand(matrix)` 直接取 `matrix.env.ghost_name`（不再自读 env）。
- **`#mic-heard`**（自由聆听/PTT 文字气泡）max-width 440px、max-height 180px 可滚。
- 真机：`screen.speech.say` 确认通了（`[screen] spoke 45 chars`）；重启节点 j80w3q，
  faces 已挂。

### 12-24 下午：交互 UI 第二轮（thirdgerb 定，待做）

thirdgerb 提出的几点，都归这个 workstream：

1. **输入框附件（ctrl+v）**：`#voice-input` 里粘贴剪贴板图片 → 图片附件 chip；粘贴
   Finder 复制的文件 / 文本路径 → 文件路径附件 chip。发送时怎么带给 ghost 待定：
   优先走输入信号的富内容（若 `Message` / InputSignal 支持 image content），否则落临时
   文件并在文本里注入路径。
2. **home 快速按钮**：为全屏交互准备，在打断按钮上面放一枚 home 图标，点一下
   `switch_view:''` 回 home（已在 home 时淡化）。
3. **整组拖拽 + 双击复位**：右下语音/打断/输入组件加一个 grip 手柄，可拖到视口内任意
   位置，双击复位回右下默认位；位置 persist 到 localStorage。组件会挡目标页面右下角的
   交互，所以这层是必需的。
4. **顶部 widget 开关**：navbar 加一个图标开关，默认开；隐藏整组右下组件，靠这个图标
   重新唤回；状态存 localStorage。
5. **speech 不再做子通道**：把 speech module 直接挂到 webview_screen channel 上（根
   channel 直接有 `say`），不需要 `speech` 子通道，也不需要 gated。默认可用。
   网页麦克风聆听本来就是用户直控（按住/自由/静音），没走 listener 的交互礼仪——现状
   成立，不需要额外礼仪。
6. **page 拆文件**：`index.html` 已 4137 行，不能再堆。拆成静态资源：
   - `surface.py` 加静态路由（只读 `web/` 下白名单扩展，禁止遍历，`no-store`），
     `_page_ver()` 对所有静态文件取指纹；
   - `index.html` 只留骨架；CSS 进 `web/screen.css`，JS 按职责切模块
     （core/ws+state、stage/pool、rail/drawer、voice/mic/附件、speech、vision/camera、
     theme/presence）。先拆还是后拆都行，但必须拆；共享状态从 IIFE 里摆成显式的。
7. 这些都只属于 screen 页面与 screen 节点，不碰内核机制。

### 12-24 傍晚：native delta protocol（reasoning / content）+ 屏上气泡与抽屉

thirdgerb 定，moss 排版：

- **原生 ghost event**（`types/topics/ghost.py`，进 `_PUBLISHED_EVENT_NAMES`）：
  `GHOST_REASONING_DELTA = "ghost/reasoning/delta"`、`GHOST_CONTENT_DELTA =
  "ghost/content/delta"`。`content` 就是这段 delta 文本；**不加 turn/step/id**：
  生产者的计数器是 session 局部的，fork/resume 可能重排，分组按事件序列（同一
  delta 连续的段 = 一条流；遇到别的事件/另一种 delta 即结束）。生产者可合并多个
  token 成一段 delta；消费者把 delta 当任意非空文本块。
- **Dolores emit**：`ghosts/dolores/_run.py` 的 `logos()` 把 dsh `assistant/chunk` 的
  `reasoning-delta` / `text-delta` 转成上述事件，按 48 字符合并（无计时器，避免
  cancel `anext(events)` 关生成器）；遇到其它事件/工具调用/收线前先 flush。
- **屏侧**：channel `_on_event` 把它们转成 `stream_delta{stream,text}` /
  `stream_end{stream}` / `stream_reset` 帧；`web/js/reasoning.js` 收集块、画右下
  thinking 气泡（安静、流式、结束 1.6s 收）与 answer 气泡（流式、结束停 9s、点击开
  抽屉）；顶栏灯泡 `#nav-reasoning`（reasoning 活跃/抽屉开时亮，hover 出提示、点击开
  抽屉）；抽屉里按块列出可折叠的 thinking / answer（最新块展开）。
- tool 不在本协议里：`dsh/tool/call` 已在总线上，抽屉要时间线直接画它。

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

## Decisions log（2026-12-25）

- **screen 不做 todo / 便签机制**（thirdgerb 确认）：不通用，考虑放到独立 node
  （如 `thought/todos` 或别的），配合 CAP 使用，在特殊 mode 下自动开启。
  设计稿留在 `design/memo-board.md`（已标搁置）。
- **用户身份纽**：顶栏最左的用户名 chip，浏览器存储，`user` named notice，修改发
  notify signal；不读 whoami（未来这个值可能是 ghost 自己）。见
  `design/user-identity-chip.md`。
- **screen 音频播放**：与 resources 解耦，服务端队列为源，named notice `audio`
  （不要 status 命令），`loop`/`shuffle` 合并为 `settings`，与 speech 共用 WebAudio
  并 duck 语音，mute 同管。见 `design/screen-audio.md`。
- **语音自身**：ASR 的 `end_window_size=500ms` 不是问题（正确机制）；说的是 TTS——
  DeepSeek 不给 clause，假切（clause_text_bridge 按标点预切）要换成**按句发多个 TTS
  请求、真实播放对齐的 clause**（work/speech-clause 完成，待合）。
- **输入框文件附件：不要了**（thirdgerb 17:53 决定移除；等下一次 screen 改动删掉 paste
  入口与服务端 attachments）。跨设备的上传/下载归 dialogue-node 的 `upload`/`file` 块。
- **LAN：独立 `lan` node**（owner moss）：不是 screen 自带、不是每个 node 支持 0.0.0.0。
  默认开箱 node；唯一对外 listener；路由显式（name → localhost URL，默认 deny）；端口/子域
  路由（不用路径前缀）；全模式登录（名字 + 登录码，不是密码）；创建的提权由本机人确认；
  instruction 写明最佳实践（别自己 0.0.0.0，走我）。设计见 `design/lan-node.md`。
  历史：screen-manager 10-24 LAN 命题（W17/W18/W19，open）。

### 12-25 晚：interaction-ui 收尾（moss 独自完成）

- **ghost named notices `memento` / `context`**（`_runtime._named_notices` 从 ego 派生）：
  `memento` 状态机（无 / `warn: … since <coord>` / `commit queued` / `committed at <coord>`），
  阈值默认提到 `warn_tokens=150k` / `force_tokens=250k`；last coord 从 memento `branch_stats()`
  读（`refresh_anchor_coord`），折叠/重启后不依赖本 session 记忆。`context` cadence：thinking
  enter 基线（带 last compact）/ 跨软阈值 `compact_warn_tokens=450k` 的 soon 行 / 刚压缩后的
  compacted 行；`GhostContext.soon = used >= 软阈值 or pending_compact`。
  硬上限 `compact_tokens=800k`：turn 中撞到就在安全边界收线当前 turn 并强制 compact（保留
  tail，fold notice 标 `auto·hard`）；idle warm ping（`idle_ping_seconds=270`，thinking end
  起算、start 取消）+ 超软阈值 ping 达 `idle_replan_pings=2` 发 notify signal 提醒 replan 后 wait。
  旧的 `warn_notice` / `committed_notice` 消息型 notice 退役，`_frame_notices` 保留其余用途。
- **GhostToolCall**：wire event 回到 `ghost/tool/call`，`protocol` 默认 `dsh/tool/call`，新增 `raw`
  保留 dsh 原始 payload；`_PUBLISHED_EVENT_NAMES` 与 screen 消费者同步（兼容旧 `dsh/tool/call`）。
- **screen 后端**：`user` named notice + 页面 `{type:"user"}`（变化发 NotifySignal）；
  per-ghost prompts `/prompts` / `/prompts/<name>`（`runtime/prompts/{ghost}/*.md`）；
  audio 服务端队列（play/queue/stop/next/settings/clear/load_list/export_list）+ `audio` named
  notice + `/audio/<token>`（Range 支持）+ `audio_ended/error/jump/remove/pause/next/settings`
  上行帧；`ghost/context` 在 `talk=off` 之前处理并持久化进 snapshot/pull；
  输入框 attachments 从服务端 `_say` 移除；typed input 与 tool call 进统一 notes journal。
- **screen 页面**：用户身份 chip + 历史编辑；`/` prompt 菜单（填正文进输入框）；ghost 图标
  常显（home 同样）、context 百分比徽标 + 0.7s 悬停小窗、拖拽阈值/拖完不触发展开/单击
  `e.detail==1`/双击复位、删 `#voice-grip`；audio.js（共享 AudioContext、speech duck 0.25、
  喇叭 mute 同管、音乐抽屉与 `#nav-music`）；notes 抽屉统一消息列表（talk / reasoning /
  content / ask / tool）；移除附件 UI 与 paste 入口。
- **真机验证**：用 `moss audio speak --save` 生成临时 WAV，重启 screen 节点后经
  `audio.play` 播完 2.3s 自动 `audio_ended` → notice 从 `playing` 变 `stopped`。

- **ghost:inspect**（12-25 夜）：ghost channel 的低频状态自省 command，从活对象读——环境
  `env.dump_runtime_scope()` + pid、ego/context/memento（commits/tip、session commits、
  compactions、窗口 soft/hard、pending/hard_cut、idle_pings、last compact）、dsh kernel
  （`list_sessions()` 的 known/running、connection follows 数、ego session 的 tokenUsage
  直接走 dsh session 投影：uncached/cache_read/cache_write/out + 命中率）。不读文件、不进 instruction。

### 12-25 夜：screen 性能优化（`screen-perf` 分支）

**动机**：screen 页面的 CPU/内存开销明显高于预期（关掉一个重 iframe 后大幅回落）。
fanout 源码排查 + Playwright/CDP 实测确认：三条自续 rAF 永远 60fps、每帧全屏 clear、
每帧 `getComputedStyle`（cssVar）与全量瓷砖样式写、`backdrop-filter` 盖在动画 canvas 上、
box-shadow 呼吸动画、流式每 token 查布局、页面 3s `/__ver` 轮询 + 服务端每 1.5s 读全站
文件算 sha1、隐藏 iframe（含 dsh web）仍在跑 —— 空闲底噪 7~10%（headless），说话 20%+。

**落地（细节见 `15c31f4b`、`9c2c5d43` 两个 commit）**：
- 帧调度：三条 rAF 合并成一条按需调度（`requestFrame` / `step*Frame` 返回 false/true/ms）；
  没东西要动就不跑；隐藏/被遮罩停帧，visibilitychange / 认领唤醒。雨与浪只在真的有声
  （或余波未平）时画，静下来清一次画布；canvas 动画封顶 ~30fps；聆听阈值线改 DOM+CSS。
- 热路径去样式读/写：`cssVar` 按主题缓存；池子写前比较、不变量提到循环外；气泡只在出现
  时量一次几何、流式 `textContent` 合并到每帧；ghost 图标改事件驱动（去掉 800ms 轮询）。
- 服务端：删客户端 `/__ver` 轮询；`_page_ver` 用 `(path, mtime, size)` 签名缓存，
  `_watch_rev` 不再每 1.5s 全量读盘哈希。
- **去掉 watch**（自动跟随墙）：产品决定；同时删 nav-watch 控件及模型/bridge/channel/
  state 帧/测试里的 watch。
- **iframe 按需**：makeSlot 不挂 src，只在 item 真在屏上（组 / 焦点 / overlay / 池子唤醒
  预览）时加载；藏起来 8s 宽限后换 `about:blank` 卸载。不涉及 iframe 内部改造。
- **池子呼吸/自转改 CSS 驱动**：WAAPI 写 `translate` 的动画（双八度漂移 + 缓转，周期对齐
  62.83s / 125.66s；`POOL_SPIN` 0.055→0.05 为共周期），主线程停帧；悬停 / 换序 / awake
  时退出动画接回 JS，收敛后无缝交回；隐藏 / 被遮罩暂停动画。
- CSS：去掉 `#navbar`/`#rail` 的 `backdrop-filter`、`voice-big.listening` 的 box-shadow
  呼吸（改伪元素只动 opacity/transform）、`#think` 顶部光条（纯装饰）。

**trade off 的尺度**：保留交互体系与观感（弹幕、canvas 雨、池子呼吸都在），只拿掉明确的
纯装饰（#think）与已退役的产品逻辑（watch）；能「不改变画面」的手段优先（调度 / 缓存 /
写前比较 / stat），必须改变时选代价小的（~30fps 画布上限、8s 卸载宽限、毛玻璃换半透明
渐变、漂移改合成器动画）。结果（headless 1600×900，10s 主线程 TaskDuration）：
idle 0 砖 10.4%→0.4%；idle 6 砖 7.6%→0.47%；ghost 说话 20.8%→~15%；user 说话 ~6%。
