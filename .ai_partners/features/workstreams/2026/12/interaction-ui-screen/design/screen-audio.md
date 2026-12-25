# Screen audio playback — 设计草案（2026-12-25，moss）

> 下一项：screen 播放音频文件。thirdgerb 给的底线方案是 virtual child channel：
> stop / play / loop / load(file,title,desc) / export_list / load_list；发现逻辑不在 channel 上，
> 只在 instruction 里提示治理目录。下面是我的独立方案——多数对齐、几处做了取舍。
>
> 前提：**音频播放和 resources 解耦**。可以 bash 用 `moss audio` 生成一个文件，然后
> `audio.play(...)` 直接放；resources channel 只是未来发现文件的另一条路。

## 目标

- 屏幕能把一个音频文件放出来（页面是喇叭，和 speech 共用 WebAudio）。
- 像播放器：队列、下一首/上一首、单曲/列表循环、随机、导出/载入列表。
- 说话时播放音频要**压低语音**（duck），反过来不压音乐。
- 喇叭 mute 开关同时管住 speech 和音乐（mute = 整个屏幕安静）。
- 发现文件不靠 channel：instruction 点名几个"治理目录"，用 bash 看。

非目标：不做跨节点音频传输；不解析 ID3/封面；不做完整音乐库管理（那是 resources 的事）；
不做变速/淡入淡出参数化（先固定一个很短的 fade）。

## 界面

- 顶部 widget 加音符图标（`#nav-music`），点击/Hover 开抽屉：
  - 上半：现在播放（标题 + 进度条 + ⏸/▶ + ⏭）；空时有空态。
  - 下半：队列列表（当前高亮），每行标题、description（可空），点击可跳播，行尾 × 删除。
  - 抽屉底：repeat 模式（off/all/one）与 shuffle 开关（小按钮，人也能点）。
- 抽屉只显示数据；所有状态服务端为真相。
- 队列抽屉和 bell / notes 抽屉共用同一套 drawer 机制（新 kind `'audio'`）。

## Channel 面：`webview_screen.audio`（gated virtual child）

和 vision / draw / stage 一样的 gated child，用 `mount_child("audio")` 打开。

```
play(file, title="", description="")   # 播放一个文件：清当前曲目，立即播放；不改队列（或：队列里插入并跳转？见下）
queue(file, title="", description="")  # 把文件加到队列尾（不立即播；若 idle 则开始播）
stop()                                  # 停止当前播放（队列保留，cursor 回到当前位置或队首？见下）
next()                                  # 下一首（按 repeat/shuffle 规则）
loop(mode="")                           # off | all | one；空=读回
shuffle(on: bool | None = None)         # 开/关/读回
load_list(path)                         # 从 JSON 文件载入队列（替换）
export_list(path)                       # 把当前队列（含 title/desc/file/mode）写到 JSON
```

**不设 `status()` 命令**：状态是 named notice `audio` 的事（thirdgerb 17:18 指正）——
`playing: <title> (3/12) · loop all · shuffle off` / `paused (muted)` /
`idle (12 in queue)`，只在变化时随 facade delta 出现。命令面只留动作，不做读回。

取舍：

- **`play` vs `queue`**：`play(file)` 立即换曲（"我现在要说/放这个"）；`queue(file)` 加队尾。
  如果 `play` 也把曲目记进队列（放在 cursor 上），队列就同时是历史和待播：更接近播放器。
  我选：**队列就是播放器的列表**，`play` = 在 cursor 处插入并播；`queue` = 加到尾。
- **`stop()` 不清队列**：停止只是暂停播放位置归零；想清空就 `clear`（或 load 空列表）。
  （thirdgerb 原话是 stop；我加 `clear()` 是必要的小补充。）
- **`load(file, title, description)` 没做成 load 单曲**：`play` 已经是单曲入口；
  `load_list` / `export_list` 专门管列表。title/description 在 `play`/`queue` 上给。
- 文件名**只接受绝对路径或相对 screen 节点根的路由**（server 校验在白名单目录内）。
  不做 glob / 目录展开：发现归 bash。
- 状态走 named notice `audio`（例如 `playing: <title> (1/2) · loop all · shuffle off`
  或 `idle (2 in queue)`），模型不必读回也知道现在放什么。
- **命令合并**（thirdgerb 提的）：`loop` 与 `shuffle` 都是播放设置、无歧义 → 合成一个
  `settings(repeat="off|all|one", shuffle=None)`，省一条命令；其它保持独立
  （`play`/`queue`/`stop`/`next` 语义各不相同，合并反而歧义）。

## 数据与真相：服务端队列为源

服务端（ScreenModel）持有：

```python
audio_state = {
  "queue": [{"id", "file", "title", "description"}],  # 队列（有序）
  "cursor": 2,          # 正在播的 index（-1 = 空/未播）
  "repeat": "all",      # off | all | one
  "shuffle": False,
  "playing": True,
  "history": [ids...],  # 最近播过的（可选）
}
```

页面只是播放器：

- 服务端发 `{"type":"audio_play", "id", "url", "title", "description"}`；
  页面用 `<audio src=url>`（或 WebAudio decode）播；`ended` → 页面上报
  `{"type":"audio_ended", "id"}`；`error` 上报 `audio_error`。
- 服务端收到 ended 后按 repeat/shuffle 算下一首再发；`stop`/`play` 由服务端发
  `audio_stop` / 新的 `audio_play`。
- 队列/模式变化发 `{"type":"audio_state", ...}` 帧（抽屉与 notice 都从它来）。
- 页面刷新后 `snapshot` / `pull` 带回 audio_state，页面按 `playing` 从当前曲目重新开播。

**shuffle**：不重排显示队列，而是服务端在"下一首"时从未播集合里随机挑（维护一个
本轮已播 set，放完一轮清空）；队列显示顺序始终稳定，避免"看起来队列变了"。

## 文件服务

- surface 加 `add_audio(path) -> url`：同源 `/audio/<token>.<ext>`，token → 绝对路径；
  只允许白名单扩展名（mp3/wav/ogg/m4a/flac），只允许已登记路径（不是任意路径读盘）。
- 响应 `audio/*`，支持 Range（浏览器 `<audio>` seek 需要）；至少 `<audio>` 播放 OK。
- 大文件不读进内存：流式读。
- 页面 `<audio>` 跨源无问题（同源）；不走 iframe。

## 混音与 duck

- 页面**一个共享 AudioContext**：speech 和音乐各自一个 GainNode：
  - `speechGain`：默认 1.0；音乐播放时压到 ~0.25（duck）；音乐停/暂停回到 1.0。
  - `musicGain`：1.0（不用压）。
- 用 `<audio>` 时无法接 GainNode；所以音乐也走 WebAudio（`decodeAudioData` + BufferSource）
  或 `<audio>` + `MediaElementAudioSourceNode` 接 GainNode。后者省内存、天然流式。
  我选 **MediaElementAudioSourceNode**：`audio` 元素 + `createMediaElementSource` →
  `musicGain` → destination。注意：一个 element 一旦接 MediaElementSource 就不能再改回，
  换曲只换 `audio.src`。
- duck 只压 speech；speech 在说话时音乐不需要变小（他不要求）。
- mute（顶栏喇叭）：语音模块的 mute 状态同步到页面 → 页面停 speech **并暂停音乐**
  （记着状态，取消 mute 后可继续）；模型能通过 speech 的 mute notice 看到。
  服务器端 audio 仍在 playing 状态（只是页面静音）还是也暂停？我选：页面暂停并上报，
  服务端状态显示 `paused (muted)`；unmute 恢复。这样两边不漂移。

## 发现（不做在 channel 上）

instruction 里点明治理目录（不读、不索引）：

- `{screen node root}/runtime/audio/` —— 节点自己的运行期音频（`moss audio` 默认落点？待定）。
- 需要时再提 `.moss/assets/audio`（那是 resources 的地盘，不归这个 channel管）。

用法举例：

```
# bash / terminal: moss audio ... -> runtime/audio/xxx.wav
<screen.audio:play file="/abs/path/runtime/audio/xxx.wav" title="..."/>
<screen.audio:queue file="..." title="..."/>
<screen.audio:loop mode="all"/>
<screen.audio:export_list path="runtime/audio/playlist.json"/>
```

## 与 resources-audio worktree 的关系

worktree `.playground/wt-resources-audio` 已经做过一版 screen audio（依赖 ResourceRegistry
解析 locator + 自己一套 play/stop/list）。按这轮定调，**拆开**：
- resources 那一半（resources channel + openbox audio storage + manifests）保留；
- screen audio 这半边按本设计重做/改窄：去掉 registry 依赖，只认文件路径 + 队列/协议。

## 实现步骤（建议）

1. model.py：audio_state + 队列操作（纯状态，易测）。
2. channel.py：`audio` gated child 的命令（play/queue/stop/next/loop/shuffle/clear/load_list/export_list）+ named notice `audio`。
3. surface.py：`add_audio` + `/audio/<token>` + `audio_ended/audio_error` 处理 + snapshot/pull 带 audio_state。
4. 页面：audio.js（元素 + gain + duck + 状态）、music 图标与抽屉。
5. 测试：model 队列逻辑 / channel 命令面 / surface 路由与状态帧。
