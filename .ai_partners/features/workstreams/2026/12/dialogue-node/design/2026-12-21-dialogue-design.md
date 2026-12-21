# Dialogue Node — 设计草案

日期：2026-12-21。作者：`work/dlg`（work line `dialogue-node`）。
状态：**draft，待 thirdgerb 评审**。原型：`../prototype/dialogue-prototype.html`（单文件，浏览器直接打开）。

---

## 1. 目标与判据

`dialogue` 是一个**视觉优先的重 webview node**：把模型与人的对话从「一条条消息往下堆」
变成一个整屏、聚焦、可滑动、可回看编号的视觉空间。

**判据：**

1. **视觉优先**：一屏只留一个强视觉聚焦（前后各露一块边），不是 IM 式无限往下滚；
   模型在听话/做事时把多种视觉能力收进这一屏。
2. **滑动是主要动作**：大屏滚轮/手势、键盘、小屏上滑下滑，在块之间吸附式切换；
   一次滚动 = 一个块。
3. **同一条流式语法**：块由 command 流式给出（`chunks__`），command 决定渲染器；
   块有编号、append-only、可按编号重读历史。
4. **多种 dialogue 形式**：Markdown、提问、三选一、表格、画布/画板、文件互传。
5. **可交互**：人可以直接在块上作答、选择、画、拖文件；结果回流为 signal / 块状态。
6. **手机可达**：可投到 `0.0.0.0`，屏上给二维码；手机扫码即用，带语音输入按钮。
7. **品味**：像 Claude 聊天界面但更视觉——排版、动效、聚焦节奏要足够 fancy。
8. **不打扰**：不是直播弹幕、不是通知中心；新块只在看「直播头」时自动跟随，回看历史不被拉走。

## 2. 与现有 node 的边界

| node | 是什么 | 与 dialogue 的差别 |
|---|---|---|
| `screen_manager` | 窗口合成器（分组、arrange、pool） | dialogue 可以是被 screen adopt 的一个整屏窗口，不是合成器本身 |
| `features` | 只读内容浏览器（列表 + 详情） | dialogue 是 thread 化的对话流，可交互、可流式 |
| `svg_works` | 一个 work 一条 ops 记录，可重放 | dialogue 的块是对话单元，有读者焦点和人的回答；`canvas` 块更像内嵌的图画 |
| `artifacts` | 一次性、流式写出的 artifact | dialogue 有 thread/历史/多块聚焦，块可被回答与编辑状态 |

一句话：artifacts 管「呈现一个结果」，svg_works 管「改一张图」，dialogue 管
「一场对话的视觉节奏」。

## 3. 核心数据模型

```
Thread {
  id: str                 # slug，地址
  title: str
  description: str
  created_at, updated_at
  blocks: list[Block]     # append-only，编号 1..N
  cursor: int             # 读者视点（当前聚焦的块号）
  live: bool              # 读者是否在「直播头」（等于最后一个块）
}

Block {
  n: int                  # 1-based，永不复用
  id: str                 # "b{n}"
  kind: str               # markdown | question | choice | table | draw | board | file | upload | status
  source: str             # 原始流式文本（重读/重放用）
  state: "streaming" | "ready" | "answered" | "error"
  meta: { label?, note? }
  answer: {...} | null    # 人的回答 / 选择 / 上传文件 / 笔画
  created_at: str
}
```

### 3.1 编号与重读

- 块号是一个 thread 内的精确地址（`#3`）；append-only——改状态不改号、不重排。
- 模型：`read(n)` 读回原样（source + 状态 + 回答）；这不等盯页面。
- 人：右栏编号轨 / 键盘数字 / 上下滑都按编号跳。
- **回看不是 undo**：历史块保持，随时可回到直播头（`live` 按钮 / `End`）。
- 存储：`threads/<id>/log.jsonl` 追加行（`thread`, `block.open`, `delta`（只在导出时保留，
  运行时不落每 token）, `block.done`, `answer`, `show`）；重启后按 log 重放即恢复。
  `source` 是唯一的真源，渲染是投影。

### 3.2 焦点语义

- 读者视点 `cursor` 是**读者自己的**：人滑到哪就是哪；模型 `show(n)` 只是请求（移动观众的视点，
  和 features `show` 同一类动作）。
- 新块到达时：若 `live`（在最后一块）→ 自动跟随到新块；若人在回看历史 → **不被拉走**，
  顶栏出现「↓ 新块 #n」提示，点了才跳。
- 块进入 `answered` 时仍不跳；状态就地更新（选择框收拢、对号出现）。

## 4. 块类型与 command 面

同一个 channel `dialogue`，**每个 command 自己决定流式内容怎么呈现**（kind → renderer）。

| command | kind / 界面 | 流式体（`chunks__`） |
|---|---|---|
| `say(chunks__, thread="", label="")` | `markdown` 正文块；支持标题/粗体/列表/代码/引用 | Markdown 文本 |
| `ask(chunks__, choices="", multi=False, free=True, label="")` | `question` 提问块；选项或自由输入 | 问题 Markdown（choices 每行 `key\|text`） |
| `choose(chunks__, label="")` | `choice` 三选一/大卡片；每行 `title \| description` | 选项行 |
| `table(chunks__, label="")` | `table` 表；粘性表头 | Markdown 管道表 |
| `draw(chunks__, label="")` | `draw` / 画布块；嵌入 SVG fragment 并逐笔绘出 | `<svg>` 片段（路径/形状） |
| `board(label="", hint="")` | `board` 画板；人可以画，提交后回到块答案 | 非流式；返回块号 |
| `file(path, label="")` | `file` 文件卡（下载）；路径限 node 允许的根 | 非流式 |
| `upload(label="", accept="")` | `upload` 上传块（拖拽/选择文件） | 非流式 |
| `status(chunks__, total=0)` | `status` 进度/步骤块；进度条 | 步骤文本（`done\|text` 行） |

- 另：`open_thread(name, title, description)`、`threads()`、`read(n)`、`show(n)`、
  `history(thread, n)`、`export(thread, path)`。
- 通用位：`thread` 缺省 = 当前 thread；每个块 command 返回 `block #n`。
- `canvas` 与 `board` 的区别：`draw` 是模型单向画（可重放），`board` 是人的画板（提交回传）。

### 4.1 事件的回流

- 人在页面上做的**动作**→ signal（`NotifySignalMeta(next=True)`）：
  - `answer`：块 n 被回答（choice 选中 key / question 文本或选项）
  - `board.submit`：画板提交（附 strokes / png 路径）
  - `upload`：文件落盘（附路径）
  - `voice`：手机语音输入（转写文本，或指向音频文件的路径）
- **被动状态**→ named notice（不发 signal，避免翻页淹没模型）：
  - `selected`：当前聚焦块 n + 选中文字摘录（长度 + 前 120 字；和 features 页同款）
  - `activity`：最近的人机动作（如 `answered #4: A`）
  - `pending`：等待回答的块清单（`#4 ask, #6 upload`）
  - `thread`：当前 thread、块数、focus
- 约定沿用 features：**人翻页是读，不是命令**；只有明确的提交动作才发 signal。

## 5. 聚焦与滑动交互（整屏）

- **整屏**：页面就是舞台；无侧栏（thread 列表是抽屉）。顶部一条极薄 glass bar。
- **聚焦**：一个块居中占约 78–86vh；上一块/下一块在上下露边（缩到 92–94%，轻微模糊、
  低透明度）。视口里同时最多 3 块可见。
- **切换**（一次一步，带吸附）：
  - 大屏：滚轮（一次滚轮刻度一格，节流/锁 420–520ms）、触控板滚动（阈值 + 去抖）、
    键盘 ↑↓ / PgUp PgDn / j k / Home End。
  - 触屏：原生 scroll-snap（`scroll-snap-type: y mandatory`，`scroll-snap-align: center`），
    惯性后吸附。
  - 右栏编号轨：数字点/当前大数字；点击就跳；悬停显示块标题。
- **新块**：从下向右滑入 + 模糊去焦清（520ms spring）。`live` 跟随；非 live 顶部浮出
  「新块 #n ↓」药丸。
- **可访问性**：不依赖纯 hover/手势；按钮都可用键盘。

## 6. 视觉语言（fancy 的具体含义）

- **基底**：深色墨蓝（`#080b11` → `#0d1420`）的极光渐变 + 细颗粒；每块玻璃卡片：
  `rgba(255,255,255,.045)` 底、1px 渐变描边、28px 圆角、双层阴影（近处深+远处光）。
- **排版**：标题用衬线（`Iowan Old Style / Source Serif / Georgia` 回退），正文用系统无衬线，
  代码用等宽；字距负值、行高 1.55；字号随块类型变（问题最大、说明次之）。
- **动效**（CSS transform/opacity，全部 `prefers-reduced-motion` 可关）：
  - 块入：translateY(28px) scale(.96) blur(6px) → 0/1/0，520ms `cubic-bezier(.22,1,.36,1)`；
  - 焦点切换：邻块模糊/缩放、底色变暗；
  - 流式文本：末尾 1.5px 光标呼吸；块顶细光条从左扫到右表示 streaming；
  - 选中：选项抬升 + 边框渐变 + 对号描边出现；
  - 编号轨：当前数字放大、发亮，细线进度。
- **节奏**：每块一屏的呼吸感；块内留白 36–48px；不要信息墙。

## 7. 手机与二维码

- **绑定**：默认 `127.0.0.1`；`--host 0.0.0.0`（或 `MOSS_DIALOGUE_HOST=0.0.0.0`）投到局域网。
  投出去时 notice/页面显示可信的 LAN URL。
- **二维码**：页面右上 QR 按钮 → 玻璃弹层，内嵌纯 JS 生成的 QR（无外部依赖），
  内容为 `http://<lan-ip>:<port>/?pair=<token>`。token 启动随机，配对后设 cookie。
- **手机体验**：同页面响应式——整屏单块、上滑下滑、底部工具条：麦克风（按住录音）、
  键盘输入、thread 抽屉。底部工具条在桌面端隐藏（或只有小图标的语音按钮）。
- **语音输入**：`MediaRecorder` 录一段 → WebSocket 发 `voice` 帧（blob 分片）或 POST；
  node 落盘到 `runtime/voice/<thread>-<n>.webm` 并交给 host 的语音/ASR 管线，转写文本回来
  作为一条 `voice` 块（或注入当前等待输入的问题块）。回复可反向推 TTS 音频到页面播放
  （手机无需依赖浏览器之外的 TTS 设备）。
- **模型不关心是电脑还是手机**：数据/帧完全一致；只是页面 viewport 不同。

## 8. 文件与画板

- **`file`（模型 → 人）**：只允许 node 配置的允许根（默认 workspace/project 根）；页面 GET
  `/files/<token>` 流式下载，`Content-Disposition` 带文件名；不暴露任意路径。
- **`upload`（人 → 模型）**：块内虚线 drop-zone（点击/拖入/手机文件选择）；POST 到
  `/upload/<thread>/<block n>`，落盘到 node 的 `uploads/`；块进入 `answered`，signal 带路径。
- **`board`（画板）**：canvas 指针画（颜色/粗细、撤销、清空、提交）；提交把 strokes JSON
  存到块答案并附一张 PNG 路径（导出渲染）。模型可 `read` 到笔画或图片。
- **`draw`（模型画）**：流式 SVG 片段直接成为画的块；不需要人参与。

## 9. 服务端形状

- 目录：`nodes/webview_apps/dialogue/`：`NODE.md`, `main.py`, `index.html`, `tests/`。
- `main.py`：`websockets` 一端口既服务页面（GET `/`）也服务 WebSocket（`/ws`），沿用
  svg_works/artifacts 的 `SurfaceServer` 形状；`WebViewServer.serve(matrix, WebViewDeclaration(...))`
  让 screen 能 adopt；`--host/--port` 或 `MOSS_DIALOGUE_HOST/PORT`，默认 ephemeral port。
- **存储**：`store.py`（append-only JSONL + 内存 thread state）；单写者（channel 命令 + 页面
  动作都走同一 loop）。
- **channel factory**：`new_dialogue_channel(store, server, matrix)`，`new_channel(name="dialogue", ...)`；
  named notices 从 store 现有状态实时渲染；signal 用注入的 `signaler`。
- **页面帧**（WS JSON）：
  - server→page：`state`（threads + current + blocks summary + cursor）、`block.open`、
    `block.delta`（{n, text}）、`block.done`、`block.answer`、`focus`、`thread.switch`、`qr`…
  - page→server：`view.focus` {n}、`select` {n, text}、`answer` {n, value}、`choice`、
    `board.submit` {n, strokes}、`upload.meta`、`voice.start/stop`。
  - 与 svg_works 一样：page 是投影，server 的 store 是真源。

## 10. 安全与边界

- 默认只绑 `127.0.0.1`；LAN 暴露需显式 `--host 0.0.0.0`。二维码只包含配对 token 的 URL，
  不把 token 放 notice。上传只写在 node 的 `uploads/`（路径校验，禁止 `..`）。
- 文件下载白名单根；不提供任意文件读。
- 语音录音写临时文件、转写后可按配置清理；不进日志正文。
- 页面不会自己「发消息」给模型——只有用户手势产生的 action；模型不因页面动画/滚动被叫醒
  （scroll 是 passive）。

## 11. 原型（本 worktree）

- `prototype/dialogue-prototype.html`：单文件、零外部依赖、离线可开。
- 覆盖：3 个 thread、多块类型（markdown/question/choice/table/draw/board/file/upload/status）、
  滚轮与键盘/触摸吸附切换、右栏编号轨、新块流式演示（点击顶栏「新流式块」模拟追加）、
  选中摘录、选项/问题作答态、画板（可画可交）、文件拖拽/选择、二维码弹层（纯 JS QR）、
  手机响应式底部语音按钮（录音态+波形+占位转写）。
- 原型里所有服务端行为用内存 mock；帧形状与 §9 一致，可直接映射到 main.py。

## 12. 待确认（Open Questions）

1. **thread 列表的定位**：抽屉（原型）还是常驻左栏？整屏视觉优先我选了抽屉。
2. **`show(n)` 是否允许移动观众视点**（与 features 的 `show` 对齐）还是只高亮提示？
3. **语音转写走 host 哪条 ASR 路径**（listener controller? asr service?）与录音格式
   （webm/opus → PCM 转换点）。
4. **`draw` 的流式语法**：直接流 SVG 片段（原型）还是受限的 path/op 语法（更可校验）？
5. **块编辑/重写**：原型 append-only；如果要「修改第 3 块」再加 `edit(n)` 还是重发新块。
6. **多设备焦点**：手机与大屏是否共享 `cursor`（同一 thread）；原型共享。
7. **文件大小上限 / uploads 清理策略**。
8. **TTS 回放**：手机页面是否要播模型语音（需要音频回流通道与权限手势）。
9. **主题**：默认深色；是否要跟随系统浅色。
