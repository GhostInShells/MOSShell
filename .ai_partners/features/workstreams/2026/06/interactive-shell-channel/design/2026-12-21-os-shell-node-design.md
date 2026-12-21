# os/shell — 持久 PTY 会话，做成 OS control 下的 webview node（设计 v2）

> 状态：设计稿 v2 — 2026-12-21 self-review 后修订，待 thirdgerb / ego 对齐。work `os-shell-node / design`。
> 先行者：`.ai_partners/features/workstreams/2026/06/interactive-shell-channel/FEATURE.md`
> （2026-10-17 定稿的 KD1–KD7、数据模型、协议接口与命令面）。本稿在它之上补 thirdgerb 12-21
> 的新要求并按 self-review 收口（发现与改动见文末 §14）。
> **两者重叠，建议合并，见 §13 Q0**：把本稿并回 `interactive-shell-channel`，退役 `os-shell-node`。

## 0. 一句话

把 `src/ghoshell_moss/channels/shell_channel.py` 的 pexpect 持久 shell 收进 OS control
能力域，做成 `nodes/os/shell`（一个 webview node）：一个 node 管多条按名字寻址的 PTY
会话；每开一条先过人审批（唯一的人机边界），开后人类只做视觉监控 + 暂停 / 急停；模型与
人**共用一条终端流**——模型输入与人**普通输入**都是共写（进账、可读），**只有 secret 输入**
永不进模型上下文、磁盘日志与 signal；pause 是本地前台进程组的真冻结（SIGSTOP），人类
pause 模型撤销不了；感知只在**等待输入 / 等 secret / 退出 / 审批决定**时发 signal，平时只报
未读数，读时拉取，历史可导出。

## 1. 现状与沿用

| 层 | 现在 | 处置 |
|---|---|---|
| `core/terminal/pexpect_session.py` | PexpectSession：单个 bash、`expect(prompt)` 消费式读、segment 编号、`read_output` | 保留为底座；按 KD4 升级成 **reader 线程 + append-only raw buffer + 绝对 raw offset**，`expect` 降级成流上的观察者；按本稿补增量 UTF-8 解码、secret 脱敏关口、有界内存窗口与落盘 spool |
| `channels/shell_channel.py` | 100 行的 alpha 薄适配（sendline / read_output / sendcontrol / close + context_messages），未接入任何 mode / manifest，也没有调用方 | **不删除**（KD1），作为感知面状态机的底座演进；`new_shell_channel` 保持可用但默认不挂载 |
| `.ai_partners/.../2026/06/interactive-shell-channel` | 设计已定稿（KD1–KD7 + 数据模型 + 命令面），实装排队中 | **本稿的直接前身**；建议把本稿并回它（§13 Q0） |
| `nodes/os/terminal` | 一次性进程的“卡片”产品（`accept`/`deny`/`ask`、thread、rule） | 兄弟 node，复用其 node 形状（ephemeral port / `url` notice / `WebViewServer` / 单操作面遮罩 / store→webview 镜像）与 signal/notice 纪律；**不复用 store、不做同一件事** |
| `nodes/os/file_editor` | 共享编辑工作副本，`export` 是唯一落盘点 | 兄弟 node，复用「卡片 + 审批 + 人机共视」的产品姿态 |

2026-06 版本被推翻的三个问题（沿用 KD4）：`expect` 即读即消费（后台长任务不可见、
内核缓冲反压、REPL/TUI 永远等不到 prompt）、单 session、channel 当最终产品。

## 2. 与 terminal 的边界

| | terminal（已有） | shell（本 node） |
|---|---|---|
| 单位 | 一次性进程（`exec` 一个命令） | 持久 PTY 会话（环境跨命令存活） |
| 审批 | 每条命令一张卡（可 thread auto / rule 免批） | **只在 `open` 一次**；开后没有逐条审批、没有 rule / global trust |
| 文件系统边界 | cwd 必须落在 project_home 之内 | **不设 cwd 根约束**（ssh / 系统目录是正当需求）；边界是审批卡上可见可改的 command/cwd/env/startup，默认 cwd = project_home |
| 能力面 | 无状态、可枚举 | 太强（ssh → 任意交互程序）；默认不挂载，只在显式 `moss nodes run nodes/os/shell` 后出现在 mesh |
| 感知 | 完成/拒绝/规则生效 as signal | 只在**等待输入 / 等 secret / 退出 / 审批决定**时 signal；平时未读计数 + 拉取 |
| 产品形状 | 卡片流 | 多会话终端 + 输入/输出分栏 + 人类接管 |

- 两个 node 各自独立进程、独立 store，不共享代码；signal 文本各自带 `[terminal]` / `[shell]` 前缀，
  notice 与 named notice 名字也不重叠。
- **模型使用指引**（写进 shell channel 的 instruction）：要一次性命令 → 用 terminal；要环境
  存活、交互程序（REPL / ssh / sudo）、后台进程持续可观察 → 用 shell。shell 不是 terminal 的替代。

不重叠：terminal 管**进程**，shell 管**持久交互会话**（与 `moss-os-control` FEATURE.md
的命名表一致：`nodes/os/shell`，由 `interactive-shell-channel` 承载）。

## 3. 分层与命名

```
core/terminal/pexpect_session.py        PTY 运行时（零 MOSS 依赖）：spawn / reader 线程 /
                                         append-only buffer / 绝对 offset / 增量 UTF-8 与 ANSI /
                                         脱敏关口 / 交互点观察 / 进程组信号（SIGSTOP/SIGCONT）
        ↓
channels/shell_channel.py               感知面状态机 + 数据模型 + 协议接口（Approver / Observer /
                                         AuditSink / OutputProfile / Redactor）；可脱离 node 用于测试 / MCP
        ↓
nodes/os/shell/                         webview node：审批卡、会话列表、终端渲染、输入台账/输入框、
                                         secret 输入、Matrix 接线、WebViewServer 声明
```

- node 名：**`shell`**（`nodes/os/shell`，`category: os`，`singleton: true`）。沿用
  `moss-os-control` 命名表，不叫 pty / terminal。
- channel 名：`shell`（`matrix.mesh.shell`）。一个 channel，平表多会话，动词吃 `name`；
  **不**把会话做成 virtual children（KD3）。
- node 不持有任何会话真相；真相只在 channel 状态机里（KD1）。

## 4. 会话模型与状态

### 4.1 一条指令开一条会话

`open(name, command, cwd="", env="", startup="", profile="shell", secrets="", inherit_env=False)`

1. channel 建 `SessionSpec`，状态 `pending_approval`，在 surface 上出一张**审批卡**：
   - 可见、**人类可现场编辑**：command、cwd、env、startup、profile、inherit_env；
   - `secrets`：模型只能给 `SecretSpec{name, expect}`（文本形式 `name=expect`，一行一条）；
     **模型不得给 secret 值**——带值的调用直接拒绝。卡片上每个 secret 只有一个
     `type=password` 的输入框，人填值。人也**可以**在卡上新增 secret binding。
   - `name` 不可改（它已是模型侧地址）。
2. `approve` **不是 channel command**——模型不能自批。审批只从 node 面经 `Approver`
   协议进来（channel 挂一个 pending future，surface 用人类决定 resolve，形状同 terminal 的
   `store.waiter`）；channel 状态机记录决定。
3. accept → `starting` → prompt 就绪 `ready`；启动失败（spawn 错、立即退出）→ `failed` 并回
   **failed signal**；deny → 会话删除，回一条 deny signal（带人的备注，若有）。
4. accept 后回一条 signal，携带**脱敏后的最终 spec** 和一个 `edited: bool`（人类是否改过
   command/cwd/env/startup/secrets）。
5. 默认 `cwd` = `matrix.project_home`；人类可在卡上改到任何路径（table §2）。

**环境变量边界。** 子进程**不继承** node 进程的全部 env：默认只传最小白名单（`PATH`、`HOME`、
`USER`、`SHELL`、`TERM`、`LANG`、`LC_*`、`TMPDIR`），避免模型 `open bash` → `env` 读到
ghost 进程里的 API key / token。要继承其余 env 时在审批卡上勾 `inherit_env`；要加变量在
`env`（`KEY=VALUE`，一行一条）里写——两项都显示在卡上，由人类确认。

### 4.2 寻址与状态

- 会话按 `name` 寻址；一个 node 内唯一（含已退出 tombstone）。合法名：`[A-Za-z0-9_-]{1,32}`
  （同时作 notice key `session_<name>` 与磁盘目录名，先校验，防路径/notice 注入）。
- **生命周期状态**（单值）：
  `pending_approval | starting | ready | running | waiting | waiting_secret | exited | failed | closed`
  - `ready`：在 prompt 上、空闲；
  - `running`：有来源为 model 的 exchange 在途（没有显式 `expect`）；
  - `waiting`：armed 了一个显式 `wait` / `expect`；
  - `waiting_secret`：遇到未绑定的密码提示，等人类填 secret；
  - `exited`：进程自然退出（带 exit_code，0 或非 0）；`failed`：启动失败；
  - `closed`：被 `close` / `kill` / `stop_all` 结束；保留为灰色 tombstone，仍可 `export`。
- **正交标志**（不塞进 state）：`paused_by: None | "model" | "human"`、
  `input_owner: "model" | "human"`。这样「暂停时正在 running / waiting」不丢信息。
- 会话与 node 同生命周期：node 停 = 全灭；v1 不做跨重启 reattach（KD3）。
- **上限**：侧栏 5–10 条是可见目标（多了滚动），**不是硬上限**；但每 node 设配置上限
  （默认 16 条，含 pending 与 tombstone），防止进程/内存失控。满时 `open` 返回错误提示先
  `close`；超限回收最老的已结束 tombstone。单 session 的内存输出窗口有界（§5.1），
  完整 raw 落盘 spool。

### 4.3 界面上的会话列表

- 左侧栏：会话列表（每条：name、state 灯、未读条数、input_owner、paused / waiting / waiting_secret
  标记），**5~10 条可见**；点一条 → 主区展示它的流（焦点切换）。
- 主区的焦点是**人类的点击**；模型可用 `focus(name)` 把页面指到某条会话（同 features 的
  `show`）。不靠消息通道来回。
- 新会话（审批卡）以卡片形式出现在列表顶/主区；accept 后落进列表。

## 5. 输入 / 输出：两条独立的账

### 5.1 唯一真相与投影

- 每个 session 一个 **reader 线程**持续读 PTY master（不因没人读而反压内核缓冲）。
- 数据管线（**唯一真相是 raw 输出**，但先过脱敏关口）：
  `bytes → 增量 UTF-8 解码 → (secret 匹配器，见 §5.4) → Redactor → append-only raw buffer`
  - Redactor 是**唯一出口关口**：已知 secret 值在任何写入 buffer / audit / 落盘 / 模型投影
    之前被替换成 `***`（跨 chunk 边界的 partial match 要在 carry 里保全）。
  - raw buffer 逻辑上 append-only、有**绝对 raw offset**（字符下标）；内存只保留最近窗口
    （默认 2 MiB / 可配），更早的持续 spool 到 `runtime/sessions/<name>/raw.log`（已脱敏）。
    淘汰后 offset < window_start 的读取返回 folded 标记（提示 `export` / 读 raw.log）。
  - ANSI 清洗是**增量**状态机（转义序列可跨 chunk 切开）；清洗后的干净行流给模型面。
- **两套坐标，不混用**：
  - 人类面（WS）用 **raw offset**（raw 文本的下标），可断线续传（`after=offset`）。
  - 模型面用**干净行号**：clean line cursor 是模型上次 `read` 推进到的行；`peek` 不推进；
    unread = 模型 cursor 之后的新干净行数。exchange 的 `output_span` 记 raw [start, end)。
- 输入**单独记为 exchange**（`Exchange{id, session, source, input, output_span, wait, state}`），
  不进 raw buffer 的文本语义里；人类面把输入行画成独立的一栏（§5.2）。
- `OutputProfile`（`parse(chunk)->events` + `render_model(events,state)`）可插拔：
  `shell` 默认（自有 spawn 的 bash/zsh 用注入的 EOP marker 作 prompt；其余按正则）；`ssh` 有
  自己的 prompt 正则与 secret prompt 正则；`claude code` 以后可以有自己的 profile（KD5）。

### 5.2 界面上的输入/输出拆分

主区上下两块：

- **输出流**：终端原始输出（已脱敏），按行渲染。
- **输入区**（独立区域，不和输出混排）：本会话的输入记录每条一行——`谁`（model / human /
  secret）、时间、文本（secret 显示 `***`）、是否在等回应、输出范围。当前正在等回应的
  一条高亮。下面常驻一个人类输入框 + 一个 masked secret 输入框。

### 5.3 三类输入：共写 vs secret（self-review 修正的核心边界）

PTY 会回显人类敲的东西——所以「人类普通输入不进模型上下文」在 raw 流设计下**做不到也不该
承诺**。把输入分三类，规则写死：

| 输入 | 进 exchange/audit | PTY 回显入 raw | 模型 read/peek 可见 | signal | 说明 |
|---|---|---|---|---|---|
| **model 输入**（`send`） | 是（脱敏后） | 是 | 是 | settle 时一条 | 正常操作 |
| **human 普通输入**（输入框） | 是，`source=human` | 是（这就是共享终端） | 是 | **否** | 共写：人替模型敲命令、参数，模型能从流里看到；UI 用 source 高亮 |
| **secret 输入**（secret 框 / SecretSpec 注入） | 只记事实 `secret.injected name`，**无值** | 有回显也被 Redactor 抹成 `***` | 否（只见 `***` 或事实） | **否** | 唯一「永不进模型上下文 / 日志 / signal」的内容 |

- **接管（handover）**：`input_owner` 是互斥锁，防止模型和人同时往 PTY 写字节。
  - 默认 `model`；`hand_over(name)` 由模型让出、或人类在页面点「接管」→ `human`：
    模型 `send` / `key` 被拒（"human owns the input; use `take_back(name)`"），输入框高亮。
  - 人点「交回」或模型 `take_back(name)` → `model`。`take_back` 在输入框有未提交草稿时拒绝，
    避免把人写了一半的命令抢走。
  - 状态变化只走 named notice（`input_owner: human|model`），不额外发 signal。
  - 人普通输入产生 `source=human` 的 exchange，但**不发 settle signal**（人就在屏幕前）。
- **想不让模型看见的内容走 secret 框**——这是唯一的隐私通道；UI 在两个输入框上把这点说清。
- 暂停时两类输入都锁（§6）。

### 5.4 secret（密码等）

- `SecretSpec{name, expect}` 的**值**只来自人类，只在 channel 进程内存里，**活到会话结束**
  （ssh / sudo 可能反复要），会话关闭即丢弃。不进 `SessionSpec` / `SessionInfo` / snapshot /
  notice / signal / audit / raw.log / 导出 / 任何落盘文件。
- 注入：reader 在流上增量匹配每个 secret 的 `expect`（可跨 chunk）；命中时把值写进 PTY
  stdin（相当于一次输入）。审计只记 `secret.injected{name}`；输入台账显示 `***`。
  模型侧最多在会话 named notice 看到 `secret: <name> already injected` 这一事实（无值）。
- **未绑定的密码提示**（sudo、ssh 二次认证）：`OutputProfile` 用 secret-prompt 正则识别
  常见密码提示（`password:` / `Password:` / `[sudo] password for` / `passphrase`）。
  命中且没有 binding → 状态 `waiting_secret`，named notice 标出；模型收到一条
  `[shell] session <name> needs a secret (password prompt) — human input required`（不含提示原文
  里的敏感段，截断 tail）；人在 masked secret 框里输入 → channel 注入，并可选「存为此会话
  的 binding」以便再次出现时自动注入。**此时提示文本不算等待输入的 model 交互点**（KD4）。
  已绑定自动注入的密码提示**不是交互点**：不发 signal、不改 waiting。
- Redactor 覆盖：raw buffer、raw.log、audit.jsonl、模型 `peek`/`read`/signal 文本、named
  notice 预览、`selected` 摘录、export 文件、WS snapshot。**已知 secret 值在任何写入点之前
  统一抹除**；实现上在 reader ingestion 关口做（跨 chunk carry），下游各面自然安全。
- 人（或模型）回显里出现 secret 以外的东西照常；模型自己 `send` 的文本也过同一 Redactor
  再落盘（防模型从别处抄到 secret）。

### 5.5 选中感知（selected）

- 页面上人选中输出流里的某段文本 →（`selectionchange`，~350ms 去抖）→ WS
  `user.action{action:"selection", session, text}`（text 截断 2000 字、过 Redactor）→ channel 记下。
- `selected` named notice 暴露指针：`session — selected text (N chars): <前 120 字>`（换行压成
  空格）；换会话 / 清空选择 / 选区为空时清掉。**不**为每次选择发 signal。
- 形状对齐 `nodes/system/features` 的 `selected` named notice（`<name> / <file> — …` +
  `selected text (N chars): …`）。

## 6. 安全：默认不挂起、审批、暂停、急停

- **默认不是可用的 channel**：`shell_channel` 不进任何 mode / manifest 默认通道；node 只在
  `moss nodes run nodes/os/shell` 被显式拉起后才在 `matrix.mesh.shell` 出现。
- **唯一人机边界是 `open` 的审批卡**（KD2）：model 发起、人类 accept/edit/deny；审批不能从
  channel 侧自批；`approve` 只是 node surface → channel 的 `Approver` 调用。审批卡上的
  command/cwd/env/startup/inherit_env/secrets 都可改可看。
- **人类控制面绕过模型命令队列**：surface 的所有动作（approval、human input、secret input、
  pause/resume、hand_over/take_back、interrupt、kill、kill_all、focus、selection）直接调
  channel 方法，不走 CTML 也不等模型当前命令流；即使模型正在流式写一段 CTML，急停也能按下去。
- **Web 面边界**（沿用 terminal / file_editor 规矩）：只绑 `127.0.0.1`；单一操作窗口
  （`mask`：最新连上的一扇拿走操作面，其余只读遮罩）；重连 snapshot 不含任何 secret 值、
  不含未提交的密码框内容、审批 pending 只含脱敏 spec；secret 输入从 DOM 提交后立即清空值。
- **暂停 `pause(name)`**（模型或人）：
  - **真冻结本地会话的前台进程组**：`tcgetpgrp(master_fd)` 取前台 pgrp → `SIGSTOP`
    （不是只锁输入——否则「暂停」对正在跑的破坏性命令是谎话）；`resume` 发 `SIGCONT`。
    读取线程停在 master 上不丢数据，已在 buffer 里的照常可见。
  - 双边输入都拒（`send`/`key` 回执即失败并说明；界面输入框锁定 + 暂停横幅）；状态单独记
    `paused_by`。
  - **人类 pause 模型撤销不了**：模型 `resume` 只能撤销 `paused_by == "model"`；人发起或人
    加的任何 pause 只有人能解。这防止模型把人类按下的暂停又按回去。
  - pause 时 pending 的 exchange 计时器不再到期（记剩余时间，resume 续）；已有等待标成
    暂停态（notice 可见），不因超时冒 signal。
  - **ssh 等的例外写清**：SIGSTOP 只冻结本地 ssh 客户端，远端进程可能继续跑；要停远端得
    `interrupt` / `kill`（断连）。页面横幅提示「本地已冻结（远端可能继续）」。
- **急停**（人类面，始终可用、不需审批、不等模型、**paused 状态也可用**）：
  - `interrupt` 按钮 = 对前台进程组发 SIGINT（若 paused 先 SIGCONT 再发，等价 Ctrl-C）；
  - `kill` 按钮 = 立刻杀进程组（SIGKILL，paused 也能杀）；`close` = 优雅收尾
    （SIGHUP + 宽限后 SIGKILL）并标 `closed`；
  - 页眉「全部急停」= 模型侧 `stop_all` 的人类等价；
  - 模型侧有同样的 `interrupt(name)` / `kill(name)` / `close(name)` / `stop_all()` 命令，
    用于正常收尾；人类的按钮永远是最高优先级。
- **审计与落盘**：
  - 落点 `${node runtime}/sessions/<name>/`：`audit.jsonl`（审批决定、状态迁移、输入（source +
    文本，过 Redactor；secret 只记 `secret.injected{name}`，无值）、退出）+ `raw.log`
    （脱敏 raw 输出，spool）。
  - 每次输入 / 输出 / 状态迁移 / 审批决定都有记录（输出以 raw.log 为记录，不重复写进
    audit）；文件权限 600，runtime 目录不入 git。
  - **secret 值永不落盘**（KD6），任何文件 / WS / 模型面都不出现。
  - `export(name)` 默认写到 node 自己的 `runtime/exports/<name>-<ts>.txt`；可给 `path` 但必须
    解析在 exports 目录内（拒绝目录逃逸）。导出文本经 Redactor，只含文本记录，无 secret。
  - **导出格式**：v1 单格式——可读的纯文本/Markdown 转录（按 exchange 分段：source、输入、
    输出范围、输出文本，附 raw 尾）；结构化回放（JSONL）留到以后（见 §13 Q7）。

## 7. 感知：signal / notice / 拉取

### 7.1 notice（冷热分离）

- channel 主 named notice `shell`：唯一计数行，如
  `sessions: 3 | pending_approval: 1 | running: 1 | ready: 0 | waiting: 1 | waiting_secret: 0 | paused: 0 | exited: 0`。
- `url` named notice（ephemeral port）。
- 每条会话一个 named notice `session_<name>`：
  `state: waiting | unread: 42 lines | input: model | paused: human | <最后一行预览 / 等待原因>`
  （预览过 ANSI 清洗、截 120 字、过 Redactor）。
- `selected` named notice（§5.5）。
- 不设 `watch/unwatch`（v1 每个会话都有 named notice；会话多了再考虑分级）。
- **不用 `context_messages` 塞 live tail**（KD7：hot 面会被会话数放大成噪音）。

### 7.2 signal（只在交互点，一次一发）

**发 signal 的全部情形**：

1. **`open` 的审批决定**：accepted（脱敏最终 spec + `edited` 标志）/ denied（带备注）。
2. **model 输入的 exchange settle**：隐式 prompt 回归或显式 `expect` 命中 → **一条**
   `[shell] session <name> waiting for input — exchange #<id> settled (<N> lines unread)\n<清洗后的 prompt 尾>`。
   与「等待输入」信号合并成同一条；**同一次等待只发一次**（waiting epoch：新输入或新 wait
   开启下一个 epoch；prompt 重绘不重复发）。
3. **显式 `wait` / `expect`**：命中或超时 → 一条；`timeout` 到期只报一次 timed_out。
4. **exchange timeout**（仅当调用方给了 `timeout>0`）：一条 timed_out；之后 prompt 回来
   再走 settle。
5. **`waiting_secret`**：未绑定密码提示 → 一条「需要人类输入 secret」。
6. **进程退出 / 失败**：exit code（非零升级一档）；人类发起的 kill 也报一条（说明
   closed by human），方便模型知道会话没了。
7. **启动失败**（spawn 错 / 立即死）→ failed signal。
8. 可选 `level`（同 terminal）：`background` / `info` / `warning`；默认 `info`（claim turn），
   非零退出升一档。

**不发 signal**（只更新 named notice / state）：普通输出与未读数变化、人类普通输入及其完成
（`source=human`）、secret 注入与 secret 输入、`hand_over`/`take_back`、`pause`/`resume`、
`focus`、`selected` 变化、`waiting` 态本身（等待是结果，不是事件）。

**等待输入的判定**（Q4 的答案）：

- 主路径是 `OutputProfile` 的 prompt 匹配：
  - 自己 spawn 的 bash/zsh：注入带 EOP marker 的 PS1（`PexpectSession` 已有
    `__MOSS_EOP__` 机制），可靠；
  - `ssh` profile：末行 prompt 正则（`user@host:path$/# ` 一类）+ secret prompt 正则；
  - `profile="shell"` 对未知 shell 用常见 PS1 正则。
- **v1 默认不做 idle 秒数回退**——静默的长任务（`sleep`、编译）会被误判成「等待输入」，
  给模型发一条假 signal 的代价高于漏报。没有 prompt 可匹配的交互程序用显式 `wait(expect=…)`
  / `send(expect=…)`。预留 `idle_wait_seconds=0` 配置（默认关）。
- `send` 的 `timeout` 默认 **0 = 不超时**：命令跑多久都行，prompt 回归时一条 settle signal；
  想要中途检查点就自己 `wait(timeout=…)`。这修掉了「默认 5 秒 → 几乎每条长命令都超时再
  等一次 prompt」的双重噪声。
- 密码提示已绑定 secret 时不是交互点（自动注入，无 signal）；未绑定时走 `waiting_secret`（§5.4）。

### 7.3 拉取

- `read(name, exchange=0, offset=0, limit=0)` — 不带 exchange：从模型 clean-line cursor 之后拉
  输出（**推进 cursor**，清 unread）；带 exchange：读该 exchange 的完整输出（不动 cursor）。
  大段返回 tail -200 + folded 提示（旧约定）。cursor 落后到窗口外 → folded 头 + 提示 export。
- `peek(name, lines=20)` — 当前终端画面的**非消费**视图（上次 read 之后的最新尾部 / 当前
  画面），不推进 cursor。新会话 / 看现状用。
- `export(name, path="")` — 把会话历史（raw + exchanges，**secret 已脱敏**）写成可读文本文件，
  返回路径；模型当普通文件读。历史不堆在上下文里。
- `sessions()` — 列表（名字、状态、未读、input_owner、paused_by、exit code）。
- settle signal **不推进 cursor**、不带大段输出：它只说“到了 prompt / 有 N 行未读 / 为什么”，
  模型要内容就 `read`。这就是「平时只提示未读数、读时拉取」。

## 8. 接口草案（channel）

```python
# 会话生命周期
open(name, command, cwd="", env="", startup="", profile="shell", secrets="", inherit_env=False)
    -> "pending approval"（回执）；审批只在人类 node 面
sessions()                                   -> 每会话一行（state / unread / input_owner / paused_by / exit）
focus(name)                                  -> 把人类页面指到该会话
close(name)                                  -> 优雅结束（SIGHUP，宽限后 SIGKILL）
kill(name)                                   -> 立刻杀进程组（SIGKILL）
stop_all()                                   -> 结束全部会话（人类页眉按钮的等价）
interrupt(name)                              -> SIGINT（paused 时先 SIGCONT）
pause(name) / resume(name)                   -> 冻结/恢复本地前台进程组 + 双边输入锁
                                                 （resume 只能撤自己起的 pause）
hand_over(name) / take_back(name)            -> 输入权交给人类 / 收回模型（草稿未提交时拒绝）

# 输入输出
send(name, text, expect="", timeout=0, level="info") -> 回执 + exchange id（非阻塞）
key(name, char)                              -> 发单个控制字符 / 按键（Ctrl-C 用 interrupt）
wait(name, expect, timeout=60, level="info") -> 纯等待（不输入）；命中/超时回 signal
peek(name, lines=20)                         -> 当前画面，非消费
read(name, exchange=0, offset=0, limit=0)    -> 拉输出（推进 cursor 或读 exchange）
export(name, path="")                        -> 历史落文件（脱敏），返回路径
```

**数据模型（摘要）**：

```python
SessionState = pending_approval | starting | ready | running | waiting | waiting_secret |
               exited | failed | closed
Session.flags: paused_by: None|"model"|"human"; input_owner: "model"|"human"

SessionSpec{name, command, cwd, env, startup, profile, inherit_env,
            secrets: list[SecretSpec{name, expect}]}         # 永无 secret 值
Exchange{id, session, source: model|human|system, input, output_span(raw start,end),
         wait: WaitSpec|None, state: sent|waiting|completed|timed_out|interrupted|exited,
         created_at, settled_at}
```

**signal（NotifySignalMeta）**：见 §7.2；文本统一 `[shell] session <name> …`。

**named notices**：`shell`（计数）、`url`、`session_<name>`、`selected`。

**WebView 帧（WS，供前端）**：

- downlink：`snapshot`（sessions + 当前焦点 + 各会话最近 raw 窗口；**无 secret**）、
  `session.state`、`session.output{offset, raw}`、`session.input{exchange, source, text|"***", state}`、
  `approval.pending{id, sanitized_spec}`、`paused{paused_by}`、`waiting_secret{session}`、
  `selected`（回显）、`mask`（同 terminal 的单窗认领）。
- uplink：`user.action` → `approve{accept|deny|edit}`、`human.input{session, text}`、
  `secret.input{session, secret_name, value, remember}`、`hand_over` / `take_back`、
  `pause` / `resume`、`interrupt`、`kill`、`kill_all`、`selection{session,text}`、`focus`。

## 9. 零依赖单文件前端

- 一个 `index.html`：vanilla JS + WebSocket，无外部脚本 / 无 CDN；CSP 只允许自身内联；
  与 terminal / features 页面同风格。整页由本地 `127.0.0.1` 服务，WS 与 HTTP 同端口。
- 布局：左栏会话列表（5~10 可见）+ 主区输出流（`pre` 流式） + 下方输入台账 + 输入框
  （普通 + masked secret） + 审批卡 + 页眉控制（pause/resume、接管/交回、interrupt、kill、
  全部急停）。单操作窗口遮罩同 terminal。
- 终端渲染 v1：**行流渲染器**
  - 用 `TextDecoder(stream:true)` 增量处理 UTF-8；ANSI 清洗状态机增量处理（同后端语义，
    SGR 基础色映射 span，其余丢弃）；处理 `\r`（进度条覆写当前行）与 `\b`；
  - 检测 alternate-screen（`ESC[?1049h`）→ 顶部显示提示条「全屏程序：v1 以行流显示」，
    不假装能画 TUI；
  - **不做完整 VT100**（vim / claude code / htop 显示成流，不是屏幕）。v2 可选 vendor
    xterm.js（或最小 VT parser），**后端 WS 协议（raw offset + 增量）不变**，换渲染器
    不动 channel。
  - 重连：按 `snapshot` + raw offset 续传；窗口被淘汰时 snapshot 直接给当前窗口。
- 审批卡：field 可编辑 + secret 输入框（`type=password`，提交后清空 DOM 值）；pending 期间
  人可改 command/cwd/env/startup/inherit_env/加 secret。
- secret 输入框：`type=password`，提交后清值、不写入 DOM、不进入任何回显；输入区台账只画
  `***`。
- 选中：`selectionchange` 350ms 去抖，取 `.toString().slice(0,2000)` 上行；会话切换/清空时
  发空选区。
- 页面自刷新：同 terminal—— `/__ver` 内容哈希轮询（或直接重连 WS 拿 snapshot）。

## 10. 产品线延伸：SSH 到另一台机器

- 同一套 node：`open(name="prod", command="ssh user@host", secrets="password=password:")`
  → 审批卡填 user/host/password（人在 secret 框里填值，可改 command）→ 命中 `password:`
  自动注入 → 远端 shell。也可以不预先 binding：ssh 的 `password:` 命中未绑定 secret prompt →
  `waiting_secret` → 人在页面填 → 注入。
- 之后：模型 `send` 远端命令、`wait` 长任务、`peek` 看输出、人类视觉监控 + 急停。
  （注意：pause 只冻结本地 ssh 客户端，远端进程继续。）
- 再往后：通过 SSH 在另一台电脑 / 手机上跑 `moss` 把自己装过去——本 node 是这条产品线
  的通道；v1 只要求 ssh 会话能正常工作。

## 11. 验收场景

1. **bash 持久会话**：`open("dev", "bash")` → 人类 accept → `send("cd /tmp")` →
   `send("pwd")` 输出 `/tmp`（环境存活）；`export` 落文件可读。
2. **ssh + password**：审批卡填密；命中 `password:` 注入；secret 值不出现在模型上下文 /
   notice / signal / audit.jsonl / raw.log / export / WS snapshot 里（逐处检查）。
3. **未绑定密码提示**：`sudo …` 类提示 → `waiting_secret` → 页面 masked 输入 → 注入生效；
   模型只收到一条「需要人类 secret」且看不到值。
4. **人类普通输入（共写）**：`hand_over` → 界面高亮 → 人敲命令 → 生效；exchange
   `source=human`、输出流可见、无 signal；模型 `send` 被拒；输入框有草稿时 `take_back` 被拒，
   清空后 `take_back` 成功继续 `send`。
5. **长任务 / signal 纪律**：`send("sleep 30 && echo done")` 立刻回执；途中无 signal；prompt
   回归只发**一条** waiting signal（带 unread 行数、不带大段输出）；`read` 后 unread=0；
   `send` 默认不超时；静默长任务不会触发假 waiting signal。
6. **选中**：人在输出里选中一段 → `selected` named notice 出现（长度+摘录，过 Redactor）→
   模型读到；无 signal；换会话清掉。
7. **暂停 / 急停**：`pause` 后进程真的停在 T 状态（CPU 不再跑）、模型 `send` 被拒、界面输入
   锁；模型 `resume` 解不了人类 pause，人 resume 后继续；paused 下 interrupt / kill 仍生效；
   kill 后回 signal。
8. **环境边界**：默认 `open("bash","bash")` 里 `env` 不含 node 进程的 API key 等；审批卡勾
   `inherit_env` 后才有；`env` 参数可见可改。
9. **默认未挂载**：不运行 `moss nodes run nodes/os/shell` 时 mesh 上无 `shell` channel；
   与 terminal 并跑时各自 signal 带各自前缀、互不串。
10. **缓冲有界**：长输出会话内存窗口不超上限，raw.log 完整（脱敏），cursor 落后窗口时
    `read` 返回 folded 提示；第 17 个 `open` 被拒（默认上限 16）。

## 12. v1 范围 / 不做

- 做：单 node 多会话（上限可配）；bash/zsh + 显式 expect/profile；最小 env 白名单 + 审批卡
  改 spec；审批 + secret 注入（含未绑定密码提示）+ 脱敏 + 审计；人类共写 / hand_over /
  pause（SIGSTOP）/ 急停；selected；拉取 / 未读 / 导出；ssh 场景。
- 不做：逐条命令审批（那是 terminal）、rule / global trust、跨重启 reattach、virtual
  children、VT100 全屏仿真与 xterm.js（v2）、分布式会话、模型与人类同时打字（互斥 handover）、
  自动 spawn（无审批）、默认继承 node env、idle 判定回退（默认关，配置预留）、
  watch/unwatch 分级、JSONL 导出、pause 冻结远端 ssh 进程。

## 13. 决策记录：原 Open Questions 的答案

0. **workstream 重叠 — 合并**：把本稿并入 `2026/06/interactive-shell-channel`（它本来就是
   `nodes/os/shell` 的 owner，`moss-os-control` 命名表引用它，状态 in-progress / P1）；
   在其 FEATURE.md 里追加 12-21 修订的 KD8+ 与本设计稿，并按其 `absorbed` 惯例退役
   `os-shell-node`（删文档 + 吸收方记 lineage）。新 workstream 不再单开。**执行合并需要
   写旧 workstream 所在树，越出本设计工作区写边界，留给 ego 执行。**
1. **命名**：node `nodes/os/shell`（`name: shell`），channel `shell`，CTML 动词 `<shell:open …/>`；
   不叫 `pty` / `term`。与 moss-os-control 命名表一致。
2. **pause 语义**：真冻结 —— 锁双边输入 + 对本地 PTY 前台进程组 `SIGSTOP`（`tcgetpgrp` 取
   前台组）；`paused_by` 记录发起方，**模型不能解人类的 pause**；ssh 远端不随本地冻结，
   UI 明示。见 §6。
3. **接管形态**：显式互斥 `input_owner`（hand_over / take_back），输入框常驻但按所有权
   启用；普通人类输入是**共写**（进流、进账、可被模型读，无 signal），**只有 secret 输入
   永不进模型上下文/日志/signal**。见 §5.3 / §5.4。
4. **等待输入判定**：profile prompt 匹配为主（自有 bash/zsh 注入 EOP marker；ssh 与通用
   shell 正则；密码提示走 secret 逻辑或 `waiting_secret`）；v1 默认**不做** idle 回退
   （配置预留、默认关）；其他交互程序用显式 `expect`/`wait`；`send` 默认 `timeout=0`。
5. **前端渲染**：v1 行流渲染器（增量 UTF-8 / ANSI、`\r` 覆写、alt-screen 提示条），
   **不 vendor xterm.js**；WS 协议按 raw offset 设计，v2 换 xterm/VT 渲染器不改后端。
6. **审计**：普通输入（模型与人类共写）内容入 exchange + audit（过 Redactor）；secret 只记
   `secret.injected{name}` 事实、无值；输出以脱敏 `raw.log` 为记录（不重复写 audit）；
   落盘文件 600、runtime 不入 git。
7. **导出格式**：v1 单格式，可读文本/Markdown 转录（按 exchange 分段，附 raw）；JSONL
   结构化回放留到需要时再加（不阻塞 v1）。
8. **会话上限**：5–10 是侧栏可见 UX 目标（多则滚动），硬上限默认 16（含 pending / tombstone，
   可配）；超限拒绝 `open` 并提示先 close；另设单 session 内存窗口上限（2 MiB，可配）。
9. **命名表统一**：合并后自然统一——`moss-os-control` 的 `interactive-shell-channel` 指向
   继续有效，node/channel 名 `shell` 不变。

### 待 thirdgerb 确认（仅 2 条）

- **Q0 的合并动作**是否现在就做（本工作区写不到旧 workstream；需要 ego/你落手或放行）。
- **pause = 本地 SIGSTOP 冻结 + 人类 pause 不可被模型撤销**这一语义确认（默认按本稿）。

## 14. v2 修订要点（self-review 发现与改动）

1. **人类输入 vs secret 的边界重画**：PTY 回显决定了「人类输入永不进模型」不可实现；改为
   普通人类输入 = 共写（可见、入账、无 signal），secret 输入 = 唯一被完全排除的东西，且
   脱敏关口前移到 reader ingestion（跨 chunk）、覆盖所有落盘/模型/WS 投影。
2. **补上继承 env 泄漏**：默认最小 env 白名单 + 审批卡 `inherit_env` 显式勾选。
3. **补上未绑定密码提示**：`waiting_secret` 状态与人类 secret 框；已绑定密码提示不算交互点。
4. **pause 改真冻结**（SIGSTOP 前台 pgrp）+ 人类 pause 不可被模型撤销 + paused 下急停可达；
   ssh 远端例外写清。
5. **signal 判据收紧**：合并 exchange settle 与等待输入为一条；waiting epoch 只发一次；
   `send` 默认 `timeout=0`；默认无 idle 回退；`level` 沿用 terminal；列出完整的「不发」清单。
6. **数据模型**：state 与 `paused_by`/`input_owner` 正交、加 `waiting_secret`、tombstone；
   两套坐标（raw offset vs clean-line cursor）明确；settle signal 不推进 cursor。
7. **资源与边界**：内存窗口有界 + raw.log spool；会话上限 16；export 路径限制在 node
   exports 目录；会话名/notice/预览清洗与脱敏。
8. **合并与前端定案**：合并回 `interactive-shell-channel`（执行留给 ego）；v1 行流渲染 +
   alt-screen 提示、协议可换 xterm；原 9 条 Open Questions 全部给出答案。
