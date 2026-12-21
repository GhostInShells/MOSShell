# MessageBox Visualization — 设计草案

日期：2026-12-21。作者：`work/mbdesign`（work line `messagebox-visualization`）。
状态：**draft，待 thirdgerb 评审**。

---

## 1. 目标与判据

给 messagebox 专门做一个 **system 类型 node，只做可视化**，不参与消息收发：

- 不写 messagebox store、不新建 account / view / room、不发消息、不改房间。
- 面向**普通人**：不是程序员的调试面板。目标是让人一眼看懂「messagebox 里正在发生什么」，
  同时也是 messagebox 设计动机（地址即身份、room、角色、广播、拉取）的**教学面**。
- 场景：大规模并行任务（commune / work / explorer / assistant 等）运行时，能从界面上看见
  它们内部在聊什么、消息在哪些 room 之间流。

**验收判据：**

1. 普通人打开页面、不读文档，几十秒内能说出：现在活跃的 room 是哪几个、上一条消息是谁发给谁。
2. 并行任务运行时，页面上看到事件：发送者 → room 的连线脉冲（做不到时退化为 room 转圈），
   同时有文字事件流兜底。
3. 动画可开关；关掉后没有运动，但状态、文字与静态图仍然可读。
4. 对 `messagebox.db` **零写入**（不新增 account / view / message；不改变 WAL/文件）；
   页面上的任何点击都不发送消息（真发的永远是 messagebox channel）。
5. 缺 db / 空消息 / 无 topic 时页面有可解释的**空态**，不报错、不崩溃。

## 2. 现状（源码核对）

### 2.1 数据模型（`core/blueprint/message_bus.py`）

- **account**：`validate_address`，`kind/name[/id]` 约定（`ghost/moss`、`emanation/work/design`、
  `agent/...`、`assistant/...`），地址即身份，不可变。
- **room**：`owner:name`；每个 account 有默认 `inbox` room（owner 只读，任何人可写）。
- **view**：`(account, room) → roles, alias, can_send, cursor, total, unread, mentioned,
  notice_level, perceive, priority, last_at`。有 view 即「在房间里」。
- **message**：`msg_id`（写入方铸造、幂等键）、`seq`（store 赋、按 room 递增）、`room`、
  `sender`、`audience`（roles 过滤，空 = 全员可见）、`mentions`（alias）、`body`、`tags`、
  `message_type`（`system/announcement` 等）、`created_at`。
- **store**：`<ghost_home>/runtime/messagebox.db`（有 ghost）或
  `<workspace>/runtime/messagebox.db`（无 ghost）；sqlite WAL；表
  `accounts / rooms / views / messages`；`messages.msg_id UNIQUE`，`append` 幂等（重复 msg_id
  返回已存在的那条）。

### 2.2 全链路广播（`project/messagebox/topic.py`、`project/providers/messagebox_provider.py`）

- 广播是 **topic**：`TopicBridge` 订阅 `messagebox/<namespace>`，`namespace` = ghost 名
  （ghost 存在）或 `"workspace"`；发消息时 `bus._append` → `bridge.publish` → topic；远端消息
  由 bridge 消费后 `store.append`（幂等）+ `bus.dispatch`。
- **网络上的消息都在这个 topic 上**（不只是发给我的），所以一个纯订阅者能看见本 namespace 的
  全部消息流，无需 register account、无需 view。这正是「全链路广播，可以知道哪些 room 被激活」。
- wire model 是 `_MessageTopic`（私有，`TopicModel`，`topic_type="messagebox/message"`，字段
  `msg_id, room, sender, audience, mentions, body, tags, message_type, sent_at`）。
- `TopicService` 由 Matrix adapter 注册进 IoC（`ZenohTopicService`）；node 可从
  `matrix.container.get(TopicService)` 取到。
- 注意：`TopicBridge._consume` 只 append + dispatch，不 re-publish —— 订阅者不会看到回声。

### 2.3 已有 node 范式（`nodes/system/features`）

- `NODE.md`（frontmatter：`name / description / category / singleton / exec`）+ `main.py`
  （`Matrix.discover().run(main)`，`matrix.project_home`、`matrix.container`、
  `matrix.provide_channel(channel)`、`matrix.send_signal_to_ghost`）+ `src/<pkg>/` +
  单文件 `index.html`（零外部依赖）+ `tests/`。
- web surface：aiohttp/websockets 单页服务（`websockets.asyncio.server.serve`），
  `state` 帧 + `user.action` uplink；channel 动态 `notice` / `named_notices`。
- 人类动作不直接写盘：页面只发 `user.action`；模型用 channel 动词。
- 现有 context：`matrix.container.get(...)` 是 node 取 IoC 服务的标准路径
  （例：`nodes/os/terminal/main.py` 取 `LLMFuncs`）。

## 3. 数据面：纯观察者

**原则：node 不开 MessageBus。** `ProjectMessageBoxProvider` 会打开 store、建 bridge、挂
Matrix lifecycle —— 那是一个有写路径的参与者。可视化 node 只做两件事：

### 3.1 历史与静态图：只读 sqlite

- 用 `sqlite3.connect(f"file:{path}?mode=ro", uri=True)` 只读打开 `messagebox.db`
  （`PRAGMA query_only=ON`），不创建文件：db 不存在 → 空图。
- 读：`accounts`、`rooms`、`views`（membership / roles / alias / unread / last_at）、
  `messages`（按 room 取最近 N 条 / `seq > cursor`）。
- 失败软降级：表缺、schema 变化 → 返回空并记录 warning，不崩。
- 说明：直接读 sqlite 绕过 roles 可见性过滤——这是**本地 owner 视角**的观察面。角色与 audience
  在 UI 里当作标签展示而非隐藏（见 Open Question #4）。

### 3.2 实时：订阅 topic

- `TopicService`（`matrix.container.get(TopicService)`）→ `subscribe("messagebox/<ns>",
  maxsize=512, model=MessageTopic)`；`poll_model()` 循环，把每条消息转成内部 event。
- **共享 wire model**：把 `project/messagebox/topic.py::_MessageTopic` 公开为 `MessageTopic`
  并加进 `__all__`，bridge 与 visualizer 共用同一份 schema（与 `types/topics/ghost.py` 的
  「schema 只定义一次」同一原则）。
- 降级：容器里没有 `TopicService`（无 zenoh 的本地环境）→ 退化为 DB 轮询（每 2s 查
  `MAX(seq)` 与最近消息）；topic 存在时优先 topic。
- namespace / db 路径由 `Environment.discover(bootstrap=False)` 得出（`ghost_name` /
  `no_ghost` / `ghost_home` / `workspace.runtime()`），与该 provider 的取法一致。

### 3.3 内部事件

```text
Event = {msg_id, seq, room, sender, audience[], mentions[], message_type, sent_at, body_preview}
```

- 服务器保留一个 ring buffer（最近 500 条）用于重连补帧/事件流面板。
- `body` 完整内容只在 room 详情请求的回复里发；live event 只带前 ~120 字预览（动画不关心正文长度）。

## 4. 图模型（D3 式关系图）

**节点：**

- `account:<address>` — 按 kind 分组着色：首段 `ghost` / `emanation` / `work` / `agent` /
  `assistant` / 其它；label = 末段；hover 显示完整地址。
- `room:<address>` — `owner:name`；`inbox` 与 named room 两种样式（inbox 圆点小一号）。
- 空心/实心区分「active（近期有消息）」与「沉默」。

**边：**

- **ownership**：owner account → room（强弹簧；owner 是簇的锚点——「锚出 room 的 owner」）。
- **membership**：account → room（来自 `views`；细线/淡色；alias 与 roles 作为 hover 详情）。
- **message flow**：瞬态，不画成静态边——消息到达时以粒子沿 sender→room 的曲线运动。

**发现与增长：**

- 初始图由 DB seed（accounts / rooms / views）。
- 新 account / room 从 topic 事件自动补充（sender、room 的 owner、room 本身）；加入后只做
  一次轻量 reheat（布局热启动，不整图重排）。
- 「活跃的 room 通过 topic 慢慢发现，再连到 room 上」——就是这个 seed + 增量发现。

**布局：**

- 自写力导向（canvas 2D，无外部库）：节点间斥力 + owner→room 强弹簧 + membership 弱弹簧 +
  轻微向心力；`ghost/*` 作为锚点固定在中心附近。节点增加时 reheat，随后衰减静止。
- 规模保护：节点 > 200 或边 > 400 时切到静态分簇布局（按 owner 分簇径向排布）；> 600 折叠
  沉默簇，只画活跃子图。

## 5. 视图与动画

### 5.1 页面结构

- **左侧导航面板**（双视图）：
  - **Account 视图**：account 按 kind 分组；展开看到它 **own** 的 rooms 与它 **participate**
    的 rooms（alias / roles / unread / last_at）。点 room 进入 room 视图。
  - **Room 视图**：header（room 地址、owner、description、announcement、member 列表）+
    聊天记录（按 seq 升序；sender、时间、audience/mentions/tags chip、正文；system 消息特殊样式）；
    实时追加；向上加载更早历史。
- **右侧 / 主区 canvas**：关系图 + 动画。点击节点可在面板中切到对应 room/account 视图。
- **底部事件 ticker**：`17:34 emanation/work/design → ghost/moss:task-os-shell-node · 摘要`，
  与动画同步；点击跳转 room。
- **顶部**：动画开关（默认开）、图例（legend：颜色 = account kind、形状 = room/inbox、动效 =
  消息流）。
- **空态**：无消息/无 db 时页面中央用两三句话解释 messagebox 是什么、消息为什么会出现在这里
  ——这是对普通人的教学入口，不是错误页。

### 5.2 动画（核心，不是装饰）

- **room 激活**：消息到达，room 节点高亮并弹一圈 ring（未读计数上涨）。
- **消息流**：当 sender 节点已在图上 → 沿 sender→room 的 bezier 边发送 1–3 个脉冲粒子
  （箭头朝向 room）；同时 room 节点接收闪烁。
- **退化路径**：sender 不在图上（没被发现 / 动态刚加入布局未就绪）→ 不强行画线，改为
  room 节点**转圈**（旋转 ring）——视觉元素仍然发生，只是没有来源箭头。
- **阅读性**：动画与 ticker 文字成对出现；普通人靠文字能确认自己看到的动效是什么。
- **可开关**：UI 顶部 toggle；channel `animation(on)` 可切；页面 `prefers-reduced-motion`
  时默认关（但 toggle 可开）。
- **性能**：粒子全局上限 64；同 room 每 500ms 合并 burst；`document.hidden` 时暂停 rAF；
  布局静止后只重绘动效层。

### 5.3 教学面

- 页面首屏有一行解释：一条消息 = 一个账户向一个 room 的一次广播；room 里的 view 按 roles 看；
  inbox 是每个账户的默认房间。
- hover 图上的边/节点能看到「owner / member / role」的解释。

## 6. 接口草案

### 6.1 目录形状（暂定名 `nodes/system/messagebox_viewer`）

```text
nodes/system/messagebox_viewer/
  NODE.md                     # name: messagebox_viewer, category: system, singleton: true
  main.py                     # Matrix.discover().run(main)
  src/ghoshell_messagebox_viewer/
    __init__.py
    reader.py                 # read-only sqlite queries
    graph.py                  # 图模型 + event -> 增量更新 + ring buffer
    channel.py                # build_messagebox_viewer_channel
    surface.py                # HTTP + WS surface
  index.html                  # 单文件 UI（canvas + panels，零外部依赖）
  tests/
```

`main.py` 流程：`Environment.discover(bootstrap=False)` 定 namespace 与 db 路径 → 起
`surface`（临时端口）→ 起 `TopicService` 订阅任务（无则 DB 轮询）→ `matrix.provide_channel(channel)`。

### 6.2 Channel 面

**notice（动态）**：

```text
url: http://127.0.0.1:<port>
data: <db path> · topic messagebox/<namespace>
accounts: 12 | rooms: 9 | events: 164
animation: on
```

**named notices**：

- `url` — web surface 的 live url（同 features node）。
- `selected` — 人类正在看的：`room: <addr>` / `account: <addr>`（被动，不发 signal；同 features
  页的 selected 形态）。
- `activity` — 最近 1–3 条流摘要（节流 ~2s，一条一行）：
  `17:34 emanation/work/design → ghost/moss:task-os-shell-node: 摘 要`
- `animation` — `on` / `off`。

**verbs（只有两个，纯观察）**：

- `show(room: str = "", account: str = "")` — 让页面切到某个 room / account 视图。
- `animation(on: bool = True) -> str` — 开关消息流动画，返回当前状态。

（不发消息、不读消息正文作为模型面——那是 `messagebox` channel 的事；这里不重复造数据面。）

**signals**：无。页面动作（select / toggle）只更新 named notice；要写什么永远走 messagebox channel。

### 6.3 Web surface 协议（WS）

- 连接即发 `state`：
  ```json
  {"type":"state","accounts":[...],"rooms":[...],"views":[...],"counts":{...},"animation":true,"selected":{...}}
  ```
- 实时：`{"type":"event","event":{...}}`（每收到一条 topic 消息广播一次；含 `body_preview`）。
- 客户端请求：
  - `{"action":"select_room","room":"..."}` → 回 `{"type":"room","room":...,"detail":{...},"members":[...],"messages":[...],"total":N}`；更新 `selected` named notice。
  - `{"action":"select_account","account":"..."}` → 回 `{"type":"account","account":...,"views":[...],"owned":[...]}`。
  - `{"action":"load_history","room":"...","before_seq":N,"limit":50}` → 回历史片段。
  - `{"action":"toggle_animation","on":false}` → 广播 `{"type":"animation","on":false}`。
- HTTP：`GET /` 返回 `index.html`；`GET /api/state` 可选的只读快照（给浏览器直接轮询/调试用）。
- 所有帧单向只读；服务端不提供任何写 messagebox 的端点。

## 7. 安全与边界

- **只读**：`mode=ro`；不建 account/view/room/message；不写 `messagebox.db`。测试里断言运行前后
  `accounts/rooms/views/messages` 行数不变且文件未被修改。
- **不参与收发**：不挂 `MessageBus`、不拿 `MessageBox` 句柄、不 `send`。
- **隐私**：只绑 `127.0.0.1`；展示的是本 ghost 自己的 messagebox（owner 视角）；role /
  audience 作为标签展示，不做服务端过滤（见 Open Question #4）。
- **不复制核心数据模型**：wire model 公开自 `topic.py`；room/account/view 形状直接用
  `core/blueprint/message_bus.py` 的 pydantic 模型；图模型是 node 自己的视图模型。
- **与 `messagebox` workstream 的关系**：不修改其行为；唯一可能的触碰是把 `_MessageTopic`
  公开为 `MessageTopic`（加 `__all__`）。
- **多 ghost**：topic / db 是按 ghost namespace 的；v1 只观察当前 ghost（见 Open Question #2）。

## 8. 验收场景

1. **普通人的理解测试**：页面打开，不读文档，被问到「刚才谁跟谁讲话」能指出 sender、room 和内容；
   看 legend 能理解 room 与 account 的关系。
2. **并行任务**：起两个 work/commune 任务互相发消息 → 图上出现 sender→room 粒子与 room 高亮、
   ticker 文字同步；点 room 看到聊天记录（成员、announcement、按 seq 的消息）。
3. **开关**：关动画后没有粒子/转圈，只有高亮与 ticker；开回来恢复。
4. **只读**：运行前后 messagebox.db 的 messages/accounts/views 行数不变、文件未改。
5. **退化**：构造一个 sender 不在图上的事件 → room 转圈；无 topic 时 DB 轮询仍能看到新消息。
6. **空态**：没有 db、没有消息时页面有解释文本。
7. **高频**：短时间 100+ 条消息不卡（合并、上限生效）。
8. **单测**：reader（临时 sqlite fixture）、graph 增量、channel notice/verbs、surface 帧协议。

## 9. Open Questions（待 thirdgerb）

1. **名字/目录**：`nodes/system/messagebox_viewer`（暂定）还是更短的名字（`messagebox_map` /
   `messagebox_view`）？
2. **多 ghost**：是否要做同网络多 ghost 的视图？v1 只订阅本 ghost namespace 的 topic。
3. **selected 的细度**：除了 room / account，是否需要支持「选中某条消息 / 正文摘录」进
   `selected` named notice（与 features 页选文同形）？
4. **角色可见性**：可视化直接读 store、显示全部消息（绕过 roles 过滤）——本地 owner 视角是否可接受？
   若否，需要选定一个 account 视角去过滤。
5. **历史深度**：初始 seed 每 room 取多少条、room 视图默认拉多少条、ring buffer 多大。
6. **布局**：自写 force layout 还是静态分簇（普通人的可读性 vs 实现成本）？
7. **回放/时间轴**：是否需要历史回放（时间轴 scrub）——暂不做。
8. **动画默认值的持久化**：动画开关要不要按 mode/ghost 落配置、还是每次页面自带（默认开、
   可本地记住）？
9. **前端复用**：是否把 features node 的 surface 模板抽一个公共 webview helper（还是保持每个
   node 自包含、单文件复制）？
