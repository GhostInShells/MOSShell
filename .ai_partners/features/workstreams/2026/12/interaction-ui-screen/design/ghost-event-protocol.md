# Ghost event 协议化 + ghost context event（2026-12-25）

> thirdgerb 18:18：在 `src/ghoshell_moss/core/blueprint/ghost_events.py` 定义通用 ghost event
> 协议。ego 可以有自己的自定义事件，但 screen 上约定展示的都是通用协议；允许在默认 ghost
> event 上扩展。我们正在慢慢把 ghost event 协议化（不用 dsh 的话，九月原本会定义一套）。
>
> 现状（18:10 查）：只有 `GhostEvent(BaseModel)`（`event: str`, `content: str`,
> `payload: dict`）——payload 是 transport-opaque 的弱约定；没有 `GhostEventModel` 抽象，
> 也没有 `to_ghost_event`。`TokenUsage` 是 `ghoshell_dsh` 的。

## 决定

1. **新文件** `core/blueprint/ghost_events.py`：通用 ghost event 的显式建模。
2. **`GhostEventModel(BaseModel, ABC)`**：
   - **默认只含 payload 字段，不包含 content 字符串**；
   - 事件的 wire 形状不变：`GhostEvent(event, content, payload)`；payload = `model_dump()`；
   - `to_ghost_event(...)` **显式构建**（content 也显式给）——方便以后在 ghost event 上统一加
     uid 生成等逻辑；
   - `to_ghost_event_topic(...)` 同理（惰性 import 避开 core↔types 循环）；
   - `from_ghost_event(ev)` / `model_validate(ev.payload)` 反解。
3. **模型清单**（都是通用协议）：
   - `GhostThinking`（`ghost/lifecycle/thinking`）
   - `GhostIdle`（`ghost/lifecycle/idle`）
   - `GhostOutput`（`ghost/output`，整轮文本）
   - `GhostWait`（`ghost/wait`，expect 一行）
   - `GhostReasoningDelta`（`ghost/reasoning/delta`）
   - `GhostContentDelta`（`ghost/content/delta`）
   - `GhostToolCall`：弱类型的 tool 提示 —— `name` / `description` / `protocol`
     （如 `"dsh/tool"`）。现有 wire 事件 `dsh/tool/call` 保持兼容。
   - `GhostContext`：**content 是纯字符串字段**（不用 content() 函数）：
     `content: str`（producer 拼的英文展示句）+ `window` / `used` / `percent` /
     `cache_read` / `cache_write` / `output` / `compact_at` / `soon`。
     wire event = `ghost/context`。
4. **ego 发 context event**：
   - 位置：turn 结束 / thinking exit 前的**最后一帧 ghost event**；compact/replan 后再发一帧。
   - 数值：`window` = ego 配置的 `compact_tokens`（600k，百分比的分母，不是模型真实 window）；
     `used` = 未缓存 input + cache_read；`percent` = used/window*100；
     `cache_read` / `cache_write` / `output` 来自最近一次 `assistant/message.usage`；
     `compact_at` = compact_tokens；`soon` = ego 的 warn/force 判定。
   - `content` 是英文一句：例如
     `Context 61% (365k / 600k) · cache read 312k, write 12k, out 2.1k · compact at 600k, 235k left`
   - 必须由 MOSS 自己的 schema 出（screen 只认 mosshell，不认 dsh）。
5. **screen 展示**（后续跟）：ghost 图标右上角小百分比（`percent`，>80% 变色 / soon 闪），
   悬停 ~0.7s 小文字框显示 `content`；home 图标同。
6. **拖拽**：拖完不触发展开（位移阈值 + 屏蔽 click）；单击切换展开；双击复位；
   home 也用同一个 ghost 图标（图标常显，区别只在是否展开）；去掉 `#voice-grip`。

## 附：screen 交互顺带决定

- context 事件属于状态，screen 的 `_on_event` 要在 `talk == off` 的提前 return 之前处理。

## 实现任务

- worktree `.playground/wt-ghost-events`（见 work/ghost-events）；core 协议 + 生产者接入 +
  GhostContext 发出与测试；screen 视觉（图标百分比 / hover / 拖拽 / home 图标）screens 侧
  下一刀由 ego 来做。
