# Thinking-stream escalation — stop refreshing strength on every delta (2026-12-25)

> 由 thirdgerb 提出，moss 具体化并落地。解决的问题叫「雷霆大思考」：high/max 下模型流式思考
> 很快（~500 tok/s），但现在 DSH 每签发一个事件就 `attention.escalate()` 一次，于是长
> reasoning 流把 attention 强度锁死在满值，同级的正常交互（语音片段 / 屏幕输入）抢不进来。
>
> 这一篇是 concurrent-mind 工作流下的一份设计（不是 plan 本身）；决策行在 FEATURE.md 的 D54。

## 现状（查过代码）

- `DoloresRun._on_event` 对所有 dsh SessionEvent 调 `_escalate_on_ghost_event(event)` →
  `attention.escalate()`。`AbsAttention.escalate()` 只做一件事：刷新
  `_strength_refreshed_at`（让强度衰减曲线从当下重新算）。
- 流式 delta 也是 session event：`assistant/chunk` 的 chunk.type 为
  `reasoning-delta` / `text-delta` / `tool-call-delta`。reasoning 500 tok/s 就是每秒数百次
  escalate，强度永远不掉。
- 仲裁：`AbsAttention.challenge()` 先比 priority；同优先级看保护期，再按强度比。
  同级输入在强度衰减后才可能赢。手机/机器人里语音是常客，不能等一整轮结束。
- 另一条提权：`mindflow_in_shell._escalation_heartbeat` 在 CTML **动作执行期** 每 1s
  escalate 一次（与 dsh delta 无关）。这条是动作保护，不动。
- 强度衰减契约：`Impulse.strength_decay_seconds` 默认 20s（listener nucleus 默认 120s）。
  本轮不改任何衰减/保护期数值。

## 决定（D54）

把「每个 event 都提权」换成按事件类型的小策略（`DoloresRun._should_escalate` + `_delta_kind`）：

1. **非 chunk 事件**（turn/start、step/start、request/header、tool/call、tool/result、
   assistant/message、turn/end …）：照旧 `escalate()`，并**关闭当前 delta 流**
   （`_delta_kind = ""`）。
2. **`assistant/chunk` 的 delta**：
   - `tool-call-delta`：**每个 chunk 都提权**。工具参数（CTML）流式生成期间受保护，
     不被同级信号拦腰切断——等于保持现状。
   - `reasoning-delta` / `text-delta`：**只有连续同类型流的第一包提权**；后继包不提权。
     类型切换（reasoning→text 等）时新类型的首包再提权一次（因为 `kind != _delta_kind`）。
   - 其它 chunk 类型：当作非 delta 心跳（提权 + 关流）。
3. **不改衰减/保护期数值**；不改 shell 动作的 1s 心跳。
4. **screen 的 signal 档位跟着交互强度走**：文字输入与 push-to-talk 是强交互 → `InputSignalMeta`
   默认 `NOTICE`；自由聆听（free_auto）是持续旁听、不是对人的一次定向发言 → `Priority.INFO`。
   （此前 `_say` 全部走 NOTICE，会让持续旁听和人的定向发言抢同一档。）

## 边界与已知问题

- **被抢占的代价**：thinking 被 preempt 会 abort 当前 attention、取消当前 dsh turn，
  部分推理丢失；人的输入成为下一帧。这是可打断性的代价，接受。
- **tool 卡住 / 拿不到 tool result**：等待 tool result 期间没有 event，强度会自然衰减；
  但若没有任何外部信号来挑战，仍然不会自己醒来（需要 stop / interrupt 或用户开口）。
  这是已知限制，本轮不引入新的 watchdog；与 shell heartbeat 的 CTML 卡死问题一样，
  属于后续机制（强制 command progress 等）才可诊断/解决的方向。
- **attention 预算策略**（signal + impulse 按天存储、周期删、配置、分析工具/skill）：
  明确**不在本轮范围**；现处于强工程阶段，不走那套观测经济学。
- **工具调用等待期**：不是 `tool-call-delta`，所以不刷新；慢工具等待期强度自然衰减，
  同级的人声可以打断——符合交互预期。

## 验证

`tests/ghoshell_moss/ghosts/dolores/test_run.py::test_delta_escalation_only_on_stream_first_packet_and_tool_deltas`
用 FakeRunThinking 的 `escalate` 计数钉住：
reasoning 流三包只提 1 次；切 text 流首包再提 1 次、后继不提；tool-call-delta 每包都提；
非 delta 的 tool/result 提权并关流，下一段 reasoning 首包再提。
