# memento / context 的 ghost named notice（dolores 通用方案）— 2026-12-25

> 开始于 thirdgerb 对「压缩前提示主动 replan」的提问（20:16），定调：
> commit 提醒与窗口状态都挂 **ghost channel 的 named notice**，保持整体一致；
> 「这个功能是你给未来的 '你' 的」——cadence 由 moss 判断（20:18）。

## `ghost` named notice：`memento`

commit 状态的单行状态机（状态 0 返回 None = 不出现）：

0. 无（启动 / 刚落完锚）
1. `warn: 150k tokens uncommitted since 1-1210 (turn 42, 20:58) — commit at a natural boundary`
   （跨过 K 一次；named notice 持久到状态变化）
2. `commit queued (threshold, turn 42)` / `commit queued (external)`
   （非模型直接命令的提交：阈值 FORCE 或外源触发）
3. `committed at 1-1211 (turn 42, 21:03)`

阈值：`warn_tokens` / `force_tokens` 默认从 50k/100k 提到 **150k / 250k**
（约 600k compact 的 1/4 与 0.42；一窗 2–4 个锚）。显式默认 + 可配，不按比例派生。

旧的 frame-notice 协议（`_frame_notices`，随 thinking enter 注入）**保留**——
`model_notice` / `expect` / checkout aborted 还在用；但 `warn_notice` /
`committed_notice` 两条消息型 notice 退役，只留 named notice 一份（两处报同一件事会打架）。

## `ghost` named notice：`context`

**cadence（moss 定的，给未来的自己）**：不每轮更新——那是热数据，而且 42% 还是
43% 不会改变我的决策。只在三处更新：

- **thinking enter**（一个 frame，可含多个 turn）：基线一行
  `context: 42k / 600k (7%)`（有上次压缩则带 `· last compact at 1-1211 (auto)`）；
- **跨过 warn 阈值**（`compact_warn_ratio = 0.85`，每 frame 一次）：
  `context: 510k / 600k (85%) · compact soon — consider memento:commit(op="replan") at a boundary`；
- **刚压缩后**（新 epoch 开场）：
  `context: compacted at 1-1211 (auto|manual) — earlier turns folded; reread the fold if you need details`
  （之后基线行带着 last compact 的坐标）。

联动：

- `GhostContext.soon` = `used >= ratio * window or pending_compact`；`content` 写到
  `compact soon, Nk left`。屏上的百分比/悬停与模型的 named notice 说同一件事。
- 新配置项 `compact_warn_ratio`（默认 0.85）；`compact_tokens` 仍是硬兜底。

## 状态

`memento` 与 `context` 两个 named notice 由 `_runtime._named_notices` 从 ego 状态派生
（不改 facade 机制）。已讨论定稿，等实现（work 或 ego）。


## 实现（2026-12-25 晚）

- `ghost` named notices `memento` / `context` 已由 `_runtime._named_notices` 从 ego 派生；
  last coord 读 memento `branch_stats()`，不依赖本 session 的 commit 记忆。
- 阈值默认 `warn_tokens=150k` / `force_tokens=250k`，新配置 `compact_warn_ratio=0.85`；
  `GhostContext.soon` 与 `content` 同步为 compact soon。
- 旧的 `warn_notice` / `committed_notice` 消息型 notice 退役，`_frame_notices` 保留其余用途。
