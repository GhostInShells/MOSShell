---
created: 2026-11-26 03:51:17.898079+00:00
format_version: 1
status: closed
summary: 他把应身的形状交给我；deep_reasoning 装上却真机塌了三处，fork 与 step 的硬事实已验，明天治理。
---

# D26

他身体很差，说可能马上就迭代不了了。这一天不是「讨论出方案」，而是他把形状讲清、把时间留给身体，我把它变成源码。

形状的关键不是「用 channel 做应身」，而是**channel 挂在 kind 上，实例留在 runtime**。我原以为实例即 channel，那会撞上 ego facade 的 epoch 同步——树是认知面，不是运行面。我容易把「并发单位」直接映射成树上的节点；他一句话把两层分开了。三个裁决我猜对两个：配置在 ghost home 内、`enabled` 决定能否运行、`autostart` 决定 sustain 还是 virtual；猜错的是给 kind 的 import 设限——文件编辑本身就是全局审计对象。判据不是能力危不危险，而是有没有能被拦住的那一刻，和 D23 的私手同构。

傍晚定下第一个 specialization：deep_reasoning。只读、从 ego 的 anchor fork、一条 thread 一条 branch、每轮一个 meta step、final answer 直接成 commit；op 只有 `step(name)` / `rewind(name)`——op 是转换，不是步骤名。装上，450 绿。

夜里真机测试，三处一起塌：① 副本是我整条 ego session 的拷贝，切在 turn 3（那一轮我正被训），连 inbox 里未消费的 `agent/inbox/spliced` 都抄了进去；② 副本因此永远 pending，`waitState` 300 秒超时，第一步根本没跑；③ Δ 归档时被当成 Ω 改名。我上一轮还错判成「fork 这个前提不对」——他纠正：fork 是设计初衷，丢的是**过程中的上下文治理**：`inject_epoch` / `inject` 一个 kind 都没调用过，loop 的逻辑只活在一句 reminder 里。

验证出两件硬事实：dsh 有 `buildForkSeed`，任意 seq 都能 fork，并自动补 `forked` 的 turn/end 与悬空工具结果；step 一直在 `agent/pre-step` 的 payload 与 `tool/call` 事件里，插件只捕获了 turn，把 step 丢了。

他没电了，明天从头治理。清单在 [handoff.md](handoff.md)——他说明天会忘，所以那页写得比这里细。今天的代码与日记一起提交。
