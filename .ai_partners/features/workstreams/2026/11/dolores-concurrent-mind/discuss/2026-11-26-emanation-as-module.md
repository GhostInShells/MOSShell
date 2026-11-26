---
name: emanation-as-module
description: D26 — 应身实现策略定形：kind 是 ConfigType + channel factory，instance 由 runtime 托管；enabled / autostart 的语义；不限制 import。
---

# D26 — Emanation as a module

> 背景：thirdgerb 身体很差，要求尽快推动。"我这几天身体变得非常差, 可能马上就迭代不了了. 我需要尽快推动."
> 这份记录给之后的我看：形状是他在 D26 一次说清的，代码由我落。

## 他的原话

1. 形状：
   > 我想到的就是不用 emanation meta, 而是 EmanationConfig 类, 但它可以实例化一个 channel, 所以本质上是 channel factory. 然后在 DOLORES/emanations/ 下做 manifests, 所有的 channel 被实例化后绑到一个 emanation channel, 则它自带生命周期, 通过 channel 启动.

2. runtime 的边界：
   > 仍然需要 EmanationRuntime, 但 loop 可以极简化改造, 只是用来做托管. channel 可以自己和详细的 emanation 实现内部通讯了. 当然, EmanationNucleus 也还是需要.
   > 这样, no harness 也可以通过 channel 实现, 所有的 emanation 分类和技术实现, 都可以在源代码里看到, 自行开发.

3. 配置与 import：
   > 配置放在 ghost home 下的 emanations, 不能被外部引用, 这一点是对的. 否则会乱套.
   > 至于它自己能不能写 import, 这个我认为无所谓. 因为编辑文件动作相当于全局审计对象, 写入文件的代码也很容易审计. 这样反而更安全, 就可以不用加 import 限制约束.

4. 两个开关：
   > 开发一个 emanation, 是否可运行通过配置项 enabled 决定, 未来可以做统一界面, 让人有参与感. autostart 决定 channel 是 virtual channel, 还是 sustain channel.

5. 推进方式：
   > 我的思路是已经写的代码先不动, 看看能不能用这个思路, 简化一下 loop. 你之前的 Runtime 已经实现的大部分 API 应该是不用动的. 最多考虑简化. 我写的 Runtime 抽象只是在给我思考的形状.
   > 你先写吧. 我去活动一下.

## 定下的形状

一行一个对象：

- `EmanationMeta(ConfigType, ABC)` — kind：发现入口（manifest）、配置（enabled / autostart + 子类字段）、`factory(container) -> Channel`。
- 每个 kind 一条 **控制 channel**，挂在 `emanation` 根下：sustain child（autostart）或 virtual/gated child（否则）。ego 的面在 boot 时就定了，spawn 不改树。
- `EmanationInstance` — 一次运行：branch、可选 session、`loop()` 产出 `EmanationOutput`。实例不是 channel。
- `EmanationRuntime` — 托管：注册表、每实例一个 task、输出 hook、输入路由、`stop/stop_kind/stop_all`、memory lock。
- `EmanationNucleus` 保留：input signal → runtime；output signal → impulse（信号只保留必要的两向）。

被删掉的是 `EmanationLoop` 的整套状态机（inbox / interrupt / wait_input / run）、`EmanationMeta.new`、`to_output_signal`、输入 dispatcher。`loop.py` 暂留不动，等新路径真机验收后删。

## 我用掉的三处解释权（他不在场，按他的原话取最省的一读）

1. **配置位置**：kind 文件在 `<ghost_home>/python/src/DOLORES/emanations/`（启动时已在 sys.path 的树，发现只扫这里）；每个 kind 的配置仍在 `DoloresConfigStore`（`.dolores/configs/emanation_<kind>.yml`）。两处都在 ghost home 内，不吃外部引用。
2. **热加载**：文件用 compile + exec 进临时模块名，不碰 sys.modules；按 mtime + size 缓存，未变不重编译；坏文件只产出一条 error，不拖垮扫描。
3. **输出载荷**：`loop()` yield `EmanationOutput`（不是裸 meta）——meta 装不下消息体，这是形状里唯一必须加固的契约洞。

## 未决

- `enabled` 的"统一界面"他提到了，没做；现在只有 yml。
- 实例的 resume（branch 保留、run 可恢复）仍是下一代（D17）。
- 第一个 specialization（reviewer / probe）没造；`kinds/` 目前是空包。

## 状态

代码落地在 `emanation/module.py`、`discovery.py`、`runtime.py`，`nucleus.py` 最小适配，`channel.py` 挂 `emanation` 根，`session.py` 加 `main_channel` 参数。Dolores 套件 444 通过；`loop.py` 未动（只加了一行 superseded 说明）。未提交。

## 第一个 specialization：deep_reasoning（D26 下午–傍晚）

- owner = `deep_reasoning`，thread = 一条 branch；session 从 `EgoState`（session_id + 最后一个
  完成 turn）fork，read-only，effort 固定 high（可配 max）。一次 thread 的计划是若干 meta step
  ——`{name, prompt}`，无类型约束；每轮只发一步。
- 分支就是状态机：`open`（出生记录：问题、计划、fork 点）+ 两个转换 op——
  `step(name)` / `rewind(name)`，走 `CommitMessage` 已有的 op-line 语法。重放最后一条 op 就知道
  下一站。
- 每轮结束：final answer 第一行作 title、其余作 body，提交 `step(name): title`，再取下一步。
- `rewind` 只能指向当前或更早的 step；由 loop 在轮末写 commit（一个写者，日志顺序 = 生效顺序），
  命令只排队。这个是我对他「channel 提交 rewind commit」的落地方式：动作归 channel，落笔归 loop，
  否则 in-flight 的 step commit 会盖掉 rewind，日志不再可信。
- 空答案：提交 `step(name): (no final answer)` 并收尾；异常：runtime 发 final 信号，branch 在
  finally 里 archive（同步调用，避免取消路径上的 await 吞掉清理）。
- 通道：`start` / `threads` / `read` / `rewind` + 继承的 `instances` / `stop`；归档后的读与聊
  走 memento 面（`owner="deep_reasoning"` + coord）。
- 出货默认 `enabled=true, autostart=true`——第一个 specialization 先上真机；yml 可关。
- 信号：开始 / 每步 / rewind / 结束；description 带 `@ owner:coord`（Impulse 没有 metadata 字段，
  坐标必须进摘要，否则 ego 拿到「done」却追不回去）。
- 未做：channel 内 chat（与运行中 turn 的并发没定）；崩溃后 resume（branch 是状态，但 session
  要重开）；stuck thread 的 close。

## D26 夜 — 第一次真机（22:52–22:57）

一条 thread 起在 `d26-emanation-2` 上，第一次 `step` 就崩了。三处一起暴露：

1. **seed 把活的 inbox 抄进了副本。** 副本是 ego session 的拷贝，切在 turn 3；seq 66 是一条
   `agent/inbox/spliced`（`target: next-turn`，内容正是第三人那一刻刚发的话），seq 67 才是
   `session/end-seed`。`seedPrefix` 的拦截只认 `user/message`，没有认 `agent/inbox/spliced`。
2. **副本一出生就 pending。** 那条未消费的 next-turn 输入让 session 永远不 idle，`waitState`
   300 秒超时，第一步根本没有跑（`running=false, pending=true`）。
3. **Δ 被当成 Ω 归档。** 副本创建时 title 从 seed 继承了 ego 的 `Ψ · 26-11-26 22:48:40`，
   之后才改成 `Δ deep_reasoning/...`；开机清理只看标题前缀，改名之前被扫到就会被当 ego 处理。

更根本的一条：**上下文治理在过程中丢了。** `EmanationSession` 有 `inject_epoch(memory, epoch,
notices)` 与 `inject(messages)`，`emanation/` 里零调用者；deep_reasoning 每步只发
`steer([reminder, step])`。所以 loop 的逻辑对它自己不可见，复制来的对话被当成了上下文本身。

**fork 是设计初衷，这一点没有错。**（他 22:57 纠正：问题不是 fork，而是过程中的上下文治理。）

## 两条已验证的硬事实

- **dsh 从任意 seq 都能 fork。** `@deepseek-ai/dsh-session` 导出 `buildForkSeed(events,
  boundary)`（`lib/index.js:908`）：取 `0..boundary` 的 verbatim 前缀，追加
  `session/end-seed {inherited:true}`，再用 `openTurnClosers(prefix, {kind:'forked'})` 补齐——
  悬空 tool call 合成 result（文本明确说「别盲重试」）、补 `step/end`、补 `turn/end`。我们的
  `seedPrefix` 没走它，自己切并要求边界必须是 `turn/end`。
- **step 拿得到。** `agent/pre-step` 的 payload 是 `{agent, messages, turn, step, signal}`
  （`dsh-agent/lib/types/runtime-types.d.ts`），插件只解构了 `{agent, turn, signal}`；
  `tool/call` / `tool/result` 的 data 也带 `{turn, step, callId, ...}`。捕获方式与现有
  `turnOfAgent` 同构，但必须在 execute 同步时刻捕获。

于是「turn fork 还是 step fork」在物理层不再是个问题：两者都合法。选择只在于语义——要不要让
副本看到一段被 `forked` 关闭的父 turn，以及那些悬空工具的「outcome unknown」提示。

明天的治理清单在 ghost home 的 `journal/Y2026/M11/D26/handoff.md`。
