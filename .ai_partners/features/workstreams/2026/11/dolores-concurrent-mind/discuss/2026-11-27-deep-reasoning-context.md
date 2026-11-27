---
name: deep-reasoning-context
description: D27–D28 — emanation 两种 channel 的区分、上下文四层（instruction+memory / fork context / reminder / epoch）的拓扑、first commit 的 fork 顺序、action 级 anchor 的 task_context 方案。
---

# D27–D28 — deep_reasoning：channel、上下文、fork anchor

> 背景：D27 下午到 D28 凌晨的一轮同步讨论（thirdgerb × moss）。此前 base 层刚完成一轮改动：
> `EmanationMeta` 脱离 `ConfigType`、`enabled`/`conf_name` 删除、实例发现走 codex + `to_runtime_instance`、
> 输入改成 `inject`/`steer` 直达、错误类移进 runtime、全局 `EmanationsConfig`。
> 本记录是讨论结论，不是 plan；标 `待定` 的未经裁决。
>
> 归因：`他` = thirdgerb 说的；`我推` = moss 的推断，未 ratify。

## 1. 两种 channel（他）

这是之前硬要改名的原因：

- **ego channel**：`make_ego_channel(container)` 给 **ego** 用来控制 emanations 的面。每个 kind 都必须提供。
- **emanation channel**：emanation 自己的 shell 里的 channel。为了让 emanation 在认知上和 ego 同构，它有自己的 shell；这个 shell 里的 channel 是它自己的。
- 所以 “deep_reasoning 可能不挂 channel” 指的是**不挂 emanation channel**（纯思考、没有 body channel），但它**仍然要提供 ego channel**。`make_ego_channel` 不可删。

`EmanationInstance` 这个名字确认有问题：本意是**一轮 loop**；loop 结束不代表 session archive 或不可找回，session 是否保留由各 kind 内部决定。改名（`EmanationRun` 一类）他同意，用 IDE 一键改。

## 2. 上下文四层与拓扑（他 + 我推）

- **instruction + memory**：ego 和所有 emanations **共享**的 ghost 面。它们不在 fork 的 seed 里；100% 重建 session 时上下文里没有，必须从 `DoloresContext` 重新拿（补偿性记录）。session 创建时注入 instruction，epoch 注入时带 memory；compaction 后同样要补。
- **forked session context**：从 ego 对话起点到 action anchor 的那一段（dsh fork seed）。这是“当时在讨论什么”，不是角色。
- **emanation reminder**：切换分身位置时的**一次性自解释**。**不是 epoch 内的 bucket**，也**不是每轮 message**。拓扑上它是**切分整个上下文的锚点**，必须 100% 是 epoch 刷新前的上一条。从零创建时的位置：**memory 之后、epoch 之前**。它和 epoch 一起构建、一起注入，但顺序不能混。
- **emanation epoch**：emanation session 自己的 observer + buckets + baseline 构建；覆盖 ego fork seed 里带的 ego epoch。它只在两个时点由 session 内部构建/注入：
  a. 新建 emanation session（含 fork）首次插入；
  b. context 超限、调用过一次 compaction 之后，重建的表面。

### 当前实现的缺口

- `EmanationSession` 有 `with_epoch_context(key, provider)` 和 `epoch_payload()`，但 `__aenter__` 创建/attach 后**从未注入 epoch**；`inject_epoch` 是公开接口，且全仓无人调用。上一版把它公开、照抄 ego，是错的。
- `inject_epoch` 应从公开面移除；epoch 注入归 session 内部。`compact` 可以对外暴露被调用，但**什么时候触发归 session**，并且必须有兜底（阈值/turn 预算；compact 失败记日志继续，不能卡死 loop）。
- **plugin 协议要加槽**：`dsh_plugin/index.ts` 的 `buildMomentFrame` 当前顺序是 memory → epoch → notices → context；reminder 需要 memory → reminder → epoch，不能复用 `notices`（notices 在 epoch 后）。所以 `EmanationInjectPayload` 需要一个新的 reminder/switch 槽。`待定`：槽名、content 类型（string[] 还是 content blocks）。

## 3. first commit：先 fork，再 commit；ref 指向新 session（他）

- 顺序：`new_session(anchor=ego_anchor)` **真正 fork 完成** → 拿到新 session 的 id + fork 边界 anchor → 写第一个 commit。
- 第一个 commit 的 `ref` 必须是 **fork 完成后的新 session 对应的 anchor**，不是 ego 的 `_anchor_turn`。
- owner 独立 + 来源声明；memento 不认父子关系，接受。
- 当前 `_commit_open` 没有 `ref`，只把 ego 的 `fork_turn` 塞进 metadata；step commit 的 `ref` 已用新 session id + `run.turn`（这部分是对的）。`_create_payload` 的 `source={ego session, 0..anchor.turn}` 是 fork 的来源，不是 commit 的 ref。
- `待定`：新 session 的 anchor 精确形状（turn / seq），由 session 在 `__aenter__` 后暴露（如 `fork_anchor`）。

## 4. action 级 anchor：走 interpreter 的 task_context（他选；我推步骤）

- 目标：ego 调 deep_reasoning 时拿到**当前 action** 的 anchor（in-flight turn + 当前 tool step），据此 fork 出目标 session。不能用 `EgoState.turn`（最后完成的 turn），否则 fork 落到上一轮。
- 选 `task_context`，不走全局 `EgoState`。理由：`Shell.interpreter(task_context=...)` 会把 dict **复制进每个 `CommandTask.context`**，是 per-action 快照；`EgoState` 是全局单值，同一 assistant 消息多个 tool call 并行时会串。
- 链路：
  `_run.py` 的 tool-call handler（手里有 `tool_call_event`: turn / step / callId）
  → articulator 携带 typed context
  → action 用它赋值给 interpreter
  → interpreter 可能补自己的特殊字段（如 `interpreter_id`）
  → `CommandTask.context` → `ChannelCtx.get_task_context()` 可读。
- **typed dict 必须在正确位置定义，不能是脏 dict**：放在 Dolores 界别下的关键类型（例如 `ghosts/dolores/action_context.py` 的 `ActionContext`/`DoloresActionContext`），ego 与 emanation runtime 共用，位置要好找。core 只携带 `dict[str, Any]`，不依赖 Dolores 类型；约定一个 key 放 typed dict（如 `"dolores"`），interpreter 自己的字段另放。
- 当前缺口：`Action`/`Articulator` 没有 context 字段；`MindflowInShell._run_interpreter_with_action` 不传 `task_context`；`EgoState` 有 `session_id` / `turn` / `turn_in_flight`，没有 `step`。
- 步骤会很长：typed dict → articulator/action 携带 → ego builder → interpreter 传递 + 补字段 → command accessor → fork 使用。

## 5. input 协议（他 + 我推）

- wire 动作只有 `inject` / `steer`；instance 方法同名；runtime 按 `kind/name` 直达；instance 看不到 action。
- `inject` = session pre-step，不开 turn；`steer` = 开一个 turn，结果作为 output。
- `interrupt` 不进 input 协议，单独走 mindflow interrupt / runtime 方法。

## 6. commit 协议（他 + 我推）

- final answer 提交，channel 不提交；channel 上加 commit 能力不做。
- 我推：final answer 直接输出 commit message 格式（`step(<name>): <title>` + body），loop 用 `CommitMessage.parse(strict=True)` 校验 op/target；不合法注入 correction 重跑同一 step；连续两次失败暂停（不 archive，等下一次 step/rewind）。
- 先 commit 再 yield output：状态在 branch，output 只是通知；ego 的 `wait_next` 丢掉 final answer 不影响 cursor，loop 推动状态机。

## 7. kinds 扩展入口（他）

- 源码留在 `kinds/`；ghost home 建 `DOLORES/emanations/openbox.py`（或 official），**绝对路径**星号导入：
  `from ghoshell_moss.ghosts.dolores.emanation.kinds.openbox import *`
- 源树里 `kinds/openbox.py` 作为显式聚合点（`from .deep_reasoning import deep_reasoning`，以后每加一个 kind 加一行）。

## 8. 待定清单

- reminder 的 wire 槽名 / content 类型；
- typed dict 的精确字段与文件位置；
- compaction 的触发阈值与兜底；
- 新 session anchor 的精确形状（turn / seq）；
- per-kind ego channel 是否保留（当前 `make_ego_channel` 仍成立；全局 `EmanationsConfig` 的 whitelist/blacklist 在其上过滤）。

## 9. 已落地（D28 凌晨）

- `DoloresActionContext` 落在 `ghoshell_moss/ghosts/dolores/action_context.py`，key 为
  `dolores.action`；字段 `session_id / turn / step / seq / call_id`；`read_action_context` 做校验读取；
  从 `ghoshell_moss.ghosts.dolores` 包导出。
- ego 侧两个来源：流式 CTML 用首个 `assistant/chunk` 信封的 `turn / step / seq`；无 delta 的整段回退
  用 `tool/call` 的 `turn / step / seq`。context 交给 `thinking.articulator(context=...)`，mindflow
  已把它复制进每个 `CommandTask.context`。
- 单测：reader 契约 + 流式/整段两条路径到达 articulator。Dolores 套件（排除 3 个旧 emanation 测试）
  426 passed；唯一 fail 是 `test_meta` 的 `make_ego_channel` 改名未落，与 action context 无关。
- 尚未切换 consumer：`deep_reasoning.start` 仍走 `EgoState` 的 `_ego_anchor`；等 emanation 基础层
  与 fork/epoch 那一轮一起改。
