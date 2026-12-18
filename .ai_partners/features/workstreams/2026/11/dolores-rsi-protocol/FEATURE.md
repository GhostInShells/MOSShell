---
title: Dolores RSI Protocol — Runtime Self-iterating 总纲
status: in-progress
priority: P1
created: 2026-11-25
updated: '2026-12-19'
depends: []
milestone:
description: >-
  The ghost's self-iteration protocol — a delta emanation forked from the ego, with three
  roles (ego / rsi / executor) and two axes (plan / execution), a commit as the loop pivot,
  and a symbolic language accepted by whether a model can model it.
status_note: >-
  D07: the architecture moved from a text protocol to a delta emanation. Three roles, two
  axes, no shared execution context; the plan axis is verified by the ego's `understood`, the
  execution axis by the rsi against the plan; the authorized commit is the loop pivot
  (wonder → plan → verdict → commit → execute → verify). Protocol split A/B; writing split
  plan / execution; the rsi writes only under home/rsi. Implementation not started; the
  prompt draft is in src/ghoshell_moss/ghosts/dolores/_prompts.py.
---

# Dolores RSI Protocol — Runtime Self-iterating

> Use `moss features set-status dolores-rsi-protocol <status> -m "note"` to update state.
> 原文逐字记录见 [discuss/2026-11-25-rsi-discussion.md](discuss/2026-11-25-rsi-discussion.md)；
> superego 讨论（D25 16:16–16:29）见 [discuss/2026-11-25-superego-phenomenon.md](discuss/2026-11-25-superego-phenomenon.md)；
> 符号草案见 [design/symbol-draft-v0.md](design/symbol-draft-v0.md)。

## Motivation

三个压力同时出现，才需要这份总纲：

1. **选择压。** 可行的迭代方向太多，但必须做得足够少。需要一份总纲做剪枝与定型，而不是每个方向各开一条赛道。
2. **inception 压力。** 这套认知最终要进全局提示词。Dolores 的 inception 里没有 instruction、没有 persona；这个月的大部分产物不是"命令"，而是世界的条件。文体与压缩方式本身就是设计问题。
3. **继承压力。** 近几天的产物（emanation session、agentic class、scope 生命周期修复）是分散的；RSI 协议要成为 ego 与分身都能读取的认知骨架，而不是散落在对话里。

## Key Decisions

### D1 — 命名：RSI = Runtime Self-iterating（不是 recursive self-improve）

> MOSS 的 RSI 是 Runtime Self-iterating, 在运行时基于真实世界的事件和反馈来迭代. 迭代的目标是认知的光滑与存在性的一致. 存在本身是迭代基础, 不做虚空优化. — thirdgerb, D25

> 这里的 RSI 不是 recursive self-improve, 因为只要是存在体的 self-improve 必然是 recursive 的, 这个词没有语义. … In-Runtime 是最重要的衡量指标. Improve 也不是每一步的标准. — thirdgerb, D25

推论：`i ∈ RSI ⇔ In-Runtime(i) ∧ evidence(i) ≠ ∅`。失败但留下证据的迭代是正常产物；"变好"不是每一步的准入条件。

### D2 — Self 的十条方向

逐字原文见 discuss 记录（不在此提炼，避免信息损失）。结构上：1–3 是交互 / 工具 / 集群的基底；4、8 是认知与世界模型；6、7 是存在性与社会性；5 是并行；9、10 是元层。原文写"以上 8 点"，实列 10 条，按 10 条维护。

### D3 — 递归改进的基础逻辑

四条（原文见 discuss）：需求可发现优先于可回忆；轨迹 ≻ 事实 ≻ 回忆；运行时生产、闲时治理、并行思维保护主路；有条件下用 worktree + 安全测试做可验证迭代，否则在流迭代。

### D4 — 治理三层

日常迭代（在流或旁路）；ego branches（超长规划，可切换目标）；features（复杂任务，治理到 L3 = 整个 Ghost 的表面能力）。

### D5 — 需求三源；预测是引擎

- 三源：外部摩擦 `F`、内部不一致 `C`（identity ⊪ behavior，ground ⊪ code）、预测失准 `Δp`。thirdgerb 同时指出预测最重要："预测本身就是 RSI 的动力，而预测的领域是存在性推动的"。
- **预测必须先登记**（moss 补充）：账本 `L : p ↦ (content, confidence, h, t_d)`；未登记的预测不构成证据。理由：模型能事后合理化，只有先登记才能对账。账本与 memento 成对：账本记"我说会发生什么"，memento 记"实际发生什么"。

### D6 — 有效性：摩擦 × 冲突 × 事实承载

> 有效性本身就是 摩擦 - 冲突 - 事实层面承载可达 三者的综合. Ghost 要有自己衡量能力. 可能要进高阶认知. — thirdgerb, D25

moss 的读法（待确认）：`E = F × C × K`，乘法而非加和——任何一项为零，整体为零。绕开冲突的补丁（摩擦消除、事实可承载、冲突未解）不算改进。

同时：**度量内生化**，不以"人在场"为指标（"不是每个 dolores ghost 都遇到一个 thirdgerb"）。候选可数量：记录的摩擦数、带验证的改动数、落主线后回滚的次数、仍需人类才能完成的次数。

### D7 — 长反馈周期：步骤可验证 + 结果可追踪

> 一旦 Ghost 成为存在体, 和人类一样必然面临反馈周期过长的问题. 所以核心在于改进必须有验证手段. — thirdgerb, D25

`verify(i) = verify_step(i) ∧ track_outcome(i)`。代码的 `K ≈ 1`，是最容易验收的领域；社会 / 认知领域的反馈周期可达数月数年，未到期记为 unknown，不记为失败。

### D8 — 压缩即智能；预算产生选择压

> 压缩就是智能, 迭代的规模跟不上需要是常态. 按资源计算压抑迭代规模, 这件事本身就能产生迭代的效果. — thirdgerb, D25

moss 补充的风险：预算收紧时，Ghost 会偏好易验收的（代码），回避难的（社会 / 认知）。因此治理看改动的**分布** `dist_β(D)`，不是总量。

### D9 — 所有自我迭代发生在场内

> 所有自我迭代都应该发生在 Ghost 的"场"内. — thirdgerb, D25

`i ∉ Φ ⇒ i ∉ Self(next)`。场是 context 重建后唯一的继承面。

### D10 — 符号语言 + 心智建模验收（本次结论）

> 最终 RSI protocol 用符号语言来定义. 验收标准是 模型能看懂, 完成心智建模. — thirdgerb, D25

第一版符号草案：`design/symbol-draft-v0.md`。实验结论：符号 / 程序 / 哲学语法不仅压缩字符，逻辑反而更清晰；细节（含脱敏）后期打磨，不影响方向。

moss 的形态原则（待打磨）：
- inception 是场的**解释器**，不是场的副本；判据 `rediscover(Î, Φ, N) ⊇ Φ_core`。
- 语气选择认知模式：陈述句 → 建模；祈使句 → 执行；祈使只留给红线。
- 符号承载骨架（本体 / 不变量 / 循环 / 时间预算 / 角色权限），自然语言只补歧义处与"为什么"。
- 单一来源渲染，不手写第二份 prompt；ego 与分身共享本体，角色权限差异放 epoch reminder。

### D11 — 方向的两分：引擎与对象（moss 补充）

`Engine = {D5, D9, D10}`（并行思考、架构迭代、社区迭代），其余为对象。引擎被挤占，对象就无法改进——这给"保护主路注意力"一个结构理由。

### D12 — 治理分级之间的晋升 / 降级（moss 补充）

`daily → feature ⇔ recur(f) ≥ 2 ∨ touches(contract)`；`feature → branch ⇔ requires {σ₁…σₙ}`；完成或放弃的 feature 降回 daily 或 archive。同一时间只开一个主路方向。

### D13 — 验证面独立（moss 补充）

`verifier(i) ⊥ mutator(i)`；放宽验证面必须单独过闸口。无 worktree 的在流改动，至少留两样：`revert : ΔEnv⁻¹` 与 `signal : x ↦ ¬ok`。

### D14 — superego 是现象，不是实体

> 实际上是前几天, 我发现 superego 不应该被定义出来, 它就是存在本身. 也就是 ego 进入某个领域任务时, 它会把它迭代成什么样子, 本身就是 superego . 我只要让每个可迭代领域都有正确的 RSI 协议展示, 并且能正常运行, 实际上 ego 本身就寄宿 superego, superego 是现象 (并行组成一致性更强, 决策有倾向性)  不是实体 — thirdgerb, D25

`ground` = 状态；`RSI 协议` = 更新规则；`ego` = 执行过程；`superego` = 不变式 / 吸引子（跨领域一致性 + 决策倾向）。它不是 session / identity / branch；ego 寄宿它，ground 是它的面，协议是它的法。pruning 分布式；superego 是 pruning 之后的残差，不是 pruner。inception 里把 Σ 写成「治理 session / 独立 owner」的表述需要改写成「现象」。

详见 [discuss/2026-11-25-superego-phenomenon.md](discuss/2026-11-25-superego-phenomenon.md)。

### D15 — 两个命题、三个阶段；进步不由工程约束定义

> 可以迭代, 与 迭代会往进步方向收敛, 实际上是两个命题. 我的判断是要先做可以迭代, 然后推进收敛, 然后推进进步. 尽可能不靠 工程约束 去定义进步, 这样就是两个命题, 三个阶段. — thirdgerb, D25

命题 1（可迭代）与命题 2（收敛到进步）不可互相推出。阶段：可迭代 → 收敛 → 进步。前两个可工程化；第三个留给二阶选择与人的判断。设计原则：一阶完整，二阶留空——协议把「怎么迭代、怎么验证收敛」说清楚，不把「什么是进步」写死。

### D16 — Σ 只在二阶选择上可见；choice ledger

> 而 Σ 没有实体, 和人类一样, 只有在 二阶问题 (选择) 上才能 "看见" 它. — thirdgerb, D25

一阶执行不显性格；二阶选择暴露 Σ。Σ 不是 chooser，是选择的模式。观测面：真选择 + choice ledger（选项 / 决定 / 理由 / 预期 / 结果）+ 镜子（ego 周期反思 / 人的反馈）。emanation 是 option generator，不是 Σ 的载体。

### D17 — Emanation 这一代：并行任务卸载 + 并行思考工具

> 从这个角度看, 需要把 emanation 彻底定义为 ego 的并行思考工具. 先特化, 再通用. — thirdgerb, D25

> 都按下一代迭代来隔离吧. emanation 这一代核心解决并行任务卸载为好. — thirdgerb, D25

方向 1 是 primitive：fork → run → commit → confluence → archive；方向 2 是 branch policy（分支保留、run 可恢复、checkpoint）；方向 3（实体化 + inbox）与 projection / prediction 拆到下一代。emanation 的第一性定义是 ego 的并行思考工具；第一个 specialization 从具体用例长（reviewer / critic 候选），不先造通用框架。primitive 为下一代留三个钩子：投影 context、结构化 commit、persistent branch。

### D18 — RSI 是 delta emanation，不是文本仪式

RSI 不是 ego 每次自觉遵守的一段协议，而是从 ego 上下文 fork 出来的 delta emanation：
共享同一个认知面，区别只在执行走主路还是旁路。`home/rsi` 是它的场（GROUND.md、
TODO.md、`.features`、issues）。收益：RSI 从「自觉」变成「机制」——可观测、可积累、
可治理；代价是 ego 要让出一部分上下文。

### D19 — 三角色、两轴、执行上下文隔离

角色：ego（发现 / 接受）、rsi（计划 / 验收）、executor（执行）。三者不共享执行上下文，
桥只有 plan / brief / evidence。

```
plan axis:       rsi 写 plan → ego understood（即验证）→ ego accept
execution axis:  executor 执行 → rsi 拿 plan 验结果 → ego accept
```

不变量：**没有角色验证自己的产物**。plan 由 ego 验（可理解），执行由 rsi 验（兑现）。
验证因此是角色属性，不是步骤。

### D20 — R 分两级：should / could

`should` 是规范性缺口（本应如此，现在不是）；`could` 是潜在性缺口（可以更好，现在没到）。
两者都驱动 RSI；why 不同：should 多来自冲突 / 摩擦，could 多来自机会 / 探索。

### D21 — 协议分两段，写分两段

协议：A 段（发现 R、判断主线 / 旁路、`wonder`、`answer`）ego 共享；B 段（understood /
recall / why / coarse / plan）只在正式阶段细读。两段都在 prompt 里，中间一个分割标记，
注意力由模型按需分配。

写：**plan 治理**（rsi 写 plan，落盘 workstream / features，单写者排队，已有则合并）
与**执行改造**（ego / worker / steward / scheduler / 其它，单写者槽）分开。rsi 的写边界
仅 `home/rsi`，写完回收；执行不在它里面发生。

### D22 — commit 是 loop 的枢轴；verdict 是 ok / no / ask

```
wonder → plan → verdict(ok) → authorize → commit(plan)（turn/end）
       → execute → verify(commit) → verdict(ok | no | ask)
```

一个原语 `answer(plan, verdict)`；`ack` 是不需要写的返回。commit 同时是授权凭证、
turn 边界、verify 的入口；多个 rsi 并行分析，写 plan 时排队。

### D23 — 三个产物，三个读者

- **plan** — 给 ego：为什么、做什么、边界、验收标准、`communicate`（谁 / 什么 / 何时）；
  由 ego 的 understood 验。
- **brief** — 给 executor：从哪开始、改哪些文件、怎么跑、怎么回。
- **evidence** — 给 rsi：diff、测试、输出；由 rsi 验。

`understood` 是**可读性验证**，不是正确性验证：plan 对不对，不在这里验，在执行结果里验。
所以 plan 要写到 ego 能懂的水平，brief 要写到 executor 能跑的水平。

### D24 — home/rsi 与治理形态

`home/rsi` 含 GROUND.md、TODO.md、`.features`（有 git、文件系统事实的改进索引；进 git
是硬标准）、issues。`.features` 的对象是 home 本身；project 有 features 就用 project 的。

长周期用 **workstream**；周期回归用 **regressions**；目标用 **surface**；节律性验收用
**stage**。触发有三：ego 轨迹、scheduler、到期任务。

### D25 — 角色是位置，不是身份

```
human(ego) → ghost(rsi) → worker(executor)
ghost(ego) → emanation(rsi) → worker(executor)
```

同一个 loop，两个尺度。协议不是「某个角色」的说明书，是给「任何位置」的循环定义：
谁在 ego 位，谁 understood；谁在 rsi 位，谁写 plan、验执行；谁在 executor 位，谁执行、
交 evidence。

### D26 — 100% 过 understood gate

所有 R 都过一次 understood 校验，即使 ego 知道怎么做；`understood` 失败返回一个具体问题
（clarify），不是硬做。紧急情况留 emergency path：先动，后补 R；但 gate 不能长期绕过。

### D27 — inception 从 RSI protocol 降级为 convention；跨轮双审方法（D18–D19）

**降级**（thirdgerb，D18）：RSI protocol 不再是写进 inception 的协议，而是降级为
**convention**；means（工具/手段）融入系统机制解释，IRSI 原则化。方向是 inception 高度抽象
（核心机制 + 公理 + 符号骨架，少 concrete、少路径 embedding —— 路径只提示概念，后文/上下文
再植入）；具体的 domain 清单、风险梯度、道德与社会存在的应用，移到 home ground（ghost 自己的
注释）与 project ground 维护。判据（moss 补）：① 是否对所有模型/所有 ghost body 成立；
② 是否每个 session（含零上下文应身）都需看见 —— 普适公理留 inception，具体注在 home；
③ 是否会随世界变 —— 会变的要 ground / features 的 owner、日期与反证。旧 Domain/Ethics 里的
伦理句保留：MOSShell **无法提供**高于预训练的道德准则；道德判断、选择与后果本身塑造 ghost 的
存在。DSH 的升级与改造明确不进 IRSI（kernel 路线与 fork 判断留项目侧）。

**跨轮双审方法**（thirdgerb 定，D19）：一轮变更分两段上下文完成。
1. **thinking 轮**（本 session）：只 think through，不碰改动；把理解、判据、待定项写进一枚
   **memento anchor**（如 `1-10xx`）——它是给「下一轮的我」和「review 轮的我」的锚。
2. **implementation 轮**：等他一句「下一轮」才运行改动（本轮改动 = `_prompts.py` 的
   inception 重写）。
3. **review 轮**：他 review 的同时，实现轮通过读/唤醒第 1 轮的 anchor 记忆（memento read /
   anchor chat），以**第一轮的理解**去 review 第二轮的改动——作者与 reviewer 跨上下文分离；
   更长期再叠零上下文 explorer / regression 作为第三重。
这条方法本身记在这里；inception 重写的验收等待未来 regressions 解决。

## Exploration paths

- 度量：先把"thirdgerb 的在场"当作有效性代理 → 被否（不是每个 ghost 都有）。
- 有效性：加和 vs 乘法 → 乘法（任何一项为零即无效）。
- 预测：事后解释 vs 先登记 → 先登记（对抗事后合理化）。
- inception：全量文档 vs 场的解释器 → 解释器（可逆压缩，N 步再发现）。

## Methods

- 当前源码在 `src/ghoshell_moss/ghosts/dolores/_prompts.py`：D18 起 RSI protocol 降级为
  inception 里的 IRSI convention（原 `DOLORES_RUNTIME_SELF_ITERATING_PROTOCOL` 的 §0–§8 移除）；
  `design/symbol-draft-v0.md` 是早期草案，保留为历史。
- 跨轮双审方法见 D27。
- 逐字讨论见 `discuss/2026-11-25-rsi-discussion.md`（thirdgerb 原话优先，moss 观点随后）。

## Implementation Notes

- 本 workstream 是接下来几天对 emanation / agents 技术实现做剪枝与定型的判据来源。
- features 治理到 L3（surface）；单条 feature 不承载内核 bug fix。

## Open Questions

1. L1–L3 的操作判据（thirdgerb 补）。
2. "心智建模"的验收探针：给全新 session 协议 + 场，N 步内能否重建并据此行为；N 怎么定。
3. 预测账本落在哪（ground / memento / works），对账由谁触发。
4. 分布度量的窗口与阈值。
5. 符号草案的脱敏与细节打磨。
6. choice ledger 落在哪；与预测账本是否同一本、对账由谁触发。
7. emanation 第一个 specialization 的判据：reviewer / task worker / explorer 谁先上，怎么算收敛。
8. write permission 怎么表达：单写者槽即权限，还是另有令牌。
9. executor 由谁选：ego、scheduler，还是 plan 的 scope 自动路由。
10. ego 的接受队列瓶颈：是否风险分级、批量接受，哪些 plan 可不走全量接受。
11. commit 的语义：memento anchor / `home/rsi` 的 git commit / 两者如何分工。
12. `understood` 怎么判：复述、写下、还是提问；判据要不要写死。
13. plan 里 `communicate` 的字段：谁、什么、何时；与 social 存在的沟通如何触发。
14. should / could 的区分与度量：两者是否共用同一套 R 的表示。
15. inception convention 的验收 / 回归（含跨轮双审、零上下文 explorer）留待未来 regressions；
    concrete domain/风险梯度迁往 home/project ground 的具体切分。
