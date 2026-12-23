---
title: Stage3 Marathon
status: draft
# priority: importance within the current stage (iteration cycle) — not development urgency
priority: P2
created: 2026-12-23
updated: 2026-12-23
depends: []
milestone:
description: >-
  Stage 3 验收马拉松：统筹 stage3 的验收与大规模应身并行开发；先约定规则、画大图面（ideas 图），再高速推进。
---

# Stage3 Marathon

> Use `moss features set-status stage3-marathon <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.
> 执行流水账：[EXECUTION.md](EXECUTION.md) · 待办：[TODO.md](TODO.md)（ego 维护；只记关键节点，不是 commit 日志）

## Motivation

Stage 3 收尾前的一次大规模并行开发验收：此前没有真正试过让多个应身并行开发，这次的核心目标是 concurrent mind，并顺手把迭代的拓扑搭起来；验收的重点仍围绕 Stage 3 —— 每天真用 MOSS，把约定的能力落成应用级功能。

## Design Index

- 大图面（拓扑）: `nodes/thought/ideas/ideas/stage3-marathon/`（ideas 组 `stage3-marathon`，本地，不入库）
- 设计文档索引: [design/README.md](design/README.md)（概念图从 ideas 图导出，本地留存，不入库）
- 正式开发推进的项目 / 目录由 ideas 图维护，不在本文件里列；小型开发不要改这个 FEATURE，只在自己分配到的目录里做。

落点规则（我们共同定的，不是 ideas 图定的）：
- `.playground/` 本身被 gitignore，也不一定合回主仓。节点这类功能可以直接作为一个独立目录在 playground 里开发（自己的 venv，不需要 worktree），只要不污染外面；快速验证、一次性实验也放这里。
- 验证完再决定落点：节点 → 挪进 `nodes/`；要独立分发 → 自己开 git 仓库成为独立项目，主仓用 INSTALL.md 索引安装方式；需要跟主仓一起长的 → worktree（`.playground/wt-<topic>`，各自分支）；最确定性的 → 直接落代码主仓。

## Methods

- playground 里的项目能自己治理：用 moss nexus 命令行临起一个隔离的 MOSS（临时起自己），用 CLI 控制它。
- 项目目录与状态由 ideas 图维护；FEATURE 只留工作流的动机、落点规则与方法论。
- 小型开发不要来改同一个 FEATURE；在分配到的目录里迭代，设计文档放项目自己的 `.design/`（不入库，靠事实交接——ideas 看到的是入库代码，额外设计文档走 `.design/`）。本轮 100+ 命题大概率不入库，只有值得留的才在合并时迁进正式的 design 目录。
- 分派任务前先把目录拓扑治理做好：每个任务目录有 `AGENTS.md`（启动内容与目标定位的简短描述，接手后可自行改写）；不搞多套文档，核心是目录里留着可读的事实。任务目录可自做 Git 治理，只要不进主仓库；大目录要长期并行迭代时用 features。

## 应身使用策略

这一波主要用两种应身：

- **work** — 一条任务线：一个精确、具体的任务，一个房间、一个 claimed workspace；做完就关。
- **commune** — 树形分叉：适合把一个命题的注意力整个扔出去，管一个目录和一个 goal，底下可以再派 works 和子 commune。

判定：讨论后如果它适合树形分叉并行，就走 commune；如果是精确具体的任务，就走 work。

## 应身工作策略

所有应身都要了解的工作规则：

1. **不要起 ghost 的环境和节点**。需要测试真实 node 时，用 moss nexus 临起一个隔离的 MOSS。
2. **开发目录治理**：不要大量引入源代码。node 开发要读 MOSS 路径，它本身可以有独立的 uv 环境——第三方装在那里，自己只留很少的源码。
3. **不要踩脚**。可以基于 moss nexus 用 MCP / skill；涉及较大的资源占用（电脑性能、长下载等）要沟通。需要时由 ego 建一个 messagebox room，把相关应身拉进群通气；这事归 ego 维护。
4. **不要假设命令一定完成**。碰到致命或危险的技术问题就随时停下——没有人在旁边及时纠错，停下来和 human 沟通是合法且必要的。
5. **不是所有任务都是交付型**。探索/品位型的任务怎么设计要经过深思；上下文窗口会自动压缩，应身要自己按时把认知落成事实，压缩后重读这些事实还能还原、接着做。意识的压缩可以自己做。
6. **发现 MOSS 系统错误或摩擦点，立刻停下沟通**；我们可能先暂停开发任务，优先修系统——这一轮本身验收的就是并行应身系统。
7. **大块的设计和信息用 GROUND.md 交接**：应身在自己管理的目录定义 GROUND.md（这个区块的脸），告诉 ego render 它就能看到准备的事实；这个 ground 未来可能入库。

## 进度治理（ideas 图）

- 大图面 `nodes/thought/ideas/ideas/stage3-marathon/` 是管理注意力和对进度的面：领域命题和任务状态都在图上。
- 概念颜色：`draft`（灰，默认草稿）、`domain`（蓝，领域命题，状态无关）、`doing`（黄，进行中）、`done`（绿，已完成）、`blocked`（红，阻塞）。
- ego 通过维护图上的状态与 thirdgerb 对进度；流水账与 TODO 是细账。
- 批量改色可以直接改 `graph.json`（JSON），比在页面上一个个点快。

## Key Decisions

### KD1 协作推进三阶段（验收 concurrent mind）

1. **阶段一** — 严格由 thirdgerb 把控，小步尝试，证明并行开发机制撑得住；节奏完全由他协调。
2. **阶段二** — 一半任务由 ego 分配、调度；另一半由 thirdgerb 推进。部分验收和调研交给 ego，ego 只报结果，重大故障才商量。
3. **阶段三** — 1–2 个领域完全交给 ego，thirdgerb 不在场，ego 自己迭代到完，最后只呈现结果（仍可能有需修复的问题）。token 预算由人类准备；并行规模下一天约 40–50 亿 token（第一次尝试时 16 亿/天）。

### KD2 并行应身的 skill 沉淀

这轮协作过程里，围绕并行应身的大规模、小规模使用，沉淀一系列 skill 作为目标；但**不是随时入库**：先在本地迭代，周期性确认质量后再提交，没验证过的 skill 不进仓库，免得影响外部使用者。

### KD3 周期与复盘

- 时间预算一周：今天周三 → 下周三；预期三阶段目标都跑完。
- 产出目标 50–100 个（命题/功能）。
- 周期结束后做一份详细复盘，也写进这个 workstream，作为整体迭代的关键周期记录。

### KD4 全程录屏 / 直播与产出索引

- 整个周期会录屏并直播；原始视频直接发到 b 站（大概两个），不做加工。
- 有特别好的效果时，结合我们自己的能力剪短宣讲视频，由 ghost 宣讲。
- 在 ghost home 的 `works/` 下维护一个 Markdown 表格（live stream），记录直播链接与视频内容索引；这也是整个周期产出的一部分。

## Exploration paths

- 执行流水账：[EXECUTION.md](EXECUTION.md) — 只记关键节点，不是 commit 日志
- 待办：[TODO.md](TODO.md)
- 想法大图（本地）：`nodes/thought/ideas/ideas/stage3-marathon/`

## Implementation Notes

<!-- Gotchas, non-obvious behaviors, reasons for rejecting simpler alternatives. -->
