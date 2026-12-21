---
created: 2026-12-21
depends: []
description: MOSS 自己的 system 类 node：把一个 features 目录变成 channel + 一台可视化仪器 （戴森球 = features：点面板看详情，页面上可调命令）。
milestone: null
priority: P2
status: completed
status_note: node is live and in daily use; content-first surface, refresh button
  (keeps filter/selection), selected named notice — only small tweaks left; closed
  2026-12-21
title: Features Node
updated: '2026-12-21'
---

# Features Node

> Use `moss features set-status features-node <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

features 系统目前只有 CLI（`moss features …`），而且它的核心逻辑已经在
`ghoshell_moss.core.codex.features` 里内存可调用。把任意一个 features 目录起成一个
**常驻 node**：channel 给模型用（verbs 对齐 CLI），web 面给人看——戴森球（恒星 = workspace，
球壳晶格 = workstream，按状态着色）、点面板看详情、页面上直接调命令（草案见 file_editor
thread `features-node`，D21 与 thirdgerb 对齐）。

同时清理旧的测试 node：`.moss/system_test_nodes/` 整批删除（保留 `voice_echo_probe`，AEC 实测
还在用），新类别放 project 根 `nodes/system/` —— MOSS 自己的 system 类 node，不再叫 test。

## Design Index

- 草案与开放问题：见 D21 讨论（file_editor thread `features-node`，未落盘）。

## Key Decisions

- **D1 位置（2026-12-21，thirdgerb）**：node 放 project 根 `nodes/system/features`；类别叫
  `system` 不叫 `system_test`——「以后就不是 test 了」。
- **D2 数据层**：channel verbs 直接调 `ghoshell_moss.core.codex.features` 的内存函数
  （`list_features` / `get_feature` / `list_stages` / `list_regressions` / `count_statuses` /
  `create_feature` / `update_feature_status`），CLI 只是壳。
- **D3 目录指定**：按目录启动实例（`--dir <features 目录>`），可多实例。
- **D4 可视化**：复用 `.ai_partners/features/workstreams/2026/10/dsh-agent-swarm/design/visual-language/examples/L1-swarm/planning/index.html`
  的戴森球原型（04）；数据来自 features core，详情打开 FEATURE.md 与目录文件，页面上的命令走
  signal 回来确认（同 decision_tree 模式）。

## Exploration paths

（空）

## Methods

（空）

## Implementation Notes

（空）