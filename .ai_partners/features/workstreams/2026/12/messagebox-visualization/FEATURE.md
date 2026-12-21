---
title: Messagebox Visualization
status: draft
# priority: importance within the current stage (iteration cycle) — not development urgency
priority: P2
created: 2026-12-21
updated: 2026-12-21
depends: []
milestone:
description: >-
  A system-type node that only visualizes messagebox — discovers active rooms/owners from the
  full-link topic broadcast, draws an account/room dual view plus a live message-flow animation,
  so an ordinary person can see what is happening inside a running message plane.
---

# Messagebox Visualization

> Use `moss features set-status messagebox-visualization <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

messagebox 是全链路广播的，但「正在发生什么」只有模型读得懂。thirdgerb 要一个**给普通人的
可观测界面**（不是程序员的调试面板）：大规模并行任务（commune / work / explorer / assistant）
运行时，一眼看出里面在聊什么；同时也是 messagebox 设计动机的**教学面**（地址即身份、room、
角色、广播、拉取）。

它必须是 **system 类型 node，只做可视化**：不写 store、不发消息、不建 account/view/room；
任何「发」的动作仍然只走 messagebox channel。

## Design Index

- 设计草案：[design/2026-12-21-messagebox-visualization-design.md](design/2026-12-21-messagebox-visualization-design.md)

## Key Decisions

- **只读观察者**：node 不开 `MessageBus`（那会创建 bridge/写库/注册 account）；历史与静态图读
  `messagebox.db`（`mode=ro`），实时流订阅 topic `messagebox/<namespace>`（`TopicService` 来自
  `matrix.container`）；无 topic 时退化为 DB 轮询。
- **wire model 只定义一次**：把 `project/messagebox/topic.py::_MessageTopic` 公开为
  `MessageTopic`（加 `__all__`），bridge 与 visualizer 共用同一 schema。
- **D3 式图模型**：account 节点（按地址 kind 着色）+ room 节点；owner→room 为强弹簧（owner 是
  簇的锚点），view→membership 为弱边；消息流为瞬态粒子。初始由 DB seed，新 account/room 从
  topic 事件自动发现；自写 canvas force layout（零依赖），节点过多时降级为分簇静态布局。
- **双视图 + 动画**：左栏 account / room 双视图（account 下挂 room，点 room 看聊天记录）；
  主区 canvas 图；底部文字 ticker。room 激活有视觉元素；sender→room 连线画脉冲箭头；sender
  不在图上时退化为 room 转圈。动画默认开、可开关（`prefers-reduced-motion` 默认关）。
- **channel 面只有观察动词**：`show(room, account)`、`animation(on)`；无 signal；人类动作只更新
  `selected` named notice（被动，同 features 页）。notice 给 url / data / counts / animation；
  `activity` named notice 给最近流摘要（节流）。
- **教学与可读性**：图例（account kind / room / inbox / 动效含义）+ ticker + 空态说明，普通人
  不看文档能懂「谁给哪个 room 发了什么」。

## Exploration paths

- （暂无）

## Methods

- 现状核对：`core/blueprint/message_bus.py`（account / room / view / message 模型）、
  `project/messagebox/topic.py`（wire 模型与 `TopicBridge`）、
  `project/providers/messagebox_provider.py`（ghost namespace 的 db 与 topic 名）、
  `nodes/system/features`（system node + 单文件 webview + WS surface 的范式）。
- IoC：node 用 `matrix.container.get(TopicService)` 拿 topic service；
  `Environment.discover(bootstrap=False)` 给 ghost_name / ghost_home / no_ghost。

## Implementation Notes

- 待实现；实现时按设计草案的目录形状 `nodes/system/messagebox_viewer/` 与验收场景 1–8 走。
- 验收硬判据：对 `messagebox.db` 零写入（行数 / 文件 mtime 不变），无任何写 messagebox 的端点。

## Open Questions

见设计草案 §9：目录命名、多 ghost 视图、selected 细度、角色可见性（读原始 sqlite 绕过 role
过滤）、历史深度、布局实现方式、回放、动画开关持久化、surface helper 复用。
