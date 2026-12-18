---
name: nodes
description: 我专用的节点 — 人机交互面 / 让我的行为可被理解
budget: 500
pins:
- label: nodes
  verb: frontmatter
  arguments:
    path: "*/NODE.md"
    keys: [name, description]
    limit: 30
  description: 这个家里现有的节点（每个 NODE.md 的名字与一句话）
---

# Nodes

这个目录是我（ghost）**专用的节点**：用来和人交互的、让我的行为可以被理解的面。
每个节点一个目录 `<name>/`，入口是它的 `NODE.md`（manifest：name / description / category /
exec / run 方式）；节点代码、页面、测试都在各自目录里。

将来对内观做图形界面，也从这个目录出发。

治理与运行方式见 `AGENTS.md`（各节点有自己约定的，从它自己的目录里读）。
