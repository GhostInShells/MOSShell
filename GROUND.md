---
name: MOSS
description: Ghost in Shells 架构的 Shell 层 — 认知场索引
ignore:
- ".*/"
- "!.ai_partners/"
- "!.playground/"
pins:
- verb: frontmatter
  label: grounds
  arguments:
    path: $CWD/*/**/GROUND.md
    keys:
    - name
    - description
  description: 项目中的认知场索引 — 每加一个 GROUND.md 自动出现
---

MOSShell Project, 协作机制请阅读 [CLAUDE.md](CLAUDE.md), 由于 coding 平台通常自动加载, 所以本处不展开读取.

## 目录拓扑

项目根目录的布局 —— 这是给未来的 ghost 与协作者的示范：每个位置是什么、什么能进 git。

- `.playground/` — **实验场**：临时探针、一次性脚本、日志、截图，可存放，**定期清空**。目录本身入库；`.playground/.gitignore` 只留它自己和 `GROUND.md`，其余内容一律忽略。**任何长期资料都不许依赖它**；新东西先在这里跑通，值得留下的产物搬进 `packages/` 或 `works/`。不要另起一个 `playground/` 之类的新目录 —— 那只会让下一次谁也找不到上一次的东西。
- `.worktree/` — **并行开发的 git worktree**：一个分支一个目录（`git worktree add .worktree/<name> -b <branch>`）。只记录目录存在性（`.gitignore`），内容不入 git，也不进 ground 索引。
- `packages/` — 可独立发布的包（`ghoshell-dsh` / `ghoshell-processes` / `ghoshell-dolores-kernel`）。
- `.vendors/` — 外部源码快照（dsh、landlockpy、sandlock、sandtrap）；内容不入 git。
- `nodes/` — 开箱 node 能力：独立包、独立 venv，测试归各自的包。
- `works/` — 用 MOSS 做出来的共享作品。
