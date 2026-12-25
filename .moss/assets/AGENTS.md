# Assets — 治理

- 文件是存在的真相；元信息在旁置 sidecar `<文件>.json`：
  `{"description": "...", "tags": ["..."], "extra": {...}, "kind": "..."}`。
  sidecar 跟着文件走（`mv` 一起移）；改名时把 sidecar 一起改。
- `.assets.idx.sqlite` 是 `list` / `query` 用的缓存，可删可重建；大移动后跑 `assets scan`。
- 写元信息走 `.moss/bin/assets`（不是 CTML）：
  - `assets attach <path> [--desc ...] [--tag ...] [--kind ...]` — 探测 + 写 sidecar
  - `assets note <path> [--desc ...] [--tag ...] [--extra k=v]` — 改描述 / 标签 / extra
  - `assets detach <path>` — 删 sidecar
  - `assets scan` — 重建缓存并报 attached / unattached / stale / orphans
- 没有 sidecar 的文件 = 未 attach，靠模型自己裸查；resources `list` 只列 attach 过的。
- 每个 kind 目录有自己的 `GROUND.md`（拓扑）和 `AGENTS.md`（这域 attach 什么、`extra`
  的字段约定）；不要在一级目录上统一规定所有类型的 schema。
- resources channel 只读（`list` / `read` / `query` / `help`）；`query` 是这张 sqlite 的
  只读 SQL（表 `assets`，`PRAGMA table_info(assets)` 看 schema）。
