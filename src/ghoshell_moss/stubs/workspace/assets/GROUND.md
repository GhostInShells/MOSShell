---
name: assets
description: 项目文件资产 — 按文件类型分区的目录树，元信息在 sidecar，索引可重建
---

# Assets

这里的文件就是资源：`assets://<host>/<相对路径>`（默认 host 是 `workspace`）。
目录树是默认拓扑，可以改。

- `audio/` — 音频：`musics/` 音乐、`sound_effects/` 音效、`voiceprints/` 声纹记录
- `images/` — 图片
- `videos/` — 视频

每层目录的 `GROUND.md` 说明这一域是什么、子拓扑怎么分；`AGENTS.md` 说明治理策略。
元信息写在文件旁的 sidecar `<文件>.json`；`.assets.idx.sqlite` 是可重建缓存；
`.moss/bin/assets` 是写元信息和扫描的工具。机制见 [AGENTS.md](AGENTS.md)。
