---
title: Mosshell Beta4
status: in-progress
# priority: importance within the current stage (iteration cycle) — not development urgency
priority: P1
created: 2026-12-24
updated: 2026-12-24
depends: []
milestone:
description: >-
  发布 0.1.0b4 测试版：把 ghoshell-dolores-kernel 发上 PyPI、给 ghoshell-moss 加
  [dolores] extra，并在 Docker 里走一遍全新安装验收；只做测试，不改主仓库 surface / README。
---

# Mosshell Beta4

> Use `moss features set-status mosshell-beta4 <status> -m "note"` to update state.

## Motivation

第一次把 `ghoshell-dolores-kernel`（fork dsh + 内置三插件 + 协议 skill）放进正式安装链路：
新环境 `pip install ghoshell-moss[dolores]==0.1.0b4` 就能装齐 MOSS + dsh 引擎 + kernel，
Dolores 启动时自动用 bundled runtime。本次只做**测试版**：不改主仓库 README / surface，
只动打包元数据、kernel 仓库、测试容器。

## 状态勘察（2026-12-24 18:30）

- PyPI：`ghoshell-moss` 已发到 `0.1.0b3`（2026-10-21），本次应为 **`0.1.0b4`**；
  `ghoshell-dsh` 只有 `0.1.0.dev0`（2026-12-22）；kernel 两个发行名都还没上过 PyPI。
- `ghoshell-dolores-kernel` 新仓库已建：`git@github.com:GhostInShells/ghoshell-dolores-kernel.git`，
  `main` 目前只有 `LICENSE`（commit `ae343fd`）。本地 fork 在
  `packages/ghoshell-dolores-kernel`（分支 `moss-fork`，HEAD `bac72973`，基线
  `dsh-v0.2.2-rc.1`，含 upstream 完整历史 138M + 未跟踪的 node_modules/dist）。
- kernel 两 wheel 的版本由 fork `package.json` `version`（`0.2.2-rc.1`）经
  `scripts/build-python-release.py` 转 PEP 440 → `0.2.2rc1`；该脚本只认
  `alpha|beta|rc.N` 预发布段，`dev1` 暂不支持（要扩脚本成 `0.2.2rc1.dev1`，或改 `-rc.2`）。
  SDK wheel 的 metadata 会 pin `ghoshell-dolores-kernel-runtime-bin==同版本`。
- **关键发现**：PyPI 的 `ghoshell-dsh 0.1.0.dev0`（2026-12-22，owner 已被 thirdgerb 改回）
  是“被合作方用带未合并改动的源码提前发布”的版本：相对我们的 HEAD 差 4 个文件，其中
  `v0_2_0/launcher.py` 多了 `_startup_state()` / `_reject_occupied_port()`（Windows 端口占用
  预检 + 启动失败诊断，`import socket`、`IS_WINDOWS`），三份 skill sample.py 仍保留
  `DSH_WEB_NO_OPEN=1`；且基于 12-23 之前的树（无 `DSH_WEB_OPEN`、无 kernel seam）。
  无恶意迹象（只是 launcher 多了一段加固代码），但不能当作我们的正式发布。
  全新安装时旧 `resolve_dsh_binary()` 不会去探测 kernel →
  - (a) 连 `ghoshell-dsh` 也从我们的树 bump 发一版（变四个包，推荐，顺便让旧 dev0 退场）；
  - (b) 把「kernel bundled runtime 优先」上移到 `ghoshell_moss.deepseek_harness.v0_2_0`
    的 MOSS 侧 wrapper，维持三个包。（待 thirdgerb 确认）
- 已产 wheel 仅 `macosx_14_0_arm64`（mac arm64）。macOS Docker 是 **Linux** 容器 →
  Docker 验收前必须有 **linux-arm64**（或 linux-x64）runtime wheel；上游构建链支持
  5 平台（linux-x64/arm64、macos-arm64/x64、win-x64，native runner）。
- fork 推送前 secret 扫描：已跟踪文件无 `.env`，无真 key（4 个测试 fixture 命中假值）。

## 计划（待 thirdgerb 拍板项标注）

1. **kernel 仓库**：把 fork 推去新仓库（建议 squash 成单个 commit / 或保留历史，待定；
   推送前清理未跟踪产物，避免上游 workflows 在私有仓库触发）。
2. **版本与封装**：
   - `ghoshell-moss` → `0.1.0b4`；加 extra `dolores = ["ghoshell-moss[host,dsh]",
     "ghoshell-dolores-kernel"]`（组成/版本范围待定）；不改 README/surface。
   - kernel fork 版本 → `0.2.2-rc.1.dev1`（扩 `build-python-release.py`）或 `-rc.2`。
   - `ghoshell-dsh` 是否也 bump 发布（见上 (a)/(b)）。
3. **Linux wheel**：补 `linux-arm64`（Docker 默认）runtime wheel（CI runner 或本地
   Linux 容器构建）；顺带看 linux-x64 是否一起。
4. **Docker 测试容器**：主仓库新目录（位置待定，如 `docker/test-install/`）：
   `python:3.12-slim` + `pip install ghoshell-moss[dolores]==0.1.0b4` + smoke
   （import kernel → `resolve_dsh_binary` 命中 bundled → `--profile web --dump-config`
   见三插件行 → 最小 `DshSession` 单轮）。
5. **手动 publish（thirdgerb）**：建议顺序 runtime-bin → kernel SDK → (ghoshell-dsh) →
   ghoshell-moss；发完在 Docker 跑第 4 条。
6. **专用 kernel node**（可后置）：`nodes/dsh-hives/dolores-kernel`，直接用 bundled runtime
   起 dsh + agent_swarm，降低测试成本；dsh_hive 保持对任意 dsh 构建中立。

## Design Index

- kernel 源码/fork：`packages/ghoshell-dolores-kernel`（独立仓库，主仓库已 gitignore）
- kernel 报告：`packages/ghoshell-dolores-kernel/INTEGRATION.md`
- explorer 调研 desk：`.moss/ghosts/moss/.memento/explorer/branches/b16/ground/`

## Key Decisions（2026-12-24 18:40 定，moss 判断，thirdgerb 委托）

- **本次不发 README / surface 改动**；只做打包元数据、extra、kernel 仓库、wheel 与 Docker 验收。
- **kernel 不随主仓库入库**（独立私有 GitHub repo `GhostInShells/ghoshell-dolores-kernel` + PyPI wheel）。
  repo 说明（thirdgerb 写）："The reasoning kernel for MOSShell ghost prototype Dolores and
  maintain by moss the ghost"；这段时间用 thirdgerb 的 PyPI 帐号维护发布。
- **kernel 仓库推送**：压成**单个 initial commit** 推到 `main`（不带上游历史 / workflows；
  LICENSE 已有），推送前复核 secret scan。**push 与 publish 由 thirdgerb 操作，moss 通过
  terminal 节点一步步教他敲**（凭据归人）。
- **kernel 版本**：`scripts/build-python-release.py` 扩 `.devN` 支持 → fork `package.json`
  设 `0.2.2-rc.1.dev1` → 两 wheel 版本 `0.2.2rc1.dev1`，SDK pin runtime 同版。
- **ghoshell-dsh 也重发**：bump `0.1.0.dev1`，从我们自己的树 build；先（thirdgerb 在 PyPI）
  yank 掉被别家 fork 项目误发的 `0.1.0.dev0`；不采纳其 launcher 本地改动。
- **ghoshell-moss**：bump `0.1.0b4`；extra `dolores = ["ghoshell-moss[host,dsh]",
  "ghoshell-dolores-kernel==0.2.2rc1.dev1"]`（测试期 exact pin，后续再放宽）。
- **Linux wheel**：Docker 验收前提。优先用新 kernel 仓库的 GitHub Actions（ubuntu-24.04-arm
  native runner）只构建 `node24-linux-arm64`；本地 Linux 容器构建作为备选。同时 macOS arm64 本地已能构建。
- **Docker 测试容器放主仓库**（建议 `docker/test-install/`）：`python:3.12-slim` +
  `pip install ghoshell-moss[dolores]==0.1.0b4` + smoke（import kernel、resolve bundled runtime、
  `--profile web --dump-config` 见三插件、最小 `DshSession` 单轮）。
- **发布顺序（thirdgerb 手动）**：ghoshell-dsh dev1 → kernel runtime-bin → kernel SDK →
  ghoshell-moss b4 → Docker 验收。
- 先重启一次 ghost（不 replan）让新代码生效（delta 协议 / kernel seam 等），再继续本 workstream。

### Kernel dsh 版本冻结（2026-12-24，thirdgerb 决定）

- **kernel 不再追 dsh 上游版本**：bundled kernel 冻结在 dsh `0.2.2-rc.1` 基线，只保证编译与运行
  正常，不再随 dsh 升级重新 fork。理由：dsh 越来越产品化（UI 插件 / client modules / telemetry /
  office / desktop），每次升级都变重；kernel 的职责是确定性的 runtime，不应继承上游产品面。
- **需要 dsh 能力时走 dsh hive + 外部 dsh**：Ghost 通过 dsh hive 启动环境中的 dsh，兼容性统一
  收在 `ghoshell_dsh` 这一层持续维护，不反向拖拽 kernel 升级。
- **边界约束**：
  - kernel home 与外部 dsh 的 `DSH_HOME` / sessions 保持隔离（dsh session format 只迁移、不降级）。
  - “冻结”指不追上游，不代表放弃可重建：fork 单 commit、`pnpm-lock.yaml`、build 脚本与 wheel
    hash 需长期可复现。
  - `ghoshell_dsh` 只承诺明确的版本区间（如 0.2.x），保留针对外部 dsh 的小块版本测试。

## Exploration paths

## Methods

- 本地构建 kernel wheel：
  `python scripts/build-python-release.py --package sdk|runtime --output-dir dist-python ...`
  （版本来自 `package.json`；runtime 需先用 `dist-exe` 里的对应平台 exe）。
- 新仓库已可 SSH clone（`git ls-remote` 返回 `main=ae343fd`）。

## Implementation Notes

- Docker 验收 = linux wheel 的硬约束：不要只发 macos wheel 就进 Docker。
- 发布后 `ghoshell-dsh` 的版本兼容要回归：`ghoshell-moss b4` 与 PyPI 上旧
  `ghoshell-dsh 0.1.0.dev0` 的接口是否一致。
- **web boot 修复（2026-12-24）**：bundled `@local/ghoshell-dsh-bridge/client.js` 的
  `__ModuleLoader__` 注册 id 误写为 `@local/ghoshell-dsh`，导致 web 启动时 bridge entry 未激活
  （home 配置无关，`.dsh` 里旧的 `@local` 副本已由 `_retire_installed_bundles` 清理）。已在
  fork 工作树修正 id、重打并安装 macos-arm64 runtime wheel，headless Chromium 实测 boot 通过
  （仅余已知的 office-to-pdf / libreoffice-kit 非致命告警）。fork 内改动未提交，待 moss the Ghost
  接手处理 fork 的提交 / 发布。
