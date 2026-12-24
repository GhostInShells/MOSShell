# MOSShell Beta4 发布操作清单

状态见各节；**所有远端动作（push / tag / PyPI / GitHub Release）都等 thirdgerb 逐条批准后走 terminal node 执行。**

## 已完成 / 本地状态（2026-12-25 00:26）

- 主仓（branch `dev`，ahead origin/dev 49 commits，工作区干净）：
  - `0737097c` web_research 第九轮（POI 新建 / activity 流 / 翻译入库 / 布局刷新）
  - `480f9c79` screen 记录抽屉 markdown + thinking 折叠
  - `f841da20` D24/D25 journal
  - `9073f433` Beta4 README（英/中）、default 模式加 svg_works、existence/body.md、屏幕 kernel 图标、外链新标签页
  - `31cb98b1` ghoshell-dsh README/pyproject/governance（monorepo 子包）
  - `18991839` ghoshell-processes README/pyproject/governance/Windows 兼容（monorepo 子包）
  - 版本：`ghoshell-moss 0.1.0b4`、`ghoshell-dsh 0.1.0b4`、`ghoshell-processes 0.1.0b4`
  - 测试：ghoshell-processes 41 passed；ghoshell-dsh 93 passed；deepseek web_research 19 passed
  - kernel seam：`e55ec08a`（bundled kernel runtime / built-in plugins）已在主仓提交
- Dolores Kernel（独立 git 仓库 `packages/ghoshell-dolores-kernel`，branch `moss-fork`，clean）：
  - 提交 `815a9da8` 品牌布局修复、`4d00f865` governance/ground/README、`a03cb2ae` INTEGRATION + release checklist
  - `dist-python/` 三个 wheel（sdk any + runtime macos arm64 + runtime manylinux aarch64）
  - sdk `ghoshell_dolores_kernel-0.2.2rc1-py3-none-any.whl` sha256 20bbf1f4…
  - mac runtime `...-macosx_14_0_arm64.whl` sha256 5cd08a4c…（00:25 按 HEAD 重建）
  - linux runtime `...-manylinux_2_28_aarch64.whl` sha256 5e1bf4cf…（**20:05 的旧产物**：clean-HEAD 重建在容器内因缺 cc / 慢网两度失败，只差侧栏 brand CSS；发布前可接受旧产物并标注风险，或以后再补）
  - `dist-exe/` macos arm64（00:25 重建，be43db77…）与 linux arm64（20:05，340711ef…，同上风险）
- 注：commune/dolores-kernel 的 goal 在 00:40 被 ego 时间盒停止（goal failed）；三笔提交、README/AGENTS/GROUND、INTEGRATION.md §7 发布清单与重建的 mac 产物都已在本地落下，Linux arm64 重建未完成（风险见上）。
- Docker 真机验证（通过 shell 节点的 `docker` 会话，`moss-test:latest` 容器：Ubuntu 22.04 aarch64 + py3.10）：
  - 安装 kernel Linux arm64 wheels → `available: True`、`builtins: True`、skills 路径正确
  - `dsh --version` → `0.2.2-rc.1`；`DSH_HOME` 下 `dsh --profile web --dump-config` 正常输出

## A. Dolores Kernel（独立仓库，来自 INTEGRATION.md §7）

1. Review：`git -C packages/ghoshell-dolores-kernel status`（clean）、`git log --oneline dsh-v0.2.2-rc.1..moss-fork`、`git diff dsh-v0.2.2-rc.1..moss-fork`。
2. 配置远端（现在 origin 指 deepseek 上游，**要改**）：`git remote add github https://github.com/GhostInShells/ghoshell-dolores-kernel.git` 并决定 push 目标 `main`（远端现有 main 是无关初始历史 `ae343fd`，需 force-push 或建新分支+PR 合并，二选一）；`git remote -v` 核对。
3. Push：`git push -u github moss-fork:main`（或按上一步策略），核对 GitHub head = 本地 `git rev-parse HEAD`。
4. Tag：`git tag -a python-v0.2.2-rc.1 -m "Dolores Kernel 0.2.2-rc.1"` + `git push github python-v0.2.2-rc.1`；`git ls-remote --tags github` 核对。
5. PyPI：`uv publish dist-python/*.whl`（或 twine）；核对：干净 venv `pip install ghoshell-dolores-kernel ghoshell-dolores-kernel-runtime-bin`，`DSH_HOME=$(mktemp -d) dsh --profile web --dump-config | grep -E "id: (ghoshell|ghoshell-bridge|dolores-ghost-plugin)"`。
6. GitHub Release：附 `dist-python/*.whl` 与 `dist-exe/`（runtime exe + sidecars + resources，或写明构建命令），notes 取 README/INTEGRATION。

## B. MOSShell 主仓（monorepo）

1. 合并发布：处理 `dev` 与 `origin/main`（当前 dev 领先 549、main 有 1 个独有提交）→ `git checkout main && git merge dev`（或 fast-forward/rebase 方案）→ `git push origin main`；核对 GitHub head。
2. 构建：`uv build --package ghoshell-processes`、`--package ghoshell-dsh`、`--package ghoshell-moss`（产物 dist/*.whl + sdist；也可以 `python -m build`）。
3. PyPI 按依赖顺序发布：`ghoshell-processes` → `ghoshell-dsh` → `ghoshell-moss`（`uv publish` / twine；当前 PyPI 上 moss 是 0.1.0b3、dsh/processes 是 0.1.0.dev0，新版本 0.1.0b4）。
4. Tag + GitHub Release：`git tag -a v0.1.0-beta4 -m ...` + push；release notes 用 README Beta4（极简安装：`pip install "ghoshell-moss[host]"` → `moss init -c` → `DEEPSEEK_API_KEY` → 装 kernel wheels → `moss-ghost run deepseek`）。
5. 发布后验证（干净 venv）：
   ```bash
   pip install "ghoshell-moss[host]" ghoshell-dolores-kernel ghoshell-dolores-kernel-runtime-bin
   moss init -c
   export DEEPSEEK_API_KEY=...
   moss-ghost run deepseek
   ```
   Docker Linux：重跑 `.playground/beta4-docker-test.sh` 安装 PyPI 版本验证。

## C. 收尾

- 发布成功后：把 task / workstream 相关状态归档（deepseek-web-research task、beta4 workstream），journal D25 记一笔。
