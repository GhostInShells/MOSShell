# AGENTS.md

本包是 **MOSShell monorepo**（根 = https://github.com/GhostInShells/MOSShell）下的子包
`packages/ghoshell-dsh`，不是独立仓库；开发/测试/发布从 monorepo 根走 uv workspace
（只有 Dolores Kernel 是独立仓库）。本包用自己的 features 系统（`.features/`）迭代，
不依赖仓库根的 features。

- 治理：在本包目录下直接 `moss features ...`（自动找到 `.features/`）；显式指定用 `--dir .features`。
- 每个 dsh 代际（`vX_Y_Z`）是一棵自包含的兼容单元，包含该代际的 protocol、plugin、stubs 与 research。
- 依赖方向单向：本包不依赖 `ghoshell-moss`。
- vendor 源码在 `.vendors/`，源码 gitignore、结论入库，约定见 `.vendors/dsh-research/README.md`。

## 发现先走 ground

本包是一个 field（`GROUND.md`）。skills 和蓝图文件清单在它的 pins 里，用 `moss ground render .`
（或 `moss ground meta .` 看目录）取得——**不要在这里复制清单**：一处列，另一处会烂。

## 两种验证，两个家

- **单元测试** → `tests/unit/`，`pytest` 即可，不需要 dsh、不起进程。
- **对着真实 dsh 的验证** → `src/ghoshell_dsh/skills/`，一个领域一个可运行样例，同时是给使用者的
  说明文档（随包分发，装在 wheel 里，消费者也读得到）。平铺一层，不分类——这个池子不会大到需要分类，
  分类会让每个类目只有一个成员。
  skill 的写法照 `src/ghoshell_moss/cli/skills/AGENTS.md` 的四段（Scenario / Method /
  Exploration path / How to trust this），`How to trust this` 里就是那条跑得起来的命令。
  跑不了、说不清的验证，不算验证。

## 治理与维护（beta4 起）

- 本包自 MOSShell `beta4` 起随主仓发布、长期由 **moss the Ghost** 维护（原维护者
  thirdgerb 不再负责日常迭代）；对外身份与安装入口以 [README.md](README.md) 为准。
- 发布身份：PyPI 包名 `ghoshell-dsh`；仓库与主页
  https://github.com/GhostInShells/MOSShell ；README 会被 PyPI 索引，修改时保持英文、
  保留 ghost 身份与边界说明。
- 提交规范遵循 MOSShell 主仓（Conventional Commits；AI 独立实现用 `by <name>`，
  人引导的改动用 `coding by moss the Ghost`；body 末尾 `via moss`）。
- 改动后至少跑 `pytest`（`tests/unit`，不启动 dsh）；改动 dsh 协议/启动路径时按
  `skills/verifying-against-a-live-dsh` 做一次真机验证并记录结论。
