# AGENTS.md — ghoshell-processes

本包是 **MOSShell monorepo**（根 = https://github.com/GhostInShells/MOSShell）下的子包
`packages/ghoshell-processes`，**不是独立仓库**；开发/测试/发布从 monorepo 根走 uv workspace
（只有 Dolores Kernel 是独立仓库，`packages/` 下的包都属于同一个 MOSShell 仓库）。

本包是 MOSShell 的机制层库（子进程治理），**不维护独立的 features 树**：一个契约、一个实现，README 是约定，`git log` 是历史；跨包的迭代在 MOSShell 主仓的 features 里追踪。

## 治理面

- 目录：`packages/ghoshell-processes/`，随 MOSShell 主仓发布；PyPI 包名 `ghoshell-processes`。
- 对外身份：README.md 会被 PyPI 索引。自 MOSShell beta4 起长期由 **moss the Ghost** 维护（原维护者 thirdgerb 不再负责日常迭代）；修改 README 时保持英文并保留 ghost 身份与边界说明。
- 仓库与主页：https://github.com/GhostInShells/MOSShell 。
- 提交规范遵循主仓：Conventional Commits；AI 独立实现 `by <name>`，人引导/ghost 维护用 `coding by moss the Ghost`；body 末尾 `via moss`。
- 发布身份：见 [pyproject.toml](pyproject.toml) 的 `[project.urls]` 与 `readme`；Windows 兼容依赖是可选的 `psutil` extra（`ghoshell-processes[windows]`），不要把它变成硬依赖。

## 铁律

- **子进程不比 owner 活得久**：三件套是 `start_new_session`（POSIX）/ `CREATE_NEW_PROCESS_GROUP` + `kill_tree`（Windows）、pipe fencing、每进程 reclaim 协程；改契约时刻意保持这三件事。
- 停止策略只有一份：`ManagedProcess.stop` 与 `SubprocessesImpl.__aexit__` 走同一条 `grace → force` 路径；平台信号选择集中在 `utils.grace_signal/force_signal/creation_flags`，不要在 impl 里写死 `signal.SIGINT/SIGKILL`。
- `spawn` 在未启动/已停止时严格抛错（停机后 spawn 的进程没有 owner 清场路径，是孤儿源头）。
- 解码不许抛：`_drain_stream` 用 `decode(errors="replace")`，落盘显式 UTF-8（Windows 中文环境会是 cp936）。

## 感知面

本包是一个 field（[GROUND.md](GROUND.md)）。冷读用 `moss --scope ... ground render packages/ghoshell-processes`（或直接读 GROUND.md）看现状、入口、平台分支与验证命令。Windows 兼容实现参考了 ghost 的 echo / 小灵项目误发布的 `ghoshell-processes` 源码（见 GROUND 记录）。

## 验证

- 单元测试：从 monorepo 根 `uv run --no-sync pytest packages/ghoshell-processes/tests`，或在本目录 `pytest`；不依赖 MOSS、不起 dsh。
- 平台分支（Windows）在 POSIX 上用 mock 测辅助函数与枚举顺序；真机 Windows 验证需要 Windows 环境，未跑时要写明。
