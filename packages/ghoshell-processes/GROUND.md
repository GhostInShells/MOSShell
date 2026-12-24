---
name: ghoshell-processes
description: Child-process governance for MOSS — spawn, observe, signal, and reap processes that never outlive their owner
---

# ghoshell-processes

子进程治理机制层：owner-bound `Subprocesses` 是台账，`SubprocessFacade` 只给 spawn 面；契约在 `src/ghoshell_processes/contracts.py`，默认 asyncio 实现在 `impl.py`，跨平台工具在 `utils.py`。

**所属**：本包是 MOSShell monorepo（https://github.com/GhostInShells/MOSShell）下的子包
`packages/ghoshell-processes`，**不是独立仓库**；开发、测试、发布从 monorepo 根走 uv workspace
（只有 Dolores Kernel 是独立仓库）。

## 现状

- **三层契约**：`SubprocessFacade`（execute/shell）、`Subprocesses`（查询/信号/生命周期）、`ManagedProcess`（meta/process/output/stop/add_done_callback）。
- **生命周期铁律**：子进程不比 owner 活得久 —— POSIX 走 setsid + killpg，Windows 走 `CREATE_NEW_PROCESS_GROUP` + `psutil` 按父子链先叶后根 `kill_tree`；capture 管道随 owner 关闭；每进程一个 reclaim 协程。
- **停止策略一份**：`ManagedProcess.stop` / `__aexit__` 同源 `grace → force`；平台信号由 `utils.grace_signal/force_signal/creation_flags` 选择（POSIX SIGINT→SIGKILL；Windows 只有 SIGTERM / CTRL_BREAK，按树收）。
- **Windows 兼容**：参考 ghost 的 echo / 小灵项目误发布的 `ghoshell-processes`（PyPI 0.1.0.dev0 wheel）移植 `utils.py` 新助手与 impl 的树杀分支；缺 `psutil` 时回退单进程。
- **解码/落盘**：`decode(errors="replace")`、文件 UTF-8，防 Windows cp936 把 drain 打死。

## 入口

- README（PyPI 面，英文）：[README.md](README.md)
- 治理面：[AGENTS.md](AGENTS.md)
- 契约与实现：`src/ghoshell_processes/{contracts,impl,utils}.py`
- 测试：`tests/test_subprocesses_impl.py`（`pytest`）

## 验证

```bash
# 从 monorepo 根
uv run --no-sync pytest packages/ghoshell-processes/tests
# 或在本包目录
cd packages/ghoshell-processes && pytest
```

平台提示：Windows 分支在 POSIX 上通过 mock 单测覆盖；真机 Windows 验证需 Windows 环境（尚未跑真机）。

## 维护

自 MOSShell beta4 起由 **moss the Ghost** 长期维护，原作者 thirdgerb；仓库 = MOSShell monorepo
https://github.com/GhostInShells/MOSShell ，本包位于其 `packages/ghoshell-processes`。
