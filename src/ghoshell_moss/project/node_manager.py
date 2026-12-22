"""
ProjectNodeManager — NodeManager 的只读 inventory 实现.

扫描治理域领地内的 NODE.md 声明, 只回答 "领地里可以拉起什么".
不拉起、不杀灭、不持有任何运行时状态.
"""
import asyncio
import logging
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Callable

import psutil

from ghoshell_moss.core.blueprint.cell import (
    CellRuntimeInfo, DuplicatedError, ExecSpec, MatchPattern, NodeLauncher,
    NodeManager, NodeManifest, NodeProbeError, ProjectRelativePath, CellAddress,
)
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.contracts.subprocesses import (
    CaptureSpec, ManagedProcess, ProcessMeta, SubprocessFacade,
)

__all__ = ['ProjectNodeManager']

_KILL_GRACE_SECONDS = 3.0
"""SIGTERM → wait → SIGKILL 的宽限窗口, kill/prune 共用."""

_DEFAULT_PROBE_TIMEOUT = 30.0
"""NODE.md 未声明 ``check.timeout`` 时的兜底上限.

探针是 spawn 咽喉上唯一必须 await 的启动闸门: 它挂死就钉住整条 bringup 链路.
声明了 ``check`` 却忘了写 ``timeout`` 不等于承诺无限期等待 — 需要更慢的探针在
NODE.md 里抬高 ``check.timeout``.
"""


class ProjectNodeManager(NodeManager):
    """扫描指定目录集合, 生成 project-relative 路径到 NodeManifest 的字典视图."""

    # 扫描时跳过的目录名 (常见非 cell 目录, 减少无谓 IO).
    _SKIP_DIRS: set[str] = {'__pycache__', 'node_modules'}

    def __init__(
            self,
            env: Environment,
            node_dirs: list[Path],
            subprocesses: SubprocessFacade | None = None,
            logger: logging.Logger | None = None,
    ):
        self._env = env
        # 默认扫描根目录集合. list_nodes(paths=...) 可 override.
        self._node_dirs = node_dirs
        self._cache: dict[ProjectRelativePath, NodeManifest] | None = None
        self._subprocesses = subprocesses
        self._logger: logging.Logger = logger or logging.getLogger(__name__)
        self._aliases_index: dict[str, int] = {}
        self._address_to_alias: dict[str, str] = {}

    def _validate_cell_alias(self, alias: str) -> None:
        if not re.fullmatch(r'^[a-zA-Z_][a-zA-Z0-9_]*$', alias):
            raise ValueError(
                f"alias {alias!r} is not a valid channel name "
                f"(pattern ^[a-zA-Z_][a-zA-Z0-9_]*$)"
            )
        if '__' in alias:
            raise ValueError(
                f"alias {alias!r} must not contain '__' "
                f"(reserved for normalized addresses)"
            )

    def _resolve_alias(self, manifest: NodeManifest, alias: str | None) -> str:
        # 有值取值, 无值用 node name; 统一 channel-name-safe 归一化 (node name
        # 走 CellNamePattern, 允许 -/. 但 channel name 不允许).
        base = alias if alias is not None else manifest.name
        base = base.replace('-', '_').replace('.', '_')
        self._validate_cell_alias(base)
        return base

    def mint_alias(self, base: str, *, singleton: bool = False) -> str:
        """签发一个 cell 的 mesh 挂载名 (branch name).

        命名契约是外部承诺 —— 模型按名字找能力, 所以名字必须可预期:

        - 非单例可并存 → 同 base 单调后缀 ``_2`` / ``_3``, **永不复用**; 下游 (proxy
          缓存 / signal 去重 / transcript 引用) 不必处理"名字换了主人"。
        - 单例同时只有一个活实例 (锁保证) → base 空着就把**裸名**还给新实例, 让"能力
          位置"跨重启稳定: 模型记的是名字, 不是 pid。

        调用方须在 spawn 成功后把 ``address → alias`` 记进 ``record_spawned`` ——
        本方法的"空 / 占"判定依赖那张活账 (``_address_to_alias``)。
        """
        # 安全闸门: 名字单调、不复用, 下游不必查"名字被复用"的副作用 (见 docstring)。
        #
        # 单例是这条规矩的**例外**, 而且例外得有理: singleton 锁保证同时只有一个活着的
        # 实例, 所以 base 空着的时候, 那不是"名字被复用", 是"这个名字本来就归它" ——
        # 没有第二个主人可混淆. 反过来, 单例若也涨后缀, 每重启一次名字就换一次, 而一个
        # **能力位置**必须跨重启稳定: 模型记的是名字, 不是 pid.
        if singleton and base not in self._address_to_alias.values():
            # 顺手把 base 的单调计数推过 0: 非单例后缀逻辑只读 _aliases_index (不看活账),
            # 若单例占了裸名却不留痕, 同名非单例随后又会发一次裸名 → 两个活 cell 同名.
            # 两本账独立会各说各话, 这里让"裸名被占"在单调轴上留一个痕迹.
            if self._aliases_index.get(base, 0) == 0:
                self._aliases_index[base] = 1
            return base
        n = self._aliases_index.get(base, 0)
        self._aliases_index[base] = n + 1
        return base if n == 0 else f'{base}_{n + 1}'

    def record_spawned(
            self, address: CellAddress, process: ManagedProcess, alias: str,
    ) -> None:
        """Public-internal: 由 spawn_node 调用, 也被测试用来驱动命名契约.

        命名契约("空 / 占")读的就是这本活账, 所以它需要一个不依赖真起进程就能写的入口.
        """
        self._address_to_alias[address] = alias

        def _dispose(_) -> None:
            self._address_to_alias.pop(address, None)

        process.add_done_callback(_dispose)

    def spawned_nodes(self) -> dict[CellAddress, str]:
        return dict(self._address_to_alias)

    @property
    def subprocesses(self) -> SubprocessFacade:
        from ghoshell_moss.core.subprocesses import SubprocessesImpl
        if self._subprocesses is None:
            self._subprocesses = SubprocessesImpl(cwd=self._env.project_path)
        return self._subprocesses

    def list_nodes(
            self,
            refresh: bool = True,
            *,
            paths: list[Path] | None = None,
            installed: bool | None = None,
            include: list[MatchPattern] | None = None,
            exclude: list[MatchPattern] | None = None,
    ) -> dict[ProjectRelativePath, NodeManifest]:
        # paths 显式给定 → override, 不写缓存 (缓存只服务默认根目录集合).
        # 默认路径下的 refresh 才刷缓存.
        if paths is not None:
            scanned = self._scan(paths)
        else:
            if refresh or self._cache is None:
                self._cache = self._scan(self._node_dirs)
            scanned = self._cache.copy()

        # installed=None → 全部返回 (含未安装, 让 CLI 能提示 INSTALL.md 路径, WW-5 故事 3).
        if installed is not None:
            scanned = {k: v for k, v in scanned.items() if v.installed is installed}
        if include or exclude:
            scanned = dict(self.match_nodes(scanned, include=include, exclude=exclude))
        return scanned

    def get_node(self, relative_path: str | Path) -> NodeManifest | None:
        relative_path = str(relative_path)
        path = self._env.project_path / relative_path
        if path.is_dir():
            return NodeManifest.read_from_directory(path)
        return None

    def get_node_launcher(self, relative_path: str | Path) -> NodeLauncher | None:
        # 薄组合: manifest 反查 → 装 launcher (build_node + dump_cell_env + argv 解析
        # 全部在 NodeLauncher.from_manifest 内). launcher 消费者 (Subprocesses.execute)
        # 负责起进程 + 回填 pid/pgid.
        manifest = self.get_node(relative_path)
        if manifest is None:
            return None
        return NodeLauncher.from_manifest(self._env, manifest)

    def resolve_node(self, target: str | Path) -> NodeManifest:
        """解析 target → NodeManifest.

        相对路径相对 project root 解析并绝对化; NODE.md 直接读; 目录找目录下 NODE.md;
        脚本 NodeManifest.from_script 向上认亲.
        """
        if not isinstance(target, Path):
            target = Path(target)
        path = target.expanduser()
        if not path.is_absolute():
            path = (Path(self._env.project_path) / path).resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"node target path {target!r} does not exist "
                f"(resolved to {path}). Check the path or provide a valid target."
            )
        if path.is_dir():
            manifest = NodeManifest.read_from_directory(path)
            if manifest is None:
                raise LookupError(
                    f"no {NodeManifest.MANIFEST_FILENAME} found in {path}. "
                    f"Either add NODE.md or point to a script file directly."
                )
            return manifest
        if path.name == NodeManifest.MANIFEST_FILENAME:
            return NodeManifest.read_from_file(path)
        return NodeManifest.from_script(path)

    def _scan(self, roots: list[Path]) -> dict[ProjectRelativePath, NodeManifest]:
        result: dict[ProjectRelativePath, NodeManifest] = {}
        project_root = self._env.project_path
        for root in roots:
            if not root.is_dir():
                continue
            self._walk(root, project_root, result)
        return result

    def _walk(
            self,
            directory: Path,
            project_root: Path,
            result: dict[ProjectRelativePath, NodeManifest],
    ) -> None:
        for entry in sorted(directory.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name.startswith('.') or entry.name in self._SKIP_DIRS:
                continue
            node_md = entry / NodeManifest.MANIFEST_FILENAME
            if node_md.is_file():
                try:
                    manifest = NodeManifest.read_from_file(node_md)
                except Exception:
                    manifest = None
                if manifest is not None:
                    relative = str(entry.relative_to(project_root))
                    result[relative] = manifest
                    continue  # node 目录内部不再递归 (一个目录一个身份锚)
            self._walk(entry, project_root, result)

    async def spawn_node(
            self,
            manifest: NodeManifest,
            *,
            extra_env: dict[str, str] | None = None,
            extra_args: list[str] | None = None,
            capture: Callable[[CellRuntimeInfo], CaptureSpec] | None = None,
            alias: str | None = None,
            uid: str | None = None,
    ) -> tuple[CellRuntimeInfo, ManagedProcess]:
        """
        拉起一个 node cell — spawn 咽喉 (唯一入口).

        uid: pin the cell's uid so a caller that pre-built the launcher (e.g. to print
        launch debug before spawning) prints the same address the child actually gets.
        None = a fresh random uid.

        只做: installed 校验 → NodeLauncher 打包 → probe 闸门 (manifest.check) →
        singleton 预检 (read-only is_locked, 撞锁抛 DuplicatedError) → 写第一笔账本
        (身份 uid, pid/pgid 占位 0) → Subprocesses.execute 拉起.
        不做: 持有 singleton 锁 / 账本清理 / pid·pgid 回填 — 归 child
        enter_cell_lifecycle (锁归其 fast-fail 争抢, 退出删账 + 回填).

        extra_args: extra argv tokens appended after the declared ``exec.args``.
        Append-only; ``exec.args`` is never replaced. The pre-launch probe does
        not receive them.

        capture: 可选 factory, 传打包后的 CellRuntimeInfo 返回 CaptureSpec (落盘路径可用
        runtime.address). None = 不捕获 (继承终端).

        probe (manifest.check) 失败抛 NodeProbeError; singleton 撞锁抛 DuplicatedError;
        返回 (runtime, managed).
        """
        if not manifest.installed:
            install_path = Path(manifest.file).parent / NodeManifest.INSTALL_FILENAME
            raise RuntimeError(
                f"node {manifest.name!r} not installed. See {install_path} for install steps."
            )
        launcher = NodeLauncher.from_manifest(self._env, manifest, uid=uid)
        while launcher.runtime.address in self._address_to_alias:
            # 6 位 uid 撞上已活 cell 的 address (概率极低), 重新生成.
            launcher = NodeLauncher.from_manifest(self._env, manifest)
        if extra_args:
            launcher.run.extend(extra_args)

        broken = await self._run_probe(manifest, launcher)
        if broken is not None:
            raise NodeProbeError(broken)

        # singleton 预检 (唯一咽喉的同步判定): 拉起前 read-only probe, 撞锁即
        # DuplicatedError 同步抛给调用方 (matrix.run_node / CLI run 都能感知).
        # 锁仍归 child enter_cell_lifecycle fast-fail 持有 — 本处 is_locked 是
        # read-only (flock-ex-nb then release), 不持有锁, 并发窗口暂接受 (FEATURE).
        if manifest.singleton:
            probe = self._env.workspace.lock(launcher.runtime.locker_name())
            if probe.is_locked():
                raise DuplicatedError(
                    f"singleton cell {launcher.runtime.cell.fullname!r} lock "
                    f"{launcher.runtime.locker_name()!r} held by another process; "
                    f"a live instance already exists."
                )

        # 命名权威在 spawn 侧: 有值取值、无值 node name, mint 出最终 alias (含重名
        # 后缀) 随第一笔账本落盘 (本地 trace, 不参与网络身份). 名字单调不复用 — 见 mint_alias;
        # 单例是例外 (同时只有一个, 空着就把名字还给它).
        final_alias = self.mint_alias(
            self._resolve_alias(manifest, alias), singleton=bool(manifest.singleton),
        )
        launcher.runtime.alias = final_alias

        # 启动方先写账单 (单写记账第一笔): 写 launcher.runtime (uid/address/cell),
        # pid/pgid 先占位 0 — node 启动时 discover_this_node 从账本读回身份,
        # 避免 fallback build_cell_from_node 重新生成 uid 造成父/子身份发散.
        await asyncio.to_thread(
            launcher.runtime.write_to_runtime_dir,
            self._env.cell_runtimes_dir,
        )

        child_env = dict(launcher.env)
        if manifest.exec.env:
            child_env.update(manifest.exec.env)
        if extra_env:
            child_env.update(extra_env)

        capture_spec = capture(launcher.runtime) if capture is not None else None

        managed = await self.subprocesses.execute(
            *launcher.run,
            name=f'cell:{manifest.name}',
            description=manifest.description or f'node cell {manifest.name}',
            cwd=Path(launcher.runtime.cell.home),
            extra_env=child_env,
            with_os_env=False,  # launcher.env 已包含必要 env
            capture=capture_spec,
        )
        # 记录本进程 spawn 的 address → alias (mesh channel 据此判 branch name).
        # 进程退出时经 done callback 移除.
        self.record_spawned(launcher.runtime.address, managed, final_alias)

        # 观察垫 (2026-08-29): 这里**故意不**注册 spawn 后的清账回调.
        #
        # 账本 = spawner 写第一笔 (上面, 身份 uid) + node enter_cell_lifecycle 回填
        # pid/pgid + 退出删 + 抢锁. 非优雅退出 (crash / kill -9) 时 node 的 finally 不执行,
        # 账本残留为 stale 记录. 这份残留是**保留的**:
        #   1. cell uid 每次 spawn 动态生成, 死文件是这个实例 crash 的唯一可追溯痕迹
        #      (pid / start_time / cell), 清掉就断了"它为什么死"的诊断入口.
        #   2. 反复 crash 目前不存在 — jobs 已移除, node 开启 / 关闭都是 ghost 意图,
        #      无自动 respawn, 死文件只来自真 crash, 频率低.
        #   3. 清账逻辑一旦存在, "错误退出"就没有验证点 (stale 文件本身是 debug 证据).
        #
        # 清理交由 host 启动 / 退出 (clear_cell_runtimes) + CLI prune 手动清. 若未来出现
        # "同 fullname 反复 crash 累积 stale 账本", 再在 spawn 时补一个只查本 fullname 的
        # done callback (不做全目录轮询).
        return launcher.runtime, managed

    async def _run_probe(
            self,
            manifest: NodeManifest,
            launcher: NodeLauncher,
    ) -> str | None:
        """跑 manifest.check 探针 — 返回 broken reason (str) 或 None (通过).

        探针是独立进程, 语言无关, 目标零配合 (不逼对方走到 Matrix.__aenter__).
        只用 exit code: 0 → 通过; nonzero → 携带 stderr (或 stdout) 作为 broken reason.
        不发明 ready 状态机, 不加 CellRuntimeInfo 字段 (§ FEATURE node-lifecycle probe).

        check.timeout 声明超时: 探针在限时内不退出即判 broken 并终止其进程组, 避免
        挂死探针钉住 bringup task / 泄漏子进程. 未声明时走 _DEFAULT_PROBE_TIMEOUT —
        探针永远有界, 忘了写 timeout 不等于放弃防御.
        """
        check = manifest.check
        if check is None:
            return None

        argv = self._probe_argv(check)
        probe_env = dict(launcher.env)
        if check.env:
            probe_env.update(check.env)

        managed = await self.subprocesses.execute(
            *argv,
            name=f'probe:{manifest.name}',
            description=f'pre-launch probe for {manifest.name}',
            cwd=manifest.cwd,
            extra_env=probe_env,
            with_os_env=False,
            capture=CaptureSpec(buffer_lines=200),
        )
        timeout = check.timeout if check.timeout is not None else _DEFAULT_PROBE_TIMEOUT
        try:
            meta = await asyncio.wait_for(
                self._await_exit(managed), timeout=timeout,
            )
        except asyncio.TimeoutError:
            self._terminate_probe(managed)
            ceiling = '' if check.timeout is not None else ' (default ceiling)'
            return f'probe timed out after {timeout}s{ceiling}'
        if meta.exit_code == 0:
            return None
        stderr = stdout = ''
        if managed.output is not None:
            stderr = (managed.output.stderr() or '').strip()
            stdout = (managed.output.stdout() or '').strip()
        reason = stderr or stdout
        return reason or f'probe exited with code {meta.exit_code}'

    def _terminate_probe(self, managed: ManagedProcess) -> None:
        """超时兜底终止探针进程组 — 覆盖 start_new_session 后的未分离子孙进程.

        正常路径探针自行退出, 不走到这里; 只处理"声明了 timeout 且超时"的挂死探针.
        """
        meta = managed.meta
        try:
            if meta.pgid:
                self.subprocesses.killpg(meta.pgid, signal.SIGKILL)
            elif meta.pid:
                self.subprocesses.kill(meta.pid)
        except Exception:
            self._logger.exception(
                "failed to kill probe %s (pid=%s)", meta.name, meta.pid,
            )

    @staticmethod
    def _probe_argv(check: ExecSpec) -> list[str]:
        argv = []
        command = check.command
        if command:
            if command == 'python':
                command = sys.executable
            argv.append(command)
        argv.extend(check.arguments)
        return argv

    @staticmethod
    async def _await_exit(managed: ManagedProcess) -> ProcessMeta:
        """等子进程退出并返回其 meta — 规避 reclaim 协程尚未更新 exit_code 的竞态.

        add_done_callback 在 fire_exit (exit_code 已更新) 时触发, 故以其为序.
        """
        fut = asyncio.get_running_loop().create_future()

        def _cb(m: ProcessMeta) -> None:
            if not fut.done():
                fut.set_result(m)

        managed.add_done_callback(_cb)
        return await fut

    # -- runtime 治理: 读账本 / 杀 / 清孤儿 -- #

    def list_runtimes(self) -> list[CellRuntimeInfo]:
        return list(CellRuntimeInfo.iter_runtime_info(self._env.cell_runtimes_dir))

    def get_runtime(self, address: str) -> CellRuntimeInfo | None:
        return CellRuntimeInfo.read_from_runtime_dir(self._env.cell_runtimes_dir, address)

    def kill_cell(self, address: str, *, force: bool = False) -> bool:
        """终止一个 cell 进程 (SIGTERM → grace → SIGKILL) 并清账本.

        账本里没有 = 不属本地治理域, 无操作 (False); 有 = 终止尝试 + 清账 (True).
        """
        info = self.get_runtime(address)
        if info is None:
            return False
        self._terminate(info, force=force)
        info.delete_invalid(self._env.cell_runtimes_dir)
        return True

    @staticmethod
    def is_self_or_ancestor(pid: int) -> bool:
        """True when ``pid`` is this process or one of its ancestors.

        A host cell on that chain is the ghost that started us; pruning or
        killing it would shut down our own shell. This is a hard floor: no flag
        may override it.
        """
        if pid <= 0:
            return False
        if pid == os.getpid():
            return True
        try:
            return pid in {parent.pid for parent in psutil.Process().parents()}
        except psutil.Error:
            return False

    def prune(
            self,
            *,
            keep_alive: bool = False,
            force: bool = False,
            force_host: bool = False,
    ) -> tuple[int, int, int]:
        """清孤儿 runtime 账本. 返回 (removed, killed, skipped).

        默认 kill 活着的孤儿 (它们持有 singleton 锁); keep_alive=True 只删死账本.

        活着的 host 默认跳过——它是 ghost 自己的进程, 误杀等于自杀。祖先链上的
        host 无论 force_host 如何都跳过; force_host 只能杀不是祖先的 host。
        死掉的 host 账本照常清理: 没有进程可杀, 只清条目。
        """
        removed = killed = skipped = 0
        for info in self.list_runtimes():
            is_host = info.cell.role == "host"
            if info.is_alive():
                if is_host and self.is_self_or_ancestor(info.pid):
                    skipped += 1
                    continue
                if is_host and not force_host:
                    skipped += 1
                    continue
                if keep_alive:
                    skipped += 1
                    continue
                self._terminate(info, force=force)
                killed += 1
            info.delete_invalid(self._env.cell_runtimes_dir)
            removed += 1
        return removed, killed, skipped

    @staticmethod
    def _signal_target(info: CellRuntimeInfo) -> tuple[str, int] | None:
        """pick 信号目标: pgid (进程组) 优先, 无则 pid, 再无则 None.

        pgid 覆盖 start_new_session 后的整棵子孙树; in-process cell (host/ghost,
        pgid=0) 不能杀继承的 shell 组, 只能落到 pid.
        """
        if info.pgid > 0:
            return 'pgid', info.pgid
        if info.pid > 0:
            return 'pid', info.pid
        return None

    @staticmethod
    def _send_signal(target: tuple[str, int], sig: int) -> bool:
        """向解析出的目标发信号. 目标已消失返回 False."""
        kind, target_id = target
        try:
            if kind == 'pgid':
                os.killpg(target_id, sig)
            else:
                os.kill(target_id, sig)
            return True
        except ProcessLookupError:
            return False

    @classmethod
    def _terminate(cls, info: CellRuntimeInfo, *, force: bool) -> None:
        """SIGTERM + 短 grace → SIGKILL; force=True 直接 SIGKILL."""
        target = cls._signal_target(info)
        if target is None:
            return
        if force:
            cls._send_signal(target, signal.SIGKILL)
            return
        if not cls._send_signal(target, signal.SIGTERM):
            return
        deadline = time.time() + _KILL_GRACE_SECONDS
        while time.time() < deadline:
            if not cls._send_signal(target, 0):  # signal 0 = liveness probe
                return
            time.sleep(0.1)
        cls._send_signal(target, signal.SIGKILL)
