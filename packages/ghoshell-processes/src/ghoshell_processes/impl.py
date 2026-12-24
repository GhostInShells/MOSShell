"""Subprocesses 默认实现 — asyncio 子进程 + 输出捕获 + 生命周期治理.

契约见 ghoshell_processes.contracts.
"""

# 实现要点 (reviewer 上下文):
# - "子进程不比 owner 活得久" 三件套: start_new_session + aexit killpg /
#   capture 管道随 owner 关闭 (pipe fencing) / 每进程一个 reclaim 协程.
# - stop 信号策略只有一份: ManagedProcess.stop 经注入的 stop_fn 回到
#   本类的 _stop_managed, 与 __aexit__ 关停路径同源 (grace → force, 信号按平台选:
#   POSIX SIGINT→SIGKILL, Windows 只有 SIGTERM 可投递, 见 utils.grace_signal).
# - spawn 在未启动/已停止时严格抛错 (旧版仅 log): 停机后 spawn 出的进程
#   没有 owner 清场路径, 是孤儿源头, 必须堵死.

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TextIO

from .contracts import (
    CaptureSpec,
    ErrorInfo,
    ManagedProcess,
    ProcessMeta,
    ProcessOutput,
    Subprocesses,
)
from .utils import (
    IS_WINDOWS,
    creation_flags,
    force_signal,
    grace_signal,
)
from .utils import (
    kill_tree as _kill_tree_util,
)
from .utils import (
    killpg as _kill_process_group_util,
)

__all__ = ["Subprocesses", "SubprocessesImpl"]

_MAX_EXECUTED_HISTORY = 200
_SHUTDOWN_GRACE = 3.0


# -- 输出捕获实现 --


class _ProcessOutputImpl(ProcessOutput):
    """内存 tail 窗口 + 完整落盘文件. drain 协程持续填充."""

    def __init__(
            self,
            stdout_file: Path,
            stderr_file: Path,
            buffer_lines: int,
    ):
        self._stdout_file = stdout_file
        self._stderr_file = stderr_file
        self.buffer_lines = buffer_lines
        self.stdout_buf: list[str] = []
        self.stderr_buf: list[str] = []
        self.drain_tasks: set[asyncio.Task] = set()

    @property
    def stdout_file(self) -> Path | None:
        return self._stdout_file

    @property
    def stderr_file(self) -> Path | None:
        return self._stderr_file

    def stdout(self, *, offset: int = 0, limit: int = 0) -> str:
        return self._read_window(self.stdout_buf, offset, limit)

    def stderr(self, *, offset: int = 0, limit: int = 0) -> str:
        return self._read_window(self.stderr_buf, offset, limit)

    def _read_window(self, buf: list[str], offset: int, limit: int) -> str:
        if self.buffer_lines <= 0 or not buf:
            return ""
        window = buf[offset:]
        if limit > 0:
            window = window[:limit]
        return "".join(window)

    async def wait_drained(self) -> None:
        if self.drain_tasks:
            await asyncio.gather(*self.drain_tasks, return_exceptions=True)


# -- 富句柄实现 --


class _ManagedProcess(ManagedProcess):
    """SubprocessesImpl 的富句柄具体类 — 数据与生命周期在此内聚.

    机制层抽象 (contracts.subprocesses.ManagedProcess) 只是接口: meta/process/
    output 三份数据与 stop/回调台账的生命周期都落到 impl 侧这个对象上, 不再
    反向挂到抽象上 (曾为 _stop_impl/_on_exit_callbacks/_exit_fired 三个散装字段,
    被 contract 方法与回收循环从两侧撕扯).

    拓扑: owner (SubprocessesImpl) 拥有全部子进程, 回收检测与信号策略归 owner.
    本进程不持 owner; stop 策略闭包与 logger 经构造注入, 无父子双向引用. 回调
    台账一次性: 已 fire 后 add_done_callback 走立即 fire 且异常隔离, 与回收 fire
    同一策略.
    """

    def __init__(
            self,
            meta: ProcessMeta,
            process: asyncio.subprocess.Process,
            output: ProcessOutput | None,
            stop_fn: Callable[[float], Awaitable[None]],
            logger: logging.Logger,
    ):
        self._meta = meta
        self._process = process
        self._output = output
        self._stop_fn = stop_fn
        self._logger = logger
        self._exit_callbacks: list[Callable[[ProcessMeta], None]] = []
        self._exited = False

    @property
    def meta(self) -> ProcessMeta:
        return self._meta

    @property
    def process(self) -> asyncio.subprocess.Process:
        return self._process

    @property
    def output(self) -> ProcessOutput | None:
        return self._output

    async def stop(self, timeout: float = 5.0) -> None:
        """优雅停止: SIGINT → grace → SIGKILL (进程组), 与 owner 关停路径同源."""
        if self._process.returncode is not None:
            return
        await self._stop_fn(timeout)

    def add_done_callback(self, callback: Callable[[ProcessMeta], None]) -> None:
        """注册一次性 on-exit 回调. 已退出则立刻同步 fire, 异常隔离."""
        if self._exited:
            try:
                callback(self._meta)
            except Exception:
                self._logger.exception("on_exit callback failed")
            return
        self._exit_callbacks.append(callback)

    def fire_exit(self) -> None:
        """owner 回收入口, 每进程调用一次: 标记 exited 并顺序 fire.

        先 snapshot 再清空, 防 callback 内 re-register 引发递归.
        此后 add_done_callback 走立即 fire 路径.
        """
        callbacks = list(self._exit_callbacks)
        self._exit_callbacks.clear()
        self._exited = True
        for cb in callbacks:
            try:
                cb(self._meta)
            except Exception:
                self._logger.exception("on_exit callback failed")


# -- Subprocesses 实现 --


class SubprocessesImpl(Subprocesses):
    """契约的 asyncio 实现.

    cwd: spawn 未显式传 cwd 时的默认工作目录. None = 进程当前目录.
    """

    def __init__(
            self,
            cwd: str | Path | None = None,
            logger: logging.Logger | None = None,
    ):
        self._default_cwd = Path(cwd).resolve() if cwd else Path.cwd()
        self.logger = logger or logging.getLogger(__name__)

        self._started = False
        self._stopped = False

        self._counter: int = 0
        self._executing: dict[int, _ManagedProcess] = {}
        self._executed: list[ProcessMeta] = []
        self._tasks: set[asyncio.Task] = set()

    # -- spawn --

    async def execute(
            self,
            *args: str,
            name: str | None = None,
            description: str | None = None,
            cwd: str | Path | None = None,
            extra_env: dict[str, str] | None = None,
            capture: CaptureSpec | None = None,
            stdin: int | None = None,
            stdout: int | None = None,
            stderr: int | None = None,
            start_new_session: bool = True,
            with_os_env: bool = True,
            on_exit: Callable[[ProcessMeta], None] | None = None,
    ) -> ManagedProcess:
        if not args:
            raise ValueError("execute() requires at least one argument")
        return await self._spawn(
            exec_args=args, shell_cmd=None,
            name=name or args[0],
            description=description or "",
            cwd=cwd, extra_env=extra_env, capture=capture,
            stdin=stdin, stdout=stdout, stderr=stderr,
            start_new_session=start_new_session, with_os_env=with_os_env,
            on_exit=on_exit,
        )

    async def shell(
            self,
            cmd: str,
            *,
            name: str | None = None,
            description: str | None = None,
            cwd: str | Path | None = None,
            extra_env: dict[str, str] | None = None,
            capture: CaptureSpec | None = None,
            stdin: int | None = None,
            stdout: int | None = None,
            stderr: int | None = None,
            start_new_session: bool = True,
            with_os_env: bool = True,
            on_exit: Callable[[ProcessMeta], None] | None = None,
    ) -> ManagedProcess:
        return await self._spawn(
            exec_args=(), shell_cmd=cmd,
            name=name or cmd[:60],
            description=description or "",
            cwd=cwd, extra_env=extra_env, capture=capture,
            stdin=stdin, stdout=stdout, stderr=stderr,
            start_new_session=start_new_session, with_os_env=with_os_env,
            on_exit=on_exit,
        )

    # -- 查询 --

    def executing(self) -> dict[int, ProcessMeta]:
        return {idx: managed.meta for idx, managed in self._executing.items()}

    def get(self, index: int) -> ManagedProcess | None:
        return self._executing.get(index)

    def executed(self) -> list[ProcessMeta]:
        return list(self._executed)

    # -- 信号 --

    def kill(self, pid: int) -> ErrorInfo | None:
        try:
            os.kill(pid, force_signal())
            return None
        except ProcessLookupError:
            return None
        except PermissionError as e:
            self.logger.warning("kill(%d) denied: %s", pid, e)
            return f"kill({pid}) denied: {e}"
        except OSError as e:
            self.logger.exception("kill(%d) failed", pid)
            return f"kill({pid}) failed: {e}"

    def killpg(self, process_group: int, sig: int) -> ErrorInfo | None:
        return _kill_process_group_util(process_group, sig)

    # -- 生命周期 --

    def is_running(self) -> bool:
        return self._started and not self._stopped

    async def __aenter__(self) -> SubprocessesImpl:
        self._started = True
        self.logger.info("Subprocesses started, default_cwd=%s", self._default_cwd)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stopped = True
        self.logger.info("Subprocesses stopping — %d executing", len(self._executing))

        # grace 全体 → grace → force 全体 (进程组覆盖未分离子孙; 信号按平台选)
        for managed in list(self._executing.values()):
            if managed.process.returncode is None:
                self._signal_managed(managed)
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *(managed.process.wait()
                      for managed in self._executing.values()
                      if managed.process.returncode is None),
                    return_exceptions=True,
                ),
                timeout=_SHUTDOWN_GRACE,
            )
        except asyncio.TimeoutError:
            self.logger.warning(
                "shutdown: %d alive after grace signal, escalating",
                sum(1 for m in self._executing.values() if m.process.returncode is None),
            )
        for managed in list(self._executing.values()):
            if managed.process.returncode is None:
                self._escalate(managed)
        for managed in list(self._executing.values()):
            try:
                await managed.process.wait()
            except (ProcessLookupError, OSError):
                pass

        if self._tasks:
            self.logger.debug("shutdown: cancel %d internal tasks", len(self._tasks))
            for task in self._tasks:
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()
        self._executing.clear()
        self.logger.info("Subprocesses stopped — %d executed", len(self._executed))

    # ================================================================
    # 内部方法
    # ================================================================

    def _check_can_spawn(self) -> None:
        # 惰性启动: IoC 全局单例可能无人显式 aenter, 首次 spawn 自动进入启动态.
        if not self._started:
            self._started = True
        # 严格守卫: 停机后 spawn 的进程无人清场, 必然孤儿, 直接抛错.
        if self._stopped:
            raise RuntimeError("Subprocesses already stopped")

    def _next_index(self) -> int:
        self._counter += 1
        return self._counter

    def _resolve_cwd(self, cwd: str | Path | None) -> str:
        if cwd is None:
            return str(self._default_cwd)
        path = Path(cwd)
        if not path.is_absolute():
            path = self._default_cwd / path
        return str(path.resolve())

    @staticmethod
    def _build_env(with_os_env: bool, extra_env: dict[str, str] | None) -> dict:
        env = os.environ.copy() if with_os_env else {}
        if extra_env:
            env.update(extra_env)
        return env

    def _signal_managed(self, managed: _ManagedProcess) -> None:
        """温和收 (grace): POSIX 打进程组, Windows 按树收.

        为什么不收 sig 参数: Windows 上 grace 与 force 都是 SIGTERM (没有第二个号),
        用号来区分阶段是自欺 —— 调用方要表达的是"温和 / 强收"这个意图, 不是信号号.

        Windows 必须按树收的理由: proc.pid 可能是 `.cmd` 外壳 (DSH_BINARY 就是),
        真进程是它的孙子. 只对外壳发 SIGTERM, 外壳立刻退出、`wait()` 立刻返回,
        孙子被留下继续占着端口 —— 而且升级段永远走不到 (进程都已经"退出"了).
        """
        if IS_WINDOWS:
            _kill_tree_util(managed.process.pid, force=False)
            return
        sig = grace_signal()
        if managed.meta.pgid is not None:
            err = self.killpg(managed.meta.pgid, sig)
            if err is None:
                return
        try:
            managed.process.send_signal(sig)
        except ProcessLookupError:
            pass
        except ValueError:
            # 该平台不接受这个 sig. 收尾路径不能因此炸穿 —— 退到 terminate 语义.
            try:
                managed.process.kill()
            except ProcessLookupError:
                pass

    def _escalate(self, managed: _ManagedProcess) -> None:
        """强收 (force): POSIX 打进程组, Windows 按树强杀.

        Windows 上进程组不存在 (pgid 恒为 None), 而真进程可能是 .cmd 外壳的孙子;
        只发信号会把孙子留下, 孙子继续占着端口, 下一轮启动就连不上.
        """
        if IS_WINDOWS:
            _kill_tree_util(managed.process.pid, force=True)
            return
        if managed.meta.pgid is not None:
            err = self.killpg(managed.meta.pgid, force_signal())
            if err is None:
                return
        _kill_tree_util(managed.process.pid, force=True)

    async def _stop_managed(self, managed: _ManagedProcess, timeout: float) -> None:
        """ManagedProcess.stop 的唯一实现: grace → force (信号按平台选, 进程组优先)."""
        proc = managed.process
        if proc.returncode is not None:
            return
        self._signal_managed(managed)
        try:
            await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=timeout)
            return
        except asyncio.TimeoutError:
            pass
        if proc.returncode is None:
            self._escalate(managed)
            try:
                await proc.wait()
            except (ProcessLookupError, OSError):
                pass

    async def _spawn(
            self,
            *,
            exec_args: tuple[str, ...],
            shell_cmd: str | None,
            name: str,
            description: str,
            cwd: str | Path | None,
            extra_env: dict[str, str] | None,
            capture: CaptureSpec | None,
            stdin: int | None,
            stdout: int | None,
            stderr: int | None,
            start_new_session: bool,
            with_os_env: bool,
            on_exit: Callable[[ProcessMeta], None] | None,
    ) -> ManagedProcess:
        self._check_can_spawn()
        if capture is not None and (stdout is not None or stderr is not None):
            raise ValueError("capture and manual stdout/stderr are mutually exclusive")

        work_dir = self._resolve_cwd(cwd)
        env = self._build_env(with_os_env, extra_env)

        if capture is not None:
            stdout = asyncio.subprocess.PIPE
            stderr = asyncio.subprocess.PIPE

        if shell_cmd is not None:
            command = shell_cmd
            self.logger.debug("spawn shell: %s", command)
            proc = await asyncio.create_subprocess_shell(
                shell_cmd, cwd=work_dir, env=env,
                start_new_session=start_new_session,
                creationflags=creation_flags(),
                stdin=stdin, stdout=stdout, stderr=stderr,
            )
        else:
            command = " ".join(exec_args)
            self.logger.debug("spawn exec: %s", command)
            proc = await asyncio.create_subprocess_exec(
                *exec_args, cwd=work_dir, env=env,
                start_new_session=start_new_session,
                creationflags=creation_flags(),
                stdin=stdin, stdout=stdout, stderr=stderr,
            )
        self.logger.info("spawned [%s] pid=%d", name, proc.pid)

        index = self._next_index()

        meta = ProcessMeta(
            index=index, pid=proc.pid,
            pgid=self._get_pgid(proc.pid, start_new_session),
            command=command, name=name, description=description,
            cwd=work_dir, with_os_env=with_os_env, extra_env=extra_env or {},
            start_new_session=start_new_session,
        )

        output: _ProcessOutputImpl | None = None
        if capture is not None:
            output = self._setup_capture(proc, index, capture)

        managed = _ManagedProcess(
            meta=meta, process=proc, output=output,
            stop_fn=lambda timeout: self._stop_managed(managed, timeout),
            logger=self.logger,
        )
        self._executing[index] = managed
        self._start_reclaim(managed)

        if on_exit is not None:
            managed.add_done_callback(on_exit)
        return managed

    def _get_pgid(self, pid: int, start_new_session: bool) -> int | None:
        if not start_new_session:
            return None
        try:
            return os.getpgid(pid)
        except (OSError, AttributeError):
            # 平台不支持 (Windows) 或进程已退出
            return None

    def _setup_capture(
            self,
            proc: asyncio.subprocess.Process,
            index: int,
            capture: CaptureSpec,
    ) -> _ProcessOutputImpl:
        stdout_file = capture.stdout_file
        stderr_file = capture.stderr_file

        output = _ProcessOutputImpl(
            stdout_file=stdout_file,
            stderr_file=stderr_file,
            buffer_lines=capture.buffer_lines,
        )
        if proc.stdout:
            self._start_drain(
                proc.stdout, stdout_file, output.stdout_buf,
                capture.buffer_lines, f"stdout:{index}", output,
            )
        if proc.stderr:
            self._start_drain(
                proc.stderr, stderr_file, output.stderr_buf,
                capture.buffer_lines, f"stderr:{index}", output,
            )
        return output

    def _start_drain(
            self,
            stream: asyncio.StreamReader,
            out_file: Path,
            buffer: list[str],
            buffer_lines: int,
            label: str,
            output: _ProcessOutputImpl,
    ) -> None:
        task = asyncio.create_task(
            self._drain(stream, out_file, buffer, buffer_lines, label)
        )
        output.drain_tasks.add(task)
        self._tasks.add(task)
        task.add_done_callback(lambda t: self._tasks.discard(t))

    async def _drain(
            self,
            stream: asyncio.StreamReader,
            out_file: Path | None,
            buffer: list[str],
            buffer_lines: int,
            label: str,
    ) -> None:
        """从 stream 持续读取, 维护内存 tail 窗口; out_file 非空时同步落盘."""
        maintain_buffer = buffer_lines > 0
        try:
            if out_file is not None:
                out_file.parent.mkdir(parents=True, exist_ok=True)
                # 显式 UTF-8: Windows 上子进程写出来的字节不一定是 UTF-8 (中文环境常是
                # cp936), 落盘时再按 locale 编一次会让整条 drain 死在编码上.
                with open(out_file, "a", encoding="utf-8", errors="replace") as f:
                    await self._drain_stream(stream, f, buffer, buffer_lines, maintain_buffer)
            else:
                await self._drain_stream(stream, None, buffer, buffer_lines, maintain_buffer)
        except asyncio.CancelledError:
            pass
        except Exception:
            self.logger.warning("_drain %s error", label, exc_info=True)

    async def _drain_stream(
            self,
            stream: asyncio.StreamReader,
            f: TextIO | None,
            buffer: list[str],
            buffer_lines: int,
            maintain_buffer: bool,
    ) -> None:
        while True:
            line = await stream.readline()
            if not line:
                break
            # 解码不许抛: Windows 上子进程按 locale 写管道 (中文环境是 cp936), 严格
            # UTF-8 会在第一行非 ASCII 就 UnicodeDecodeError, 把整条 drain 打死 ——
            # buffer 截断、落盘丢尾, 而且子进程写满管道后会被阻塞.
            decoded = line.decode(errors="replace") if isinstance(line, bytes) else line
            if f is not None:
                f.write(decoded)
            if maintain_buffer:
                buffer.append(decoded)
                if len(buffer) > buffer_lines:
                    buffer.pop(0)

    def _start_reclaim(self, managed: _ManagedProcess) -> None:

        async def _reclaim():
            try:
                await managed.process.wait()
            except asyncio.CancelledError:
                # owner 关停路径: aexit 已统一发信号, 这里只兜底等待
                if managed.process.returncode is None:
                    try:
                        self._signal_managed(managed)
                        try:
                            await asyncio.wait_for(managed.process.wait(), timeout=2.0)
                            return
                        except asyncio.TimeoutError:
                            pass
                        if managed.process.returncode is None:
                            managed.process.kill()
                            await managed.process.wait()
                    except ProcessLookupError:
                        pass
            finally:
                managed.meta.exit_code = managed.process.returncode
                managed.meta.updated = time.time()
                self.logger.debug(
                    "reclaimed [%s] pid=%d exit=%s",
                    managed.meta.name, managed.process.pid, managed.process.returncode,
                )
                self._executing.pop(managed.meta.index, None)
                self._executed.append(managed.meta)
                while len(self._executed) > _MAX_EXECUTED_HISTORY:
                    self._executed.pop(0)
                managed.fire_exit()

        task = asyncio.create_task(_reclaim())
        self._tasks.add(task)
        task.add_done_callback(lambda t: self._tasks.discard(t))
