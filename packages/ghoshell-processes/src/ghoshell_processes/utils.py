"""ProcessManager 内部工具函数 — 跨平台进程组治理."""

import os
import signal
import sys

__all__ = [
    "IS_WINDOWS",
    "creation_flags",
    "force_signal",
    "grace_signal",
    "interrupt_signal",
    "kill_tree",
    "killpg",
    "pid_alive",
]

IS_WINDOWS = sys.platform == "win32"


def grace_signal() -> int:
    """温和停止用的信号号 — 平台选择, 调用方不该自己写 signal.SIGINT.

    POSIX: SIGINT, 子进程按 KeyboardInterrupt 收拾, 留收尾窗口.
    Windows: 只有 SIGTERM 可投递. Popen.send_signal 只认 SIGTERM / CTRL_C_EVENT /
    CTRL_BREAK_EVENT, 其余一律 ValueError("Unsupported signal: N") —— SIGINT 在
    Windows 上没有投递机制, 不是"收不到", 是"发不出".
    代价要写明: Windows 上 SIGTERM 落到 TerminateProcess, 没有收尾窗口.
    """
    return signal.SIGTERM if IS_WINDOWS else signal.SIGINT


def force_signal() -> int:
    """强杀用的信号号 — Windows 连 signal.SIGKILL 这个常量都没有 (AttributeError)."""
    return signal.SIGTERM if IS_WINDOWS else signal.SIGKILL


def interrupt_signal() -> int:
    """请对方**自己**退出的信号 — 与 grace/force 不是一回事.

    POSIX: SIGTERM —— 节点与子进程都装着 handler, 收到后自己收尾.
    Windows: CTRL_BREAK_EVENT —— 这是唯一"能投递进进程、又有机会被 handler 接住"的
    原语. 不能用 CTRL_C_EVENT: 子进程按 creation_flags() 进了新进程组, 而新组的
    Ctrl+C 默认被禁用, 发过去会被静默丢弃.

    注意: 没有 handler 的进程收到 CTRL_BREAK 仍是默认终止 —— 所以这条只在
    "对方装了 SIGBREAK/SIGTERM handler" 时才是"优雅"的.
    """
    if IS_WINDOWS:
        return getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM)
    return signal.SIGTERM


def pid_alive(pid: int) -> bool:
    """pid 还活着吗 —— 别用 `os.kill(pid, 0)` 当跨平台探活.

    Windows 上 `os.kill` 不是发信号而是 TerminateProcess(sig 当退出码), sig=0 的
    行为在版本/环境之间不稳; 探活就用探活的 API.
    """
    if pid <= 0:
        return False
    if IS_WINDOWS:
        try:
            import psutil
        except ImportError:  # pragma: no cover - 保守: 不知道就当活着, 让调用方升级
            return True
        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # 存在, 只是没权限发
    return True


def creation_flags() -> int:
    """spawn 时附加的 creationflags.

    Windows: CREATE_NEW_PROCESS_GROUP —— 新进程组的 CTRL+C 默认被禁用, 控制台上
    飘来的 ^C 不会扫到这些子进程 (dsh 打断前台命令时就是往共享控制台写一个 ^C).
    POSIX: 0 —— 没有这个参数, 行为一行不改.
    局限: 护不住 owner 自己 (它是控制台主), 那一半归 CLI 的信号策略.
    """
    if not IS_WINDOWS:
        return 0
    import subprocess  # 常量只在 Windows 存在, 惰性取, 别让 POSIX 的 import 图沾上
    return getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def kill_tree(pid: int, *, force: bool = False) -> None:
    """按"树"的语义收进程, 不抛异常.

    POSIX: 对 pid 发信号 (进程组优先的分支在 SubprocessesImpl 里, 本函数不管 pgid).
    Windows: 没有进程组, 用 psutil 按父子链枚举后**先叶子后根**地收 ——
    DSH_BINARY 是 .cmd 外壳时, proc.pid 是 cmd.exe, 真正的 dsh(node.exe) 是它的
    孙子, 只收根会把孙子留下, 孙子继续占着端口.

    Windows 上不用 taskkill /T /F: 依赖外部 exe, 受限 token 下会 Access denied,
    且父进程已经死了时 /T 走不到孙子 (树已经断了). psutil 在动手**之前**枚举,
    窗口更小.
    """
    if pid <= 0:
        return
    if not IS_WINDOWS:
        _terminate_pid(pid, force)
        return

    try:
        # 由调用方提供 (ghoshell-moss 声明 psutil); 本包不硬依赖它 —— Windows 上缺了就
        # 退到单进程收尾, 代价是 .cmd 外壳的孙子可能被留下.
        import psutil
    except ImportError:  # pragma: no cover - 依赖缺失时退到单进程
        _terminate_pid(pid, force)
        return

    try:
        root = psutil.Process(pid)
        victims = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    except psutil.Error:  # pragma: no cover - 枚举失败时退到单进程
        _terminate_pid(pid, force)
        return

    # 顺序是重点: 先枚举、再动手; 动手时先叶子后根 —— 根一死, 孙子会被系统
    # 重新挂到别处, 枚举就再也找不到它们.
    tree = [root] + victims          # 根在前
    for target in reversed(tree):    # 反向遍历 → 先叶子, 根最后
        try:
            target.kill() if force else target.terminate()
        except psutil.NoSuchProcess:
            continue
        except psutil.Error:
            # 一个子孙收不掉, 不放弃整棵树; 交给调用方的升级段处理
            continue


def _terminate_pid(pid: int, force: bool) -> None:
    """单 pid 的兜底收尾 (没有 psutil / 平台本来就这么做时用)."""
    try:
        os.kill(pid, force_signal() if force else grace_signal())
    except (ProcessLookupError, PermissionError, OSError):
        pass


def killpg(process_group: int, sig: int) -> str | None:
    """kill 进程组. 返回 None 表示成功, 返回 str 表示错误.

    平台行为:
    - Linux/macOS: os.killpg — 原子消灭进程组内所有进程
    - Windows: 无进程组概念 (os.killpg 不存在), 降级为 os.kill 单个 pid.
      注意 os.kill 在 Windows 上不是发信号而是 TerminateProcess, 退出码会被设成 sig;
      且杀 pid 杀不到 cmd.exe 外壳里的孙子进程 (真 dsh 就是孙子) —— 所以 Windows
      上的收尾走 kill_tree, 不走这里.
      返回错误字符串描述降级, 不抛异常.

    主动 setsid / setpgid 脱离的守护进程不受影响.
    """
    if hasattr(os, "killpg"):
        try:
            os.killpg(process_group, sig)
            return None
        except ProcessLookupError:
            return None
        except PermissionError as e:
            return f"killpg({process_group}, {sig}) denied: {e}"
        except OSError as e:
            return f"killpg({process_group}, {sig}) failed: {e}"
    else:
        # Windows: degraded to single-process kill
        try:
            os.kill(process_group, sig)
            return f"killpg degraded: os.killpg unavailable, killed pid={process_group} only"
        except ProcessLookupError:
            return None
        except PermissionError as e:
            return f"killpg({process_group}, {sig}) denied: {e}"
        except OSError as e:
            return f"killpg({process_group}, {sig}) failed: {e}"
