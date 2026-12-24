"""Cross-platform helpers: signal selection, creation flags, pid probe and tree kill."""

import os
import signal
import sys
import types

import pytest
from ghoshell_processes import utils as u


def test_signal_selection_posix(monkeypatch):
    monkeypatch.setattr(u, "IS_WINDOWS", False)
    assert u.grace_signal() == signal.SIGINT
    assert u.force_signal() == signal.SIGKILL
    assert u.interrupt_signal() == signal.SIGTERM
    assert u.creation_flags() == 0


def test_signal_selection_windows(monkeypatch):
    monkeypatch.setattr(u, "IS_WINDOWS", True)
    assert u.grace_signal() == signal.SIGTERM
    assert u.force_signal() == signal.SIGTERM
    assert u.interrupt_signal() == getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM)
    # no CREATE_NEW_PROCESS_GROUP on POSIX -> 0; on Windows it reads subprocess attr
    assert isinstance(u.creation_flags(), int)


def test_creation_flags_windows_uses_subprocess_constant(monkeypatch):
    import subprocess
    monkeypatch.setattr(u, "IS_WINDOWS", True)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
    assert u.creation_flags() == 0x200


def test_pid_alive_posix():
    assert u.pid_alive(os.getpid()) is True
    assert u.pid_alive(0) is False
    # a pid that cannot exist (max pid + 1 style) should be False on POSIX
    assert u.pid_alive(2**30) is False


def test_pid_alive_windows_with_psutil(monkeypatch):
    fake = types.ModuleType("psutil")
    fake.pid_exists = lambda pid: pid == 42
    monkeypatch.setitem(sys.modules, "psutil", fake)
    monkeypatch.setattr(u, "IS_WINDOWS", True)
    assert u.pid_alive(42) is True
    assert u.pid_alive(43) is False
    assert u.pid_alive(0) is False


def test_kill_tree_posix_force_and_grace(monkeypatch):
    calls = []
    monkeypatch.setattr(u, "IS_WINDOWS", False)
    monkeypatch.setattr(u.os, "kill", lambda pid, sig: calls.append((pid, sig)))
    u.kill_tree(123, force=False)
    u.kill_tree(123, force=True)
    assert calls == [(123, signal.SIGINT), (123, signal.SIGKILL)]


def test_kill_tree_windows_without_psutil_falls_back(monkeypatch):
    calls = []
    monkeypatch.setattr(u, "IS_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(u.os, "kill", lambda pid, sig: calls.append((pid, sig)))
    u.kill_tree(321, force=False)
    assert calls == [(321, signal.SIGTERM)]


def test_kill_tree_windows_leaf_first(monkeypatch):
    order = []

    class FakeProc:
        def __init__(self, name):
            self.name = name

        def children(self, recursive=False):
            return [child_leaf]

        def terminate(self):
            order.append((self.name, "terminate"))

        def kill(self):
            order.append((self.name, "kill"))

    root = FakeProc("root")
    child_leaf = FakeProc("leaf")
    leaf2 = FakeProc("leaf2")
    root.children = lambda recursive=False: [child_leaf, leaf2]

    class FakePsutil(types.ModuleType):
        PID = 1

        class NoSuchProcess(Exception):
            pass

        class Error(Exception):
            pass

        @staticmethod
        def Process(pid):
            return root

    fake = FakePsutil("psutil")
    monkeypatch.setitem(sys.modules, "psutil", fake)
    monkeypatch.setattr(u, "IS_WINDOWS", True)

    u.kill_tree(1000, force=True)
    # leaves before root
    names = [n for n, _ in order]
    assert names[-1] == "root"
    assert set(names[:-1]) == {"leaf", "leaf2"}
    assert all(m == "kill" for _, m in order)


def test_kill_tree_windows_missing_process_is_noop(monkeypatch):
    class FakePsutil(types.ModuleType):
        class NoSuchProcess(Exception):
            pass

        class Error(Exception):
            pass

        @staticmethod
        def Process(pid):
            raise FakePsutil.NoSuchProcess()

    monkeypatch.setitem(sys.modules, "psutil", FakePsutil("psutil"))
    monkeypatch.setattr(u, "IS_WINDOWS", True)
    u.kill_tree(999, force=False)  # must not raise


@pytest.mark.asyncio
async def test_windows_signal_managed_uses_tree(monkeypatch):
    from ghoshell_processes import impl as impl_mod
    from ghoshell_processes import SubprocessesImpl

    sp = SubprocessesImpl()
    calls = []

    class DummyProc:
        pid = 777

        def send_signal(self, sig):
            calls.append(("send", sig))

    class DummyManaged:
        process = DummyProc()
        meta = types.SimpleNamespace(pgid=None)

    monkeypatch.setattr(impl_mod, "IS_WINDOWS", True)
    monkeypatch.setattr(impl_mod, "_kill_tree_util", lambda pid, force=False: calls.append(("tree", pid, force)))
    sp._signal_managed(DummyManaged())
    sp._escalate(DummyManaged())
    assert calls == [("tree", 777, False), ("tree", 777, True)]
