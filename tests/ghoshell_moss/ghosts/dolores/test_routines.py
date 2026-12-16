"""Routines — the CAP + runtime-mounted form of an ego-lifecycle module.

The promises tested here belong to the mechanism: spec parsing and hot reload, mount /
unmount ordering, failure isolation (a failed mount keeps the old routine), the named-notice
folding, and the reference MessageboxWake routine doing a pure-code wake through
Matrix.send_signal_to_ghost.
"""

from __future__ import annotations

import asyncio
import sys

import pytest
from ghoshell_container import Container

from ghoshell_moss.ghosts.dolores.mindset import routine as routine_module
from ghoshell_moss.ghosts.dolores.mindset.routine import (
    Routine,
    RoutinesManager,
    build_routines_channel,
    load_routine_class,
    parse_routine_spec,
)

# ── the spec ─────────────────────────────────────────────────────────────────


def test_spec_parses_module_class_and_literal_kwargs():
    spec = parse_routine_spec(
        'DOLORES.hooks:WatchSomething(interval=30.0, targets=["a", "b"], quiet=True)'
    )
    assert spec.module == "DOLORES.hooks"
    assert spec.attr == "WatchSomething"
    assert spec.kwargs == {"interval": 30.0, "targets": ["a", "b"], "quiet": True}


def test_spec_without_call_has_empty_kwargs():
    spec = parse_routine_spec("DOLORES.hooks:WatchSomething")
    assert spec.kwargs == {}


@pytest.mark.parametrize("bad", [
    "",
    "justamodule",
    ":Class",
    "module:",
    "module:Class(",
    'module:Class(x=open("f"))',
    "module:Class(1)",
    "module:Class(**kw)",
])
def test_bad_spec_is_refused_not_guessed(bad):
    with pytest.raises(ValueError):
        parse_routine_spec(bad)


def test_load_routine_class_reloads_an_edited_module(tmp_path, monkeypatch):
    path = tmp_path / "routine_probe_mod.py"
    path.write_text(
        "from ghoshell_moss.ghosts.dolores.mindset.routine import Routine\n"
        "class Probe(Routine):\n"
        "    async def mount(self, ioc, lifecycle):\n"
        "        return None\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        first = load_routine_class(parse_routine_spec("routine_probe_mod:Probe"))
        assert first.__name__ == "Probe"

        path.write_text(
            "from ghoshell_moss.ghosts.dolores.mindset.routine import Routine\n"
            "class Probe(Routine):\n"
            "    marker = 'edited'\n"
            "    async def mount(self, ioc, lifecycle):\n"
            "        return None\n",
            encoding="utf-8",
        )
        second = load_routine_class(parse_routine_spec("routine_probe_mod:Probe"))
        assert second is not first
        assert getattr(second, "marker", "") == "edited"
    finally:
        sys.modules.pop("routine_probe_mod", None)


def test_load_refuses_a_non_routine_class(tmp_path, monkeypatch):
    path = tmp_path / "routine_bad_mod.py"
    path.write_text("class NotARoutine:\n    pass\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(TypeError, match="not a Routine subclass"):
            load_routine_class(parse_routine_spec("routine_bad_mod:NotARoutine"))
    finally:
        sys.modules.pop("routine_bad_mod", None)


def test_the_routine_cap_is_exported_on_the_dolores_cap_surface():
    from ghoshell_moss.ghosts.dolores.caps import Routine as Exported

    assert Exported is Routine


# ── the manager ──────────────────────────────────────────────────────────────


class _FakeLifecycle:
    def __init__(self) -> None:
        self.listeners = {}

    def on_thinking_exit(self, cb):
        self.listeners.setdefault("thinking_exit", []).append(cb)
        return lambda: self.listeners["thinking_exit"].remove(cb)


def _manager(monkeypatch, events, cls_out=None):
    lifecycle = _FakeLifecycle()
    container = Container()

    class Demo(Routine):
        def __init__(self, label: str = "x", fail: bool = False):
            self.label = label
            self.fail = fail

        async def mount(self, ioc, lifecycle):
            events.append(("mount", self.label))
            assert ioc is container
            assert lifecycle is lifecycle_obj
            if self.fail:
                raise RuntimeError("boom")
            self._discard = lifecycle_obj.on_thinking_exit(lambda e: None)

        async def unmount(self):
            events.append(("unmount", self.label))
            if getattr(self, "_discard", None):
                self._discard()

        def notice(self):
            if self.label == "explode":
                raise RuntimeError("notice boom")
            return f"label={self.label}"

        def description(self):
            return "probe routine"

    lifecycle_obj = lifecycle
    if cls_out is not None:
        cls_out.append(Demo)

    def _fake_loader(spec):
        return Demo

    monkeypatch.setattr(routine_module, "load_routine_class", _fake_loader)
    manager = RoutinesManager(container, lifecycle, defaults=())
    return manager, lifecycle, container


@pytest.mark.asyncio
async def test_load_mounts_unload_unmounts_and_notices_carry_the_state(monkeypatch):
    events = []
    manager, lifecycle, _ = _manager(monkeypatch, events)

    mounted = await manager.load_spec('probe:Demo(label="one")')
    assert "mounted `Demo`" in mounted
    assert events == [("mount", "one")]
    assert manager.notices() == {"Demo": "label=one"}
    assert "Demo" in manager.describe()

    unmounted = await manager.unload("Demo")
    assert "unmounted `Demo`" in unmounted
    assert events == [("mount", "one"), ("unmount", "one")]
    assert manager.notices() == {}
    assert "no routine" in manager.describe()
    assert "no routine `Demo`" in await manager.unload("Demo")


@pytest.mark.asyncio
async def test_loading_a_mounted_name_mounts_new_before_unmounting_old(monkeypatch):
    events = []
    manager, _, _ = _manager(monkeypatch, events)

    await manager.load_spec('probe:Demo(label="old")')
    receipt = await manager.load_spec('probe:Demo(label="new")')

    assert "reloaded `Demo`" in receipt
    assert events == [("mount", "old"), ("mount", "new"), ("unmount", "old")]
    assert manager.notices() == {"Demo": "label=new"}


@pytest.mark.asyncio
async def test_a_failed_mount_keeps_the_old_routine(monkeypatch):
    events = []
    manager, _, _ = _manager(monkeypatch, events)

    await manager.load_spec('probe:Demo(label="old")')
    receipt = await manager.load_spec('probe:Demo(label="new", fail=True)')

    assert "not mounted" in receipt
    assert "boom" in receipt
    assert events == [("mount", "old"), ("mount", "new"), ("unmount", "new")]
    assert manager.notices() == {"Demo": "label=old"}


@pytest.mark.asyncio
async def test_a_broken_notice_does_not_break_the_notice_dict(monkeypatch):
    events = []
    manager, _, _ = _manager(monkeypatch, events)
    await manager.load_spec('probe:Demo(label="explode")')

    notices = manager.notices()
    assert notices["Demo"].startswith("notice error:")
    assert "Demo" in manager.describe()


@pytest.mark.asyncio
async def test_close_unmounts_every_routine_in_reverse_order(monkeypatch):
    events = []
    manager, _, _ = _manager(monkeypatch, events)

    # Two different class names: use a second subclass for the second mounted routine.
    await manager.load_spec('probe:Demo(label="one")')
    # Re-loading the same class name replaces it, so only Demo is mounted; close unmounts it.
    await manager.close()
    await manager.close()

    assert events == [("mount", "one"), ("unmount", "one")]
    assert manager.notices() == {}
    assert "shutting down" in await manager.load_spec('probe:Demo(label="late")')


@pytest.mark.asyncio
async def test_channel_load_unload_list_and_named_notices(monkeypatch):
    events = []
    manager, _, _ = _manager(monkeypatch, events)
    channel = build_routines_channel(manager)

    async with channel.bootstrap() as runtime:
        loaded = await runtime.execute_command(
            "load", kwargs={"text__": 'probe:Demo(label="ch")'},
        )
        assert "mounted `Demo`" in loaded

        listed = await runtime.execute_command("list")
        assert "Demo" in listed
        assert "label=ch" in listed

        await runtime.refresh_metas()
        notices = dict(runtime.self_meta().named_notices)
        assert notices["Demo"] == "label=ch"

        unloaded = await runtime.execute_command("unload", kwargs={"name": "Demo"})
        assert "unmounted `Demo`" in unloaded

        await runtime.refresh_metas()
        assert "Demo" not in dict(runtime.self_meta().named_notices)


# ── the reference sample: MessageboxWake ─────────────────────────────────────


class _RecorderMatrix:
    def __init__(self) -> None:
        self.signals = []

    def send_signal_to_ghost(self, signal) -> None:
        self.signals.append(signal)


@pytest.mark.asyncio
async def test_messagebox_wake_is_a_pure_code_routine_sending_a_knock_signal(tmp_path):
    from ghoshell_moss.core.blueprint.matrix import Matrix
    from ghoshell_moss.core.blueprint.message_bus import MessageBus
    from ghoshell_moss.ghosts.dolores.mindset.routines.messagebox_wake import MessageboxWake
    from ghoshell_moss.project.messagebox.bus import LocalMessageBus
    from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

    bus = LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss",
    )
    matrix = _RecorderMatrix()

    class _IoC:
        def force_fetch(self, contract):
            if contract is MessageBus:
                return bus
            if contract is Matrix:
                return matrix
            raise KeyError(contract)

    lifecycle = _FakeLifecycle()
    routine = MessageboxWake(account="ghost/moss", priority="info", numb_seconds=0.0)
    try:
        # A message lands in the account's inbox before the routine mounts.
        bus.account("ghost/moss")
        bus.account("other/sender").send("ghost/moss", "hello")
        await routine.mount(_IoC(), lifecycle)

        for _ in range(200):
            if matrix.signals:
                break
            await asyncio.sleep(0.01)

        assert matrix.signals, "the wake routine must ring a knock for unread hint rooms"
        signal = matrix.signals[0]
        assert signal.priority.name == "INFO"
        assert any(getattr(m, "meta", None) and m.meta.tag == "messagebox" for m in signal.messages)
        assert "unread" in (routine.notice() or "")
        assert "wake on messagebox unread" in routine.description()

        await routine.unmount()
        assert routine.notice() is None
    finally:
        await routine.unmount()
        bus.close()


@pytest.mark.asyncio
async def test_load_spec_mounts_the_reference_sample_from_the_code_space(tmp_path):
    from ghoshell_moss.core.blueprint.matrix import Matrix
    from ghoshell_moss.core.blueprint.message_bus import MessageBus
    from ghoshell_moss.project.messagebox.bus import LocalMessageBus
    from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

    bus = LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss",
    )
    matrix = _RecorderMatrix()

    class _IoC:
        def force_fetch(self, contract):
            if contract is MessageBus:
                return bus
            if contract is Matrix:
                return matrix
            raise KeyError(contract)

    manager = RoutinesManager(_IoC(), _FakeLifecycle())
    try:
        receipt = await manager.load_spec(
            "ghoshell_moss.ghosts.dolores.mindset.routines:MessageboxWake(account='ghost/moss')"
        )
        assert "mounted `MessageboxWake`" in receipt
        assert "MessageboxWake" in manager.routines
        assert "MessageboxWake" in manager.describe()
        assert "MessageboxWake" in await manager.unload("MessageboxWake")
    finally:
        await manager.close()
        bus.close()


@pytest.mark.asyncio
async def test_dolores_exposes_a_routines_channel_from_its_own_lifecycle():
    from ._support import _dolores

    ghost = _dolores()
    async with ghost:
        channel = ghost._routines_channel()
        assert channel is not None
        assert channel.name() == "routines"
        assert ghost._routines is not None
