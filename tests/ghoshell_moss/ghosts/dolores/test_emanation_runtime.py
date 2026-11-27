"""Mechanism tests for the emanation runtime — custody over instances.

No dsh, no shell, no memento: a fake instance pins the runtime's job, which is to validate,
start, forward, route, and stop. The session has its own contract tests; discovery has its
own file. Nothing here asserts a kind's policy.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from ghoshell_container import Container

from ghoshell_moss.core.blueprint.mindflow import Signal
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.module import (
    EmanationInput,
    EmanationInstance,
    EmanationOutput,
    EmanationRuntime,
)
from ghoshell_moss.ghosts.dolores.emanation.nucleus import (
    EmanationNucleus,
    EmanationNucleusMeta,
)
from ghoshell_moss.ghosts.dolores.emanation.runtime import (
    EmanationConflictError,
    EmanationRuntimeNotStartedError,
    LocalEmanationRuntime,
)
from ghoshell_moss.ghosts.dolores.emanation.session import EmanationInfo
from ghoshell_moss.ghosts.dolores.emanation.signals import (
    EMANATION_OUTPUT_SIGNAL,
    EmanationInputSignalMeta,
    EmanationOutputSignalMeta,
)
from ghoshell_moss.message import Message


class _FakeSession:
    def __init__(self) -> None:
        self.is_running = True
        self.last_turn = 3

    async def cancel(self) -> None:
        self.is_running = False


class _FakeBranch:
    def __init__(self, name: str = "branch-a") -> None:
        self.ref = SimpleNamespace(name=name)


class _FakeInstance(EmanationInstance):
    """A loop that yields what it was given, optionally holds, optionally fails."""

    def __init__(
            self,
            name: str = "one",
            *,
            kind: str = "test",
            outputs: list[EmanationOutput] | None = None,
            gate: asyncio.Event | None = None,
            branch: str | None = None,
            fail: Exception | None = None,
    ) -> None:
        self._info = EmanationInfo(name=name, kind=kind, description=f"{kind} {name}")
        self._branch = _FakeBranch(branch or f"{kind}-{name}")
        self._session = _FakeSession()
        self._outputs = list(outputs or [])
        self._gate = gate
        self._fail = fail
        self.started = False
        self.closed = False

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def branch(self) -> _FakeBranch:
        return self._branch

    @property
    def session(self) -> _FakeSession:
        return self._session

    async def loop(self):
        self.started = True
        try:
            for output in self._outputs:
                yield output
            if self._fail is not None:
                raise self._fail
            if self._gate is not None:
                await self._gate.wait()
        finally:
            self.closed = True


class _SharedInstance(_FakeInstance):
    shared_branch = True


async def _until(predicate, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached in time")


def _runtime() -> tuple[LocalEmanationRuntime, list[Signal]]:
    runtime = LocalEmanationRuntime(_context(Path(".")), logging.getLogger("test.emanation"))
    signals: list[Signal] = []

    async def collect(signal: Signal) -> None:
        signals.append(signal)

    runtime.on_output(collect)
    return runtime, signals


def _context(tmp_path: Path) -> DoloresContext:
    async def refresh() -> None:
        return None

    return DoloresContext(
        project_home=tmp_path,
        project_name="test-project",
        name="test-ghost",
        mode="test",
        instruction=lambda: "instruction",
        memories=lambda: [],
        refresh_memory=refresh,
        ghost_home=tmp_path,
    )


@pytest.mark.asyncio
async def test_runtime_rejects_key_operations_before_enter():
    runtime, _ = _runtime()
    instance = _FakeInstance()
    with pytest.raises(EmanationRuntimeNotStartedError):
        await runtime.run(instance)
    with pytest.raises(EmanationRuntimeNotStartedError):
        runtime.submit(EmanationInput(emanation_name="test/one"))
    with pytest.raises(EmanationRuntimeNotStartedError):
        await runtime.stop("test/one")
    assert runtime.describe() == "emanation runtime not started"


@pytest.mark.asyncio
async def test_runtime_runs_instance_and_forwards_outputs():
    runtime, signals = _runtime()
    instance = _FakeInstance(outputs=[
        EmanationOutput(messages=[Message.new(tag="note").with_content("hello")]),
    ])
    async with runtime:
        await runtime.run(instance)
        await _until(lambda: "test/one" not in runtime.instances())

    assert instance.started
    assert instance.closed
    assert len(signals) == 2
    assert signals[0].name == EMANATION_OUTPUT_SIGNAL
    assert signals[0].metadata["emanation_name"] == "test/one"
    assert signals[1].metadata["final"] is True
    assert signals[1].metadata["turn"] == 3  # the session's last turn fills the final


@pytest.mark.asyncio
async def test_runtime_rejects_duplicate_name():
    runtime, _ = _runtime()
    gate = asyncio.Event()
    async with runtime:
        await runtime.run(_FakeInstance("one", gate=gate))
        with pytest.raises(EmanationConflictError, match="already running"):
            await runtime.run(_FakeInstance("one", gate=gate))
        await runtime.stop_all("test")


@pytest.mark.asyncio
async def test_runtime_rejects_branch_collision_unless_shared():
    runtime, _ = _runtime()
    gate = asyncio.Event()
    async with runtime:
        await runtime.run(_FakeInstance("one", gate=gate, branch="shared"))
        with pytest.raises(EmanationConflictError, match="already owned"):
            await runtime.run(_FakeInstance("two", gate=gate, branch="shared"))

        await runtime.run(_SharedInstance("three", gate=gate, branch="shared-2"))
        assert "test/three" in runtime.instances()
        await runtime.stop_all("test")


@pytest.mark.asyncio
async def test_runtime_stop_cancels_and_forgets():
    runtime, signals = _runtime()
    gate = asyncio.Event()
    instance = _FakeInstance(gate=gate)
    async with runtime:
        await runtime.run(instance)
        await _until(lambda: instance.started)
        await runtime.stop("test/one", "no longer needed")
        assert runtime.instances() == {}
        assert instance.closed
        # A stopped instance posts nothing: the caller who stopped it already knows.
        assert signals == []


@pytest.mark.asyncio
async def test_runtime_stop_kind_touches_only_that_kind():
    runtime, _ = _runtime()
    gate = asyncio.Event()
    async with runtime:
        await runtime.run(_FakeInstance("one", kind="review", gate=gate))
        await runtime.run(_FakeInstance("two", kind="probe", gate=gate))
        await runtime.stop_kind("review")
        assert set(runtime.instances()) == {"probe/two"}
        await runtime.stop_all("test")


@pytest.mark.asyncio
async def test_runtime_submit_routes_to_kind_handler_and_disposes():
    runtime, signals = _runtime()
    received: list[EmanationInput] = []

    async def handler(item: EmanationInput) -> None:
        received.append(item)

    dispose = runtime.register_input_handler("test", handler)
    async with runtime:
        runtime.submit(EmanationInput(
            emanation_name="test/one",
            messages=[Message.new(tag="note").with_content("work")],
        ))
        await _until(lambda: len(received) == 1)
        assert received[0].emanation_name == "test/one"

        dispose()
        runtime.submit(EmanationInput(emanation_name="test/one"))
        await _until(lambda: len(signals) == 1)
        assert signals[0].metadata["final"] is True
        assert "no input route" in signals[0].description


@pytest.mark.asyncio
async def test_runtime_turns_a_failure_into_a_final_output():
    runtime, signals = _runtime()
    instance = _FakeInstance(fail=RuntimeError("boom"))
    async with runtime:
        await runtime.run(instance)
        await _until(lambda: "test/one" not in runtime.instances())

    assert len(signals) == 1
    assert signals[0].metadata["final"] is True
    assert "failed" in signals[0].description


@pytest.mark.asyncio
async def test_runtime_stop_all_clears_every_instance():
    runtime, _ = _runtime()
    gate = asyncio.Event()
    instances = [_FakeInstance(str(i), kind="test", gate=gate) for i in range(3)]
    async with runtime:
        for instance in instances:
            await runtime.run(instance)
        await _until(lambda: all(instance.started for instance in instances))
        await runtime.stop_all("shutdown")
        assert runtime.instances() == {}
        assert all(instance.closed for instance in instances)

    assert runtime.describe() == "emanation runtime not started"


# ── nucleus adapter ────────────────────────────────────────────────


class _FakeRuntime:
    def __init__(self) -> None:
        self.submitted: list[EmanationInput] = []
        self.output = None
        self.logger = logging.getLogger("test.emanation")

    def is_running(self) -> bool:
        return True

    def on_output(self, callback) -> None:
        self.output = callback

    async def deliver(self, signal) -> None:
        assert self.output is not None, "the nucleus must install its output hook"
        await self.output(signal)

    def describe(self) -> str:
        return "no running emanation"

    def submit(self, input: EmanationInput) -> None:
        self.submitted.append(input)


@pytest.mark.asyncio
async def test_nucleus_routes_input_to_runtime_and_output_to_impulse():
    runtime = _FakeRuntime()
    nucleus = EmanationNucleus(runtime)  # type: ignore[arg-type]
    fired = []
    nucleus.with_bus(lambda signal: None, fired.append)
    await nucleus.__aenter__()

    nucleus.add_signal(EmanationInputSignalMeta.build(
        "test/one",
        messages=[Message.new(tag="inputs").with_content("ping")],
    ))
    assert len(runtime.submitted) == 1
    assert runtime.submitted[0].emanation_name == "test/one"
    assert runtime.submitted[0].op == "inject"

    # The runtime's own produce path — the hook the nucleus must have installed.
    await runtime.deliver(EmanationOutputSignalMeta.build(
        emanation_name="test/one",
        messages=[Message.new().with_content("pong")],
        description="pong",
        final=True,
    ))
    await asyncio.sleep(0)
    assert len(fired) == 1
    impulse = fired[0]
    assert impulse.role == "emanation"
    assert impulse.messages[0].to_content_string() == "pong"

    await nucleus.__aexit__(None, None, None)


def test_nucleus_factory_uses_the_ghost_owned_runtime(tmp_path: Path):
    container = Container()
    runtime = LocalEmanationRuntime(_context(tmp_path), logging.getLogger("test.emanation"))
    container.set(EmanationRuntime, runtime)

    meta = EmanationNucleusMeta()
    first = meta.factory(container)
    second = meta.factory(container)

    assert isinstance(first, EmanationNucleus)
    assert isinstance(second, EmanationNucleus)
    assert first.runtime is runtime  # type: ignore[attr-defined]
    assert second.runtime is runtime  # type: ignore[attr-defined]


def test_nucleus_factory_requires_a_registered_runtime():
    with pytest.raises(RuntimeError):
        EmanationNucleusMeta().factory(Container())
