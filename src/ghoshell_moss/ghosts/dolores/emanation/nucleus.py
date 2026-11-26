"""The emanation nucleus — the matrix adapter between emanation signals and the runtime.

The nucleus owns no signal definitions: the input/output envelopes live in
``emanation.signals`` and are referenced here, so the loop/runtime and the nucleus never
form an import cycle.

- An **input** signal is addressed by ``kind/name``; the nucleus hands it to the runtime,
  which dispatches it to the live loop (queue / interrupt).
- An **output** signal is produced by the runtime and sent through the matrix; the nucleus
  wraps it into an ``Impulse`` for the ghost's mindflow.

The runtime, not the nucleus, is the IoC singleton. The nucleus factory creates it on
demand (once) and sets it into the container; the nucleus only holds it for the signal
direction. The nucleus owns the runtime's async lifecycle when it is the creator.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Self

from ghoshell_container import IoCContainer

from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
    SignalName,
)
from ghoshell_moss.message import Message

from .module import EmanationInput, EmanationRuntime
from .runtime import LocalEmanationRuntime
from .signals import (
    EMANATION_INPUT_SIGNAL,
    EMANATION_OUTPUT_SIGNAL,
    EmanationInputSignalMeta,
    EmanationOutputSignalMeta,
)

__all__ = [
    "NAME",
    "EmanationNucleus",
    "EmanationNucleusMeta",
]

NAME = "dolores_emanation_nucleus"
"""Nucleus name — also the impulse source for emanation outputs."""

OUTPUT_ROLE = "emanation"
"""Role of the output impulse — the moment bucket the ghost reads the delivery from."""


class EmanationNucleusMeta(NucleusMeta):
    """Meta for the emanation nucleus — it references the shared signal contracts."""

    def name(self) -> str:
        return NAME

    def description(self) -> str:
        return "route emanation input signals to live loops and output signals to the ghost"

    def signals(self) -> Iterable[type[SignalMeta]]:
        return [EmanationInputSignalMeta, EmanationOutputSignalMeta]

    def factory(self, container: IoCContainer) -> Nucleus:
        runtime = container.get(EmanationRuntime)
        if runtime is None:
            runtime = LocalEmanationRuntime(container)
            # The abstraction is the IoC key; the concrete runtime is the singleton behind it.
            container.set(EmanationRuntime, runtime)
        return EmanationNucleus(runtime)


class EmanationNucleus(Nucleus):
    """Signal adapter over the emanation runtime.

    Input signals go to the runtime's queue; output signals become impulses. The nucleus
    does not own the runtime's loops and does not decide their policy.
    """

    def __init__(self, runtime: EmanationRuntime) -> None:
        self._runtime = runtime
        self._pending: dict[str, Impulse] = {}
        self._signal_broadcast: Callable[[Signal], None] | None = None
        self._fire_impulse: Callable[[Impulse], None] | None = None
        self._running = False
        self._owns_runtime = False

    @property
    def runtime(self) -> EmanationRuntime:
        return self._runtime

    # ── Nucleus read surface ──────────────────────────────────────────

    def name(self) -> str:
        return NAME

    def description(self) -> str:
        return "route emanation input signals to live loops and output signals to the ghost"

    def status(self) -> str:
        return self._runtime.describe()

    def signals(self) -> list[SignalName]:
        return [EMANATION_INPUT_SIGNAL, EMANATION_OUTPUT_SIGNAL]

    def clear(self) -> None:
        self._pending.clear()

    # ── signal direction ──────────────────────────────────────────────

    def add_signal(self, signal: Signal) -> None:
        if not self._running:
            return
        input_meta = EmanationInputSignalMeta.from_signal(signal)
        if input_meta is not None:
            self._runtime.submit(EmanationInput(
                emanation_name=input_meta.emanation_name,
                messages=signal.messages,
                op=input_meta.op,
            ))
            return
        output_meta = EmanationOutputSignalMeta.from_signal(signal)
        if output_meta is not None:
            impulse = self._output_impulse(signal, output_meta)
            self._pending[impulse.id] = impulse
            if self._fire_impulse is not None:
                self._fire_impulse(impulse)

    def _output_impulse(
            self,
            signal: Signal,
            meta: EmanationOutputSignalMeta,
    ) -> Impulse:
        messages = list(signal.messages)
        if not messages and signal.description:
            messages = [Message.new(tag=OUTPUT_ROLE).with_content(signal.description)]
        description = meta.emanation_name
        if meta.final:
            description = f"{description} (final)"
        return Impulse(
            id=signal.id,
            source=NAME,
            role=OUTPUT_ROLE,
            priority=Priority.NOTICE,
            description=description,
            messages=messages,
        )

    # ── Nucleus bus / arbitration ─────────────────────────────────────

    def with_bus(
            self,
            signal_broadcast: Callable[[Signal], None],
            fire_impulse: Callable[[Impulse], None],
    ) -> None:
        self._signal_broadcast = signal_broadcast
        self._fire_impulse = fire_impulse

    def suppress(self, suppress_by: Impulse, suppressed: Impulse | None = None) -> None:
        if suppressed is not None:
            self._pending.pop(suppressed.id, None)

    def attended(self, impulse: Impulse) -> Impulse | None:
        self._pending.pop(impulse.id, None)
        return None

    def ignored(self, impulse: Impulse) -> None:
        self._pending.pop(impulse.id, None)

    def peek(self, no_stale: bool = True) -> Impulse | None:
        if not self._pending:
            return None
        # Delivery order is insertion order; the outputs are notifications, not ranked work.
        return next(iter(self._pending.values()))

    # ── lifecycle ─────────────────────────────────────────────────────

    def is_running(self) -> bool:
        return self._running and self._runtime.is_running()

    async def __aenter__(self) -> Self:
        if self._running:
            return self
        if not self._runtime.is_running():
            await self._runtime.__aenter__()
            self._owns_runtime = True
        else:
            self._owns_runtime = False
        self._running = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._running = False
        self.clear()
        if self._owns_runtime:
            self._owns_runtime = False
            await self._runtime.__aexit__(exc_type, exc_val, exc_tb)
