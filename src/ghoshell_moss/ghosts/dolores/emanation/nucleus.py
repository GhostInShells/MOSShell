"""The emanation nucleus — the matrix adapter between emanation signals and the runtime.

Two directions, two rules:

- **into an emanation** — an input signal addressed by ``kind/name`` goes straight to the
  runtime, which routes it to the live loop (queue / interrupt). Nothing else is involved.
- **out of an emanation** — the runtime produces an output signal and hands it to this
  nucleus through its output hook; the nucleus's own consumer turns it into an ``Impulse``
  for the ghost. It is *not* broadcast back into the matrix: an output is the ghost's
  notification, not a signal other nuclei should parse.

The runtime, not the nucleus, is the IoC singleton. The nucleus factory creates it on
demand (once) and sets it into the container; the nucleus owns the runtime's async lifecycle
when it is the creator, and it is the only thing that ever calls ``runtime.on_output``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from typing import Self

from ghoshell_container import IoCContainer

from ghoshell_moss.contracts.logger import LoggerItf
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
        return EmanationNucleus(runtime, logger=container.get(LoggerItf))


class EmanationNucleus(Nucleus):
    """Signal adapter over the emanation runtime.

    The consumer task is the heart of the output direction: the runtime's hook only enqueues,
    and one ordered consumer turns each signal into an impulse (so delivery order is the
    production order, and a slow impulse sink never blocks a loop).
    """

    def __init__(self, runtime: EmanationRuntime, *, logger: LoggerItf | None = None) -> None:
        self._runtime = runtime
        self._pending: dict[str, Impulse] = {}
        self._signal_broadcast: Callable[[Signal], None] | None = None
        self._fire_impulse: Callable[[Impulse], None] | None = None
        self._running = False
        self._owns_runtime = False
        self._outbox: asyncio.Queue[Signal] = asyncio.Queue()
        self._consumer: asyncio.Task | None = None
        # The factory injects the container's LoggerItf; a nucleus built by hand (tests,
        # embedding) falls back to the runtime's shared logger, never to a private one.
        self._logger: LoggerItf = logger or runtime.logger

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
        """Every signal in the matrix passes here; only this nucleus's two types matter.

        Inputs go to the runtime's queue; outputs (e.g. from a remote cell) take the same
        path as the runtime's own hook — one consumer, one order.
        """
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
        if EmanationOutputSignalMeta.from_signal(signal) is not None:
            self._enqueue(signal)

    def _enqueue(self, signal: Signal) -> None:
        """Put one output into the consumer's queue — safe from any thread."""
        loop = asyncio.get_running_loop()
        try:
            loop.call_soon_threadsafe(self._outbox.put_nowait, signal)
        except RuntimeError:
            # No running loop (shutdown); dropping is correct — nobody would consume it.
            self._logger.debug("emanation output dropped: the event loop is closed")

    async def _consume(self) -> None:
        while True:
            signal = await self._outbox.get()
            try:
                meta = EmanationOutputSignalMeta.from_signal(signal)
                if meta is None:
                    continue
                impulse = self._output_impulse(signal, meta)
                self._pending[impulse.id] = impulse
                if self._fire_impulse is not None:
                    self._fire_impulse(impulse)
            except Exception:  # a bad envelope must not kill the consumer
                self._logger.exception("emanation nucleus could not deliver an output")

    def _output_impulse(
            self,
            signal: Signal,
            meta: EmanationOutputSignalMeta,
    ) -> Impulse:
        messages = list(signal.messages)
        if not messages and signal.description:
            messages = [Message.new(tag=OUTPUT_ROLE).with_content(signal.description)]
        description = meta.emanation_name
        if meta.coord:
            # The impulse has no metadata field: the coordinate must ride the short description,
            # or the ego receives a "done" it cannot follow back to the branch.
            description = f"{description} @ {meta.owner or 'ego'}:{meta.coord}"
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
        # The one wiring that makes outputs reach the ghost. The runtime never sends by itself.
        self._runtime.on_output(self._enqueue_async)
        self._consumer = asyncio.create_task(
            self._consume(), name="emanation-nucleus-outputs",
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._running = False
        self.clear()
        self._runtime.on_output(None)
        if self._consumer is not None:
            self._consumer.cancel()
            try:
                await self._consumer
            except (asyncio.CancelledError, Exception):  # shutdown path
                self._logger.debug("emanation nucleus: consumer task ended during shutdown")
            self._consumer = None
        # Whatever is still queued has no reader left; drop it explicitly.
        while not self._outbox.empty():
            self._outbox.get_nowait()
        if self._owns_runtime:
            self._owns_runtime = False
            await self._runtime.__aexit__(exc_type, exc_val, exc_tb)

    async def _enqueue_async(self, signal: Signal) -> None:
        """The runtime's output hook: awaited by the emitting task, never blocking it."""
        self._outbox.put_nowait(signal)
