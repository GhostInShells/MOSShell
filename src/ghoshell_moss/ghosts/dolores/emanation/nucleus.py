"""The emanation nucleus — the only bridge from a run's output to the ghost's attention.

One direction, on purpose: the ego speaks to a run through its kind's channel, and the run
speaks back through here. Nothing is routed into a run by this file, and it listens to no
signal — an output is a message to the ego, not a matrix signal for other nuclei to parse.

What it does with one output: fold every message the run produced into **one container** that
says which run said it, in what state, and when — then hand that container to the ghost as an
impulse. An output that carries no message (a run's bare ending — done / error / stopped) is
not a knock: it wakes nobody, because the run's state is already on the kind's named notice.

The impulse lifecycle is the same one every "own mind delivery" nucleus uses:

- an impulse is **fired but kept** — losing an arbitration must never lose the delivery;
- ``suppress`` keeps the buffer and only stops the proactive firing for a moment;
- ``peek`` answers the ranking without consuming anything;
- ``attended`` merges everything buffered into one carrier, so a whole burst of reports arrives
  as one moment instead of competing with itself;
- ``ignored`` and ``clear`` are the only ways content leaves without being delivered.

Arbitration is fixed and deliberately unambitious: ``BACKGROUND`` + ``next``. A run's word never
preempts the ego's current attention, and if it misses, it is delivered on the next frame.
Priority becomes a per-kind decision only when a kind can show it needs one.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Self

from ghoshell_container import IoCContainer

from ghoshell_moss.core.blueprint.mindflow import (
    ChallengeMode,
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
    SignalName,
)
from ghoshell_moss.message import Message, unique_id

from .blueprint import EmanationOutput, EmanationsManager

__all__ = [
    "NAME",
    "OUTPUT_TAG",
    "EmanationNucleus",
    "EmanationNucleusMeta",
]

NAME = "dolores_emanation"
"""Nucleus name — also the source stamped on every impulse it fires."""

OUTPUT_TAG = "emanation"
"""The container tag the ego reads one output as."""


class EmanationNucleusMeta(NucleusMeta):
    """Declaration of the emanation nucleus — no signals, only impulses leaving."""

    def name(self) -> str:
        return NAME

    def description(self) -> str:
        return "deliver what the ghost's parallel selves report back"

    def signals(self) -> Iterable[type[SignalMeta]]:
        # Output-only: a run's word reaches the ego as an impulse, never as a matrix signal.
        return []

    def factory(self, container: IoCContainer) -> Nucleus:
        manager = container.force_fetch(EmanationsManager)
        return EmanationNucleus(manager, logger=manager.logger)


class EmanationNucleus(Nucleus):
    """Buffer every run's output and deliver the buffer as one impulse."""

    def __init__(
            self,
            manager: EmanationsManager,
            *,
            name: str = NAME,
            logger: logging.Logger | None = None,
            suppress_seconds: float = 0.5,
    ) -> None:
        self._manager = manager
        self._name = name
        self._logger = logger or manager.logger
        self._suppress_seconds = suppress_seconds
        self._suppress_until = 0.0
        self._buffer: list[Impulse] = []
        self._fire_impulse: Callable[[Impulse], None] | None = None
        self._signal_broadcast: Callable[[Signal], None] | None = None
        self._running = False

    # ── what the nucleus is ──────────────────────────────────────────────────

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return "deliver what the ghost's parallel selves report back"

    def status(self) -> str:
        if not self._buffer:
            return ""
        top = self._best()
        detail = f", top: {top.description[:50]}" if top is not None and top.description else ""
        return f"pending: {len(self._buffer)}{detail}"

    def signals(self) -> list[SignalName]:
        return []

    # ── the output path ──────────────────────────────────────────────────────

    def _on_output(self, output: EmanationOutput) -> None:
        """Synchronous by contract: the module calls this inline, on the emitting task.

        Nothing here may raise into the run, and nothing may block it — so the impulse is
        buffered, fired, and stays buffered until mindflow returns a verdict.

        A bare ending (no messages) is dropped: the run's state is already carried by the
        kind's named notice on the next refresh, and knocking for it would wake the ego to
        read an empty container. The module still records it in its warm face and its other
        callbacks still see it.
        """
        if not output.messages:
            return
        try:
            impulse = self._impulse(output)
        except Exception:
            self._logger.exception(
                "emanation output could not be wrapped (%s)", output.info.unique_name,
            )
            return
        self._buffer.append(impulse)
        self._fire(impulse)

    def _impulse(self, output: EmanationOutput) -> Impulse:
        at = datetime.now().astimezone().isoformat(timespec="seconds")
        container = Message.new(
            tag=OUTPUT_TAG,
            attributes={
                "name": output.info.unique_name,
                "state": output.state.value,
                "at": at,
            },
        ).with_messages(*output.messages)
        description = f"{output.info.unique_name}: {output.state.value}"
        if output.reason:
            description = f"{description} ({output.reason})"
        return Impulse(
            id=unique_id(),
            source=self._name,
            # "mind" is the DEFAULT_ROLES word for "this ghost's own cognition on another
            # timeline"; an emanation is exactly that. Not re-declared here: a local constant
            # would look like a contract while only copying a vocabulary.
            role="mind",
            priority=Priority.BACKGROUND,
            mode=ChallengeMode.next.value,
            complete=True,
            description=description,
            messages=[container],
        )

    def _fire(self, impulse: Impulse) -> None:
        """Offer one impulse to the mindflow — unless a recent loss asked us to hold."""
        if time.monotonic() < self._suppress_until:
            return
        fire = self._fire_impulse
        if fire is None:
            self._logger.warning(
                "emanation output buffered but not offered: no impulse bus (%s)",
                impulse.description,
            )
            return
        try:
            fire(impulse)
        except Exception:
            # The buffer still holds it: a dead bus is not a lost delivery yet.
            self._logger.exception("emanation impulse could not be offered: %s", impulse.id)

    # ── nucleus bus / arbitration ────────────────────────────────────────────

    def with_bus(
            self,
            signal_broadcast: Callable[[Signal], None],
            fire_impulse: Callable[[Impulse], None],
    ) -> None:
        self._signal_broadcast = signal_broadcast
        self._fire_impulse = fire_impulse

    def add_signal(self, signal: Signal) -> None:
        """No signal is addressed to this nucleus; the router never gets here."""
        self._logger.debug("emanation nucleus ignored signal %r", signal.id)

    def suppress(self, suppress_by: Impulse, suppressed: Impulse | None = None) -> None:
        # A lost arbitration is not a lost delivery: keep the buffer, and stop offering for a
        # moment so the same content does not fight the winner round after round.
        self._suppress_until = time.monotonic() + self._suppress_seconds

    def attended(self, impulse: Impulse) -> Impulse | None:
        """Deliver the whole buffer as one carrier — a burst arrives as one moment."""
        if not self._buffer:
            return impulse
        buffered = list(self._buffer)
        self._buffer.clear()
        messages = [message for item in buffered for message in item.messages]
        if not messages:
            return impulse
        return impulse.model_copy(update={
            "id": unique_id(),
            "priority": max(item.priority for item in buffered),
            "messages": messages,
            "role": "mind",
            "mode": ChallengeMode.next.value,
            "complete": True,
        })

    def ignored(self, impulse: Impulse) -> None:
        self._buffer = [item for item in self._buffer if item.id != impulse.id]

    def peek(self, no_stale: bool = True) -> Impulse | None:
        if no_stale:
            self._buffer = [item for item in self._buffer if not item.is_stale()]
        return self._best()

    def clear(self) -> None:
        self._buffer.clear()
        self._suppress_until = 0.0

    # ── lifecycle ────────────────────────────────────────────────────────────

    def is_running(self) -> bool:
        return self._running

    async def __aenter__(self) -> Self:
        if self._running:
            return self
        self._manager.on_output(self._on_output)
        self._running = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._running:
            return
        self._running = False
        self._manager.on_output(None)
        self.clear()

    # ── internals ────────────────────────────────────────────────────────────

    def _best(self) -> Impulse | None:
        if not self._buffer:
            return None
        # max() keeps the first maximum; ties stay in arrival order.
        return max(self._buffer, key=lambda item: item.priority_strength())
