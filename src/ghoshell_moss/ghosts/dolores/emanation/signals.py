"""Signal contracts for emanations — input addressed to a loop, output back to the ghost.

An emanation is driven by signals rather than by a shared object graph. The input signal
carries the address (``kind/name``), the queue op, and the messages; the output signal
carries the loop's output back to the ghost, where the emanation nucleus wraps it into an
impulse. The two signal names are the whole routing key; the metadata is the typed payload.

Build signals with the class-level ``build`` functions, not the generic ``to_signal`` sugar:
the emanation protocol owns its envelope, and a kind may override the builder.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ghoshell_moss.core.blueprint.mindflow import Priority, Signal, SignalMeta, SignalName
from ghoshell_moss.message import Message

__all__ = [
    "EMANATION_INPUT_SIGNAL",
    "EMANATION_OUTPUT_SIGNAL",
    "EmanationInputSignalMeta",
    "EmanationOutputSignalMeta",
]

EMANATION_INPUT_SIGNAL = "dolores/emanation/input"
"""Input side: address one live loop and deliver messages into its queue."""

EMANATION_OUTPUT_SIGNAL = "dolores/emanation/output"
"""Output side: one loop's output, wrapped into an impulse by the emanation nucleus."""

EmanationInputOp = Literal["inject", "interrupt"]
"""The queue protocol: ``inject`` queues for the next turn; ``interrupt`` cancels the current
turn and queues the messages for the next one."""


class EmanationInputSignalMeta(SignalMeta):
    """Address one live emanation loop and deliver messages to it.

    ``emanation_name`` is ``kind/name`` — the same address the runtime registry uses. The
    signal's ``messages`` are the payload; this metadata only says where it goes and how it
    enters the loop.
    """

    emanation_name: str = Field(
        description="kind/name of the target emanation loop",
    )
    op: EmanationInputOp = Field(
        default="inject",
        description="inject (queue) or interrupt (cancel the current turn, then queue)",
    )

    @classmethod
    def signal_name(cls) -> SignalName:
        return EMANATION_INPUT_SIGNAL

    @classmethod
    def priority(cls) -> Priority:
        return Priority.NOTICE

    @classmethod
    def build(
            cls,
            emanation_name: str,
            *,
            op: EmanationInputOp = "inject",
            messages: list[Message] | None = None,
            description: str = "",
            stale_timeout: float = 0,
    ) -> Signal:
        """The emanation input envelope — the dedicated send path, not the generic sugar."""
        meta = cls(emanation_name=emanation_name, op=op)
        return Signal(
            name=EMANATION_INPUT_SIGNAL,
            messages=list(messages or []),
            metadata=meta.model_dump(exclude_defaults=True, exclude_none=True),
            description=description,
            priority=cls.priority(),
            stale_timeout=stale_timeout,
        )


class EmanationOutputSignalMeta(SignalMeta):
    """One loop output addressed back to the ghost.

    ``emanation_name`` is ``kind/name``. ``turn`` / ``coord`` locate the producing span,
    and ``final`` marks the loop's last output. The signal's ``messages`` carry the body;
    the metadata only identifies the source.
    """

    emanation_name: str = Field(
        description="kind/name of the source loop",
    )
    owner: str = Field(
        default="",
        description=(
            "the memento owner holding the producing branch; empty = the ghost's own owner. "
            "The ego reads the span with this owner and ``coord``."
        ),
    )
    turn: int = Field(
        default=0,
        description="the loop turn that produced this output",
    )
    coord: str = Field(
        default="",
        description="memento coordinate of the producing span, when there is one",
    )
    final: bool = Field(
        default=False,
        description="the loop has finished; this is its last output",
    )

    @classmethod
    def signal_name(cls) -> SignalName:
        return EMANATION_OUTPUT_SIGNAL

    @classmethod
    def priority(cls) -> Priority:
        return Priority.NOTICE

    @classmethod
    def build(
            cls,
            *,
            emanation_name: str,
            messages: list[Message] | None = None,
            description: str = "",
            owner: str = "",
            turn: int = 0,
            coord: str = "",
            final: bool = False,
    ) -> Signal:
        """The emanation output envelope — the dedicated send path, not the generic sugar."""
        meta = cls(
            emanation_name=emanation_name,
            owner=owner,
            turn=turn,
            coord=coord,
            final=final,
        )
        return Signal(
            name=EMANATION_OUTPUT_SIGNAL,
            messages=list(messages or []),
            metadata=meta.model_dump(exclude_defaults=True, exclude_none=True),
            description=description,
            priority=cls.priority(),
        )
