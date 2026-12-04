"""A dsh session reference — a lightweight coordinate locating one turn span of a session.

DshSessionRef is a coordinate, not a snapshot: it locates and carries no history. Everything
that restores one (read / seed / fork) rebuilds from the live source session's log, and the
self-describing fields inside a ref (preset / title / cwd) exist so that "what this session is"
can be read without a dsh connection — they are not restoration input.

The location is a **half-open turn span**: ``(start_turn, end_turn]`` — **the lower bound is
open, the upper bound is closed**. Turn ``start_turn`` belongs to the **previous** span (it is
that ref's ``end_turn``), so this span does not cover it again; turn ``end_turn`` is included.
Adjacent spans therefore meet exactly (``(0,1] (1,2] (2,3]``), and a new span's lower bound
copies the old ``end_turn`` verbatim — no +1. ``start_turn == end_turn`` is the empty span.
``start_seq`` / ``end_seq`` are the log event seqs at either end, and either may be absent.

- **turn is the primary coordinate; seq is a derived accelerator.** The turn index is the
  stable semantic anchor for "which turn", and a ref keeps it for the long haul; seq is an
  internal position inside one log, looked up from the turn when it was not recorded (the
  ``turn/start`` / ``turn/end`` events each carry ``data.turn``).
- It covers both orderings: a ref produced mid-turn (turn only, seq still to come) and a commit
  after turn/end (end_seq filled in).

Restoration semantics (see ``trajectory.seed_from_log`` / ``session.fork``):
- ``end_turn`` / ``end_seq`` decide the seed's cut point (after the ``turn/end`` of
  ``end_turn``, with ``end_turn`` included in the seed).
- ``start_turn`` / ``start_seq`` only decide the read window's left end (open) and take no part
  in the seed.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from ghoshell_dsh.blueprint.anchor import DshSessionAnchor

__all__ = ["DshSessionRef"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DshSessionRef(BaseModel):
    """A coordinate pointing at one turn span of a dsh session.

    The fields come in two kinds:
    - locating (turn primary, seq secondary; the span is closed at both named ends, and seq may
      be absent).
    - self-describing (preset / title / cwd / created), for readability only; they take no part
      in restoration.
    """

    session_id: str = Field(description="locating: which dsh session.")

    start_turn: int = Field(
        description=(
            "locating (primary): the span's left turn index, **open** (that turn belongs to the "
            "previous span)."
        ),
    )
    end_turn: int = Field(
        description=(
            "locating (primary): the span's right turn index, **closed** (included). "
            "start_turn == end_turn is the empty span."
        ),
    )

    start_seq: int | None = Field(
        default=None,
        description="locating (derived): the log seq of start_turn's turn/start event; may be looked up from the turn.",
    )
    end_seq: int | None = Field(
        default=None,
        description="locating (derived): the log seq of end_turn's turn/end event; may be looked up from the turn.",
    )

    preset: str | None = Field(default=None, description="self-describing: the agentPreset, for reference.")
    title: str | None = Field(default=None, description="self-describing: the session title, for reference.")
    cwd: str | None = Field(default=None, description="self-describing: the session cwd, for reference.")
    created: datetime = Field(default_factory=_utc_now, description="when this ref was made.")

    def to_anchor(
        self,
        *,
        at: Literal["start", "end"] = "end",
        note: str | None = None,
    ) -> DshSessionAnchor:
        """Fold this span into an anchor — take one of its ends.

        Why the conversion exists: a ref records a **span** (the memento claim that "this is
        what happened across this stretch"), while an anchor records **a point** (handed to
        another process as "look forward from here"). They are two granularities of one
        coordinate, not two concepts, so the conversion has to be explicit — and it has to admit
        that it is **lossy**:

        - folding a span into a point **drops the left end** — reading the same stretch again
          means taking the ref again; an anchor cannot be unwound back into one;
        - ``seq`` is the primary coordinate: when a ref recorded only turns and ``end_seq`` is
          empty, the folded anchor would carry ``seq=None``, and None inside an anchor means
          "the start of the session" — something else entirely. So this method **requires a seq
          on that end**, and raises rather than guessing.

        The implementation lives on the anchor side (``from_ref``); this is only a place to
        write "I have a span, give me a point". The import is deferred so that models are not
        bound backwards to the layer above them in blueprint.
        """
        from ghoshell_dsh.blueprint.anchor import DshSessionAnchor

        seq = self.end_seq if at == "end" else self.start_seq
        if seq is None:
            raise ValueError(
                f"ref has no {at}_seq: a turn-only ref cannot become an anchor without guessing "
                f"(resolve the seq first, or keep the ref)"
            )
        return DshSessionAnchor.from_ref(self, at=at, note=note)
