"""The typed ghost-event protocol — general events every surface can agree on.

``GhostEvent`` (in ``ghost.py``) is the wire shape: ``(event, content, payload)``.
This module gives the *general* events — the ones a screen or a status surface
draws by convention — explicit models, so a consumer can read a payload by its
fields instead of by a hand-rolled dict.

Wire compatibility: ``GhostEventModel.to_ghost_event(content=...)`` serialises the
model fields into ``payload`` and keeps ``event`` / ``content`` exactly where they
were. The wire shape does not change.

Two deliberate rules:

* ``GhostEventModel`` holds **payload fields only** — no content string by default.
  ``to_ghost_event`` is an explicit construction: the caller passes ``content``.
  Building the wire object is where future envelope work (a uid, a timestamp, ...)
  will land, so producers never construct ``GhostEvent`` by hand for a typed event.
* A model may carry a ``content`` field itself when the summary *is* part of the
  event's data (``GhostContext``); its ``to_ghost_event`` routes that field to the
  wire's ``content``.

Custom events are allowed: a ghost may still emit a raw ``GhostEvent`` with its own
``event`` name. Only the general events listed here are part of this protocol.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

from ghoshell_moss.core.blueprint.ghost import GhostEvent

__all__ = [
    "GhostEventModel",
    "GhostThinking",
    "GhostIdle",
    "GhostOutput",
    "GhostWait",
    "GhostReasoningDelta",
    "GhostContentDelta",
    "GhostToolCall",
    "GhostContext",
    "GHOST_EVENT_MODELS",
    "ghost_event_model",
    "parse_ghost_event",
]


class GhostEventModel(BaseModel, ABC):
    """Base of a typed general ghost event — payload only, wire built explicitly.

    Subclasses declare their payload as ordinary fields and return the wire event
    name from ``event_name()``. ``to_ghost_event(content=...)`` is the only place a
    typed event becomes a ``GhostEvent``: the summary string is passed in on purpose,
    because the wire object is the boundary future envelope fields (uid, ...) belong to.
    """

    model_config = ConfigDict(extra="ignore")

    @classmethod
    @abstractmethod
    def event_name(cls) -> str:
        """The namespaced wire event name (e.g. ``ghost/lifecycle/thinking``)."""
        raise NotImplementedError

    def to_ghost_event(self, content: str = "") -> GhostEvent:
        """Build the wire event for this payload; ``content`` is the one-line summary."""
        return GhostEvent(
            event=self.event_name(),
            content=content or "",
            payload=self.model_dump(mode="json"),
        )

    def to_ghost_event_topic(self, content: str = "") -> "GhostEventTopic":
        """Build the bus identity (a ``GhostEventTopic``) for this event."""
        # Lazy import: ``types.topics.ghost`` imports this package's ``GhostEvent`` at
        # module import time; importing it here keeps core → types free of a cycle.
        from ghoshell_moss.types.topics.ghost import GhostEventTopic

        return GhostEventTopic(**self.to_ghost_event(content).model_dump())

    @classmethod
    def from_ghost_event(cls, event: GhostEvent) -> Self:
        """Recover the typed model from a wire event's payload."""
        data = dict(event.payload)
        if "content" in cls.model_fields:
            data.setdefault("content", event.content)
        return cls.model_validate(data)


class GhostThinking(GhostEventModel):
    """The ghost is thinking — a state light, no payload."""

    @classmethod
    def event_name(cls) -> str:
        return "ghost/lifecycle/thinking"


class GhostIdle(GhostEventModel):
    """The ghost is not thinking — a state light, no payload."""

    @classmethod
    def event_name(cls) -> str:
        return "ghost/lifecycle/idle"


class GhostOutput(GhostEventModel):
    """The whole of what one turn said, as one string."""

    text: str = Field(default="", description="the turn's full visible text")

    @classmethod
    def event_name(cls) -> str:
        return "ghost/output"


class GhostWait(GhostEventModel):
    """The ghost is waiting — the one line it is waiting for (``wait_next(expect=...)``)."""

    expect: str = Field(default="", description="one line: what the ghost is waiting for; empty = nothing")
    timeout: float | None = Field(default=None, description="optional wait timeout in seconds")
    prepared: bool = Field(default=False, description="whether wait_next left a prepared CTML to fire")

    @classmethod
    def event_name(cls) -> str:
        return "ghost/wait"


class GhostReasoningDelta(GhostEventModel):
    """A chunk of the model's reasoning stream, in arrival order."""

    text: str = Field(default="", description="the delta chunk (concatenate a contiguous run)")

    @classmethod
    def event_name(cls) -> str:
        return "ghost/reasoning/delta"


class GhostContentDelta(GhostEventModel):
    """A chunk of the model's visible answer stream, in arrival order."""

    text: str = Field(default="", description="the delta chunk (concatenate a contiguous run)")

    @classmethod
    def event_name(cls) -> str:
        return "ghost/content/delta"


class GhostToolCall(GhostEventModel):
    """A weakly-typed tool hint: which tool, why, and under which protocol.

    ``protocol`` tells which tool vocabulary the name belongs to (e.g. ``"dsh/tool/call"``);
    ``raw`` keeps the producer's original payload for surfaces that want more than the
    normalized hint. The wire event name is the ghost's own namespace (``ghost/tool/call``).
    """

    name: str = Field(default="", description="the tool name")
    description: str = Field(default="", description="the caller's one-line description, if any")
    protocol: str = Field(
        default="dsh/tool/call", description="the tool protocol the name belongs to"
    )
    raw: dict = Field(default_factory=dict, description="the producer's raw payload")

    @classmethod
    def event_name(cls) -> str:
        return "ghost/tool/call"


class GhostContext(GhostEventModel):
    """Context-window accounting — emitted at the end of a turn (and after a compact).

    ``content`` is a plain string field: the English line the producer composes for
    display. The numbers are the payload: ``window`` is the denominator the percent
    is relative to (for an ego, its configured compact threshold — not the model's
    raw window), ``used`` is the prompt size of the last call (uncached input +
    cache read), and the cache / output counts come from the same usage record.
    """

    content: str = Field(
        default="",
        description="one-line English summary for display (composed by the producer)",
    )
    window: int = Field(default=0, description="the window the percentage is relative to")
    used: int = Field(default=0, description="current prompt size (uncached input + cache read)")
    percent: float = Field(default=0.0, description="used / window * 100")
    cache_read: int = Field(default=0, description="cache-read tokens of the last call")
    cache_write: int = Field(default=0, description="cache-write tokens of the last call")
    output: int = Field(default=0, description="output tokens of the last call")
    compact_at: int = Field(default=0, description="token threshold where auto compact triggers (0 = off)")
    soon: bool = Field(default=False, description="the next compaction is near / pending")

    @classmethod
    def event_name(cls) -> str:
        return "ghost/context"

    def to_ghost_event(self, content: str = "") -> GhostEvent:
        """The model's own ``content`` field rides the wire; the payload has the numbers."""
        return GhostEvent(
            event=self.event_name(),
            content=content or self.content,
            payload=self.model_dump(mode="json", exclude={"content"}),
        )


GHOST_EVENT_MODELS: tuple[type[GhostEventModel], ...] = (
    GhostThinking,
    GhostIdle,
    GhostOutput,
    GhostWait,
    GhostReasoningDelta,
    GhostContentDelta,
    GhostToolCall,
    GhostContext,
)

_BY_EVENT_NAME: dict[str, type[GhostEventModel]] = {
    model.event_name(): model for model in GHOST_EVENT_MODELS
}


def ghost_event_model(event_name: str) -> type[GhostEventModel] | None:
    """The typed model declared for a wire event name, or None for a custom event."""
    return _BY_EVENT_NAME.get(event_name)


def parse_ghost_event(event: GhostEvent) -> GhostEventModel | None:
    """Recover the typed model for a general event; None for custom/unparseable ones."""
    model = _BY_EVENT_NAME.get(event.event)
    if model is None:
        return None
    try:
        return model.from_ghost_event(event)
    except Exception:  # noqa: BLE001 — a malformed custom payload is not a protocol error
        return None
