"""EgoLifecycle — the strongly typed listener registry for the ego's lifecycle.

This is the **registration surface** modules see. It deliberately exposes no ``fire``:
the ego is the only lifecycle driver, and a second trigger source would be a lie about
causality. The concrete bus (``EgoLifecycleBus``) owns firing and the task set; modules
only register and discard listeners.

Blocking is a property of the **phase**, not of a listener. Each ``on_*`` docstring
states whether the ego waits for that phase. A listener that needs ordering or a
lifecycle side effect is not a listener — that is a pipeline stage.

Event types are plain frozen dataclasses: strong types are the contract, and the
callback signature names the event it receives.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TypeAlias

__all__ = [
    "CommitEvent",
    "CommitNoteEvent",
    "Discard",
    "EgoLifecycle",
    "ListenerResult",
    "PreShutdownResult",
    "ShutdownEvent",
    "StartupEvent",
    "StepEndEvent",
    "ThinkingExitEvent",
    "ThinkingStartEvent",
]

Discard: TypeAlias = Callable[[], None]
"""Remove a previously registered listener. Idempotent."""

ListenerResult: TypeAlias = Awaitable[None] | None
"""A listener may be async or sync; a sync listener returns None and runs in a thread."""

PreShutdownResult: TypeAlias = Awaitable[str | None] | str | None
"""A pre-shutdown check may return an optional note (str) — shown to the ghost."""


@dataclass(frozen=True, slots=True)
class StartupEvent:
    """The ghost is starting: modules may initialize before the first turn."""

    mode: str = ""


@dataclass(frozen=True, slots=True)
class ThinkingStartEvent:
    """A thinking frame is about to enter its model call."""

    seq: int
    turn: int = 0
    effort: str = ""


@dataclass(frozen=True, slots=True)
class ThinkingExitEvent:
    """A thinking frame has left its model call (or failed to)."""

    seq: int
    ok: bool = True


@dataclass(frozen=True, slots=True)
class CommitEvent:
    """An anchor became durable: the coordinate exists and its span is fixed.

    ``at`` is the anchor's own ``created`` instant — the commit's clock, not the note's.
    A note can land after midnight; the day the anchor belongs to is the day it was made.
    """

    commit_id: str
    coord: str
    at: datetime
    branch: str = ""
    # The memento owner the coordinate resolves under — a coordinate is unique within one.
    owner: str = ""


@dataclass(frozen=True, slots=True)
class CommitNoteEvent:
    """A commit's note is ready — the span is now readable as a note."""

    commit_id: str
    note: str
    branch: str = ""


@dataclass(frozen=True, slots=True)
class StepEndEvent:
    """One dsh step has ended: its tool result is in the log, the next step has not begun.

    ``seq`` is the log position of the ``step/end`` event — the anchor a per-step watcher
    reads the session at. ``step`` is the step's own number inside ``turn``; a ticket issued
    at step N must not start before step N ends, which is exactly the edge this event marks.
    """
    session_id: str
    turn: int = 0
    step: int = 0
    seq: int = 0


@dataclass(frozen=True, slots=True)
class ShutdownEvent:
    """The ghost is shutting down; pre-shutdown checks run before the close."""

    reboot: bool = False


class EgoLifecycle(ABC):
    """Register lifecycle listeners. The ego fires; this surface only observes.

    Registration returns a :data:`Discard`; call it once to unregister. A listener
    must be order-independent against other listeners of the same phase: the bus may
    run them in parallel, and no registration order is promised.

    **Threading is part of the contract**: a listener runs on the loop, whichever shape it has.
    A sync listener runs inline — it must be cheap and must not block — and an async one is
    awaited there. Neither is moved to a worker thread for you; a listener that needs one asks
    for it explicitly, so "runs where it was written" stays true.
    """

    @abstractmethod
    def on_startup(self, callback: Callable[[StartupEvent], ListenerResult]) -> Discard:
        """Register a startup listener.

        **Blocking phase**: the ghost waits for every startup listener before the
        first turn. Keep listeners fast; do not wait on external I/O here.
        """

    @abstractmethod
    def on_thinking_start(self, callback: Callable[[ThinkingStartEvent], ListenerResult]) -> Discard:
        """Register a pre-thinking listener.

        **Blocking phase**: fired before the thinking frame's enter RPC; the ghost
        waits for every listener. Keep listeners fast.
        """

    @abstractmethod
    def on_thinking_exit(self, callback: Callable[[ThinkingExitEvent], ListenerResult]) -> Discard:
        """Register a post-thinking listener.

        **Non-blocking phase**: fired after the exit RPC; listeners run as tasks.
        Exceptions are logged and never propagated to the ego.
        """

    @abstractmethod
    def on_commit(self, callback: Callable[[CommitEvent], ListenerResult]) -> Discard:
        """Register an anchor listener.

        **Non-blocking phase**: fired when an anchor becomes durable; listeners run as
        tasks. Exceptions are logged and never propagated to the ego.
        """

    @abstractmethod
    def on_commit_note(self, callback: Callable[[CommitNoteEvent], ListenerResult]) -> Discard:
        """Register a commit-note listener.

        **Non-blocking phase**: fired when a commit's note becomes ready; listeners
        run as tasks. Exceptions are logged and never propagated to the ego.
        """

    @abstractmethod
    def on_step_end(self, callback: Callable[[StepEndEvent], ListenerResult]) -> Discard:
        """Register a step-end listener.

        **Non-blocking phase**: the dsh session event stream is dispatched serially and
        awaits each handler, so a slow listener would stall every later event. The bus
        schedules listeners as tasks; they must not block the dispatch (spawn, do not
        await model calls). Exceptions are logged and never propagated to the ego.
        """

    @abstractmethod
    def on_shutdown(self, callback: Callable[[ShutdownEvent], PreShutdownResult]) -> Discard:
        """Register a pre-shutdown check.

        **Blocking phase**: when the ghost shuts down, every registered check is called
        *concurrently* and the shutdown waits for all of them. A check returns an optional
        note (str) — the notes are collected and shown to the ghost as the shutdown
        command's result. Raising is reported as an error line, never a veto.
        """
