"""Emanation — one kind, its loops, and the registry that hosts them.

An emanation is **a direction the ghost runs in parallel with itself**: a kind declares how to
start one, a module hosts the ones that are running, and a loop is one run.

## What the ego sees

- **the kind channel** — one per kind, and its only job is starting an instance of that kind.
  Listing and stopping are the same everywhere, so they live once on the root channel. Commands
  return receipts; results never come back this way.
- **the named notice on that channel** — the state face. One fragment per live instance
  (``queued`` / ``progress`` / ``idled``), omitted when the run is gone: appearing, changing and
  disappearing are all free, because the framework re-sends a fragment only when its text does.
- **`EmanationOutput`** — what a loop produces and what the ego reads. The only result vocabulary
  that crosses the boundary.
- **the session's channel** — what the run *is* (progress / result / question), declared as tools.
  It belongs to the session, below this layer, because only a running session has a shell.

## Where a run begins

A run cannot start where it is requested. The ego asks for one inside a dsh step, but a loop is
forked from a **step edge**, and an edge only exists once a step ends. So a request is accepted,
held, and dispatched at the next edge — forked there, which means the run sees the very step that
asked for it, including the call that created it. The coordinate travels with the run and is
never re-read: a later edge cannot retarget a run that was already dispatched.

Every accepted run ends in an output — including the ones that never started, because the module
closed or because the ego session they waited on was rebuilt. "It ended" is something the ego is
told, never something it has to infer from a list.

## How a run ends

**stop** is cancellation with a deadline. Python cannot end a coroutine that refuses to end, so
past the deadline the task is abandoned rather than waited on: it keeps running, its outputs go
nowhere, and the fact is said once instead of hidden. There is no second graceful protocol — a
second contract per kind is a second way for a run to disagree with its module. A loop that wants
to finish something finishes it between outputs, and a cancelled loop closes what it opened in
``finally``. Shutting the ghost down is the same verb, applied to everything at once.

## Implementing a kind

Three objects, three places to write:

1. **`EmanationMeta`** — the declaration: description, ego instruction, default_child, and
   the factory. The manager calls the factory when the kind is loaded; nothing else constructs
   a module.
2. **module** — the kind's command surface, plus whatever the kind shares between its runs.
   Admission, dispatch, cancellation and cleanup belong to the base class: a kind that
   re-implements them is rebuilding it.
3. **loop** — the run itself: what it is called, what it may be started against, and one async
   function that is handed its module, opens a transport, works, publishes, and closes what it
   opened.

Output callbacks are synchronous by contract — they enqueue and return — because a run must not
be suspended by its own reporting.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, Generic, NamedTuple, Self, TypeVar

from ghoshell_container import IoCContainer
from pydantic import BaseModel, Field

from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.contracts.configs import ConfigType
from ghoshell_moss.core.blueprint.moment import Disposer, Observer
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.shell import MOSShell
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    DshRunResult,
    DshSession,
    DshSessionAnchor,
    SessionState,
)
from ghoshell_moss.ghosts.dolores.constants import NIRMANAKAYA_SESSION_SYMBOL
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.task import PROMPT_CACHE_TTL_SECONDS, EmanationTasks
from ghoshell_moss.ghosts.dolores.position import SessionPosition
from ghoshell_moss.message import Message

__all__ = [
    "DOLORES_EMANATION_PACKAGE",
    "EmanationAlreadyRunningError",
    "EmanationInfo",
    "EmanationLoop",
    "EmanationLoopState",
    "EmanationMeta",
    "EmanationModule",
    "EmanationNotRunningError",
    "EmanationOutput",
    "EmanationRef",
    "EmanationSession",
    "EmanationsConfig",
    "EmanationsManager",
    "settle_session",
]

DOLORES_EMANATION_PACKAGE = "DOLORES.emanations"
"""Where a ghost declares its kinds.

The runtime scans this package with the codex scanner and takes every module-level
``EmanationMeta`` instance it exposes. One instance per kind is the whole registration
protocol; an absent package is the ordinary empty state.
"""

_NAME = r"^[^/\s<>]+$"
"""An address segment. Neither a kind nor an instance name may contain ``/``, whitespace, or
``<``/``>``: the address is ``<kind>/<name>`` and must round-trip, and the name is also an XML
tag token in the channel's named notice, where those characters would break the frame."""


class EmanationInfo(BaseModel):
    """What an emanation is, before it has a session — the address the runtime routes by."""

    name: str = Field(
        pattern=_NAME,
        description="Instance name, unique within its kind. Must not contain '/'.",
    )
    description: str = Field(
        default="",
        description="One line for a human (and the ego) about this instance.",
    )
    kind: str = Field(
        pattern=_NAME,
        description="Kind name — the first half of the address.",
    )

    @property
    def unique_name(self) -> str:
        return f"{self.kind}/{self.name}"

    @classmethod
    def unpack(cls, address: str) -> Self:
        """``"deep_reasoning/alpha"`` → info. Raises ``ValueError`` on a malformed address.

        Only the address halves are recovered: a description belongs to the live registry, not
        to the address, so an unpacked info carries an empty one.
        """
        kind, sep, name = address.partition("/")
        if not sep or not kind or not name or "/" in name:
            raise ValueError(
                f"emanation address must be 'kind/name' with no extra '/', got {address!r}"
            )
        return cls(kind=kind, name=name)


class EmanationRef(BaseModel):
    """A read-only pointer to one emanation — where its body is, and how to reach it.

    A run is not the emanation: the session is disposable, the line and its desk are not. This
    model is what a kind hands the ego when it needs the durable coordinates — the memento line
    and its branch address, the branch directory and the workspace it opens in, the last
    session anchor, and the account the body's message box listens on. It is data, not a
    receipt; the kind's channel renders it on demand.
    """

    info: EmanationInfo
    state: str = Field(default="", description="The live face: running / parked / queued / idle / archived.")
    branch: str = Field(default="", description="Memento branch name — the line's display address.")
    branch_index: int = Field(default=0, description="Branch ordinal within the owner; 0 = unknown.")
    branch_id: str = Field(default="", description="Stable branch identity — opaque, for resolution.")
    branch_dir: str = Field(default="", description="The branch's own directory (memento storage).")
    workspace: str = Field(default="", description="The workspace/desk the body opens in.")
    mailbox: str = Field(default="", description="The body's default message-box address.")
    coord: str = Field(default="", description="Latest commit coordinate on the line, e.g. `3-7`.")
    anchor: DshSessionAnchor | None = Field(
        default=None,
        description="The last session anchor/fork point, when the line recorded one.",
    )


class EmanationLoopState(str, Enum):
    """What one output says about the run that produced it.

    Four values, and the split between who may publish which is the whole point:

    - ``progress`` / ``idled`` — the run's own words, published from inside ``run()``. ``idled``
      means the run is alive and waiting for input (a ``steer`` is what wakes it).
    - ``error`` / ``stopped`` / ``done`` — the module's verdict, never the run's: an exception,
      a cancellation, or a plain return. A run that dies must not also be the one reporting how.

    ``done`` is emitted when ``run()`` returns normally. Without it a finished run and a run that
    never existed look the same once the registry forgets it — and a normal return is the most
    common ending there is.
    """

    progress = "progress"
    # the states need manually recover by steer
    idled = "idled"
    error = "error"
    stopped = "stopped"
    done = "done"


class EmanationOutput(BaseModel):
    """One thing a loop produces — the only result vocabulary that reaches the ego."""

    info: EmanationInfo
    loop_id: str = Field(description="Identity of this run; never reused across restarts.")
    state: EmanationLoopState = Field(default=EmanationLoopState.progress)
    reason: str = Field(default="", description="Machine-readable cause on error/stopped.")
    messages: list[Message] = Field(
        default_factory=list,
        description="What the ego reads; shape is the loop's business.",
    )


_EMANATION_SUFFIXES = ("Emanation", "Meta")


def _to_snake_case(name: str) -> str:
    """``ExploreEmanation`` → ``explore``; ``DeepReview`` → ``deep_review``."""
    for suffix in _EMANATION_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
    head = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", head).lower()


class EmanationMeta(CAP, BaseModel, ABC):
    """One emanation kind's declaration — a CAP whose factory builds the kind's module.

    A declaration is exposed as a module-level instance in ``DOLORES_EMANATION_PACKAGE``. The
    runtime scans that package, calls :meth:`factory` on every declaration, and keys the
    resolved modules by :meth:`kind`.

    There is no per-kind config store; the declaration is the config. A global
    :class:`EmanationsConfig` carries the system switch and the kind filters.

    The class is a CAP so the ghost's code space indexes kinds beside its other capabilities:
    the class docstring is the discovery line, ``description`` is the why/when, and
    ``ego_instruction`` is what the kind's channel says. ``load`` imports a declaration at
    runtime — the class identity is the hot-edit surface, not a boot-time manifest.
    """

    default_child: bool = Field(
        default=False,
        description=(
            "Load this kind at boot and keep its channel in the default child set. A kind "
            "without it is listed in the notice until `load`."
        ),
    )
    description: str = Field(
        description="Why/when the ego should use this kind — the discoverable half.",
    )
    ego_instruction: str = Field(
        description="How to use this kind's channel — only what the command signatures cannot say.",
    )

    @classmethod
    def kind(cls) -> str:
        """The unique kind name — the first half of every instance's address."""
        return _to_snake_case(cls.__name__)

    @abstractmethod
    def factory(self, container: IoCContainer) -> EmanationModule:
        """Build this kind's module — exactly once per process, by the manager."""

    def new_info(self, name: str, description: str) -> EmanationInfo:
        return EmanationInfo(
            kind=self.kind(),
            name=name,
            description=description,
        )


class EmanationNotRunningError(AttributeError):
    """The module or the named instance is not running."""


class EmanationAlreadyRunningError(AttributeError):
    """An instance with this name is already running under the module."""


DEFAULT_LOOP_TTL = 300.0
"""Default wait TTL (seconds) of a parked emanation loop — the ceiling before the run ends."""

_PARK_PROBE = 5.0
"""Longest single wait between checks of the parked loop's clock and message-box hint."""


class _Inbox(NamedTuple):
    """What a message-box wake pulled out of the inbox, plus other hinted rooms."""

    messages: list[Message]
    others: list[str]
    hint: Message | None = None


class EmanationLoop(ABC):
    """One run of one kind.

    A loop is what a run *is* before it happens: an address, a coordinate it may be started
    against, and one async function. Everything the run holds — the session, the shell, the epoch
    context, the memento branch — is opened and closed inside ``run()``, by the one method that
    also owns the failure. Nothing exists before the coordinate does, which is why there is no
    second lifecycle hook to write.

    A run is handed the module that accepted it — it does not hold one. That is the only thing a
    loop needs from the outside, it is needed only while running, and passing it in keeps the
    lifetime honest: the module owns the loop, the loop borrows the module, and neither has to be
    torn down afterwards. It is also what keeps ``validate_against`` a real check, since the loop
    can no longer point at a reference it happens to hold.

    A kind exposes whatever commands the ego needs through its channel
    (``module.build_ego_channel``); the abstract surface here is only what the module must call.

    ## Waiting TTL — every kind's waiting state

    A loop that waits for its next input is a *parked* run: its session stays open, and only a
    message-box wake or the wait ceiling ends the wait. That ceiling is the **TTL**, and it is
    a protocol point every kind that parks must implement the same way:

    - ``ttl`` — the current ceiling in seconds. A kind config chooses the default; the module
      or a caller may extend it with ``set_ttl`` (an active wait's deadline moves with it).
      Activity — a message, a busy session — restarts the clock.
    - **warm ping** — a parked session's provider prefix cache cools after about 4.5 minutes
      (``PROMPT_CACHE_TTL_SECONDS``). A wait that outlasts that window pings the session once
      per window through ``EmanationTasks.ping`` so the next real turn still hits the warm
      cache family. A ping is not activity and never resets the TTL.
    - the shared ``_park`` implementation below owns the clock, the message-box wake race and
      the warm window. A kind waiting on the message box calls it instead of writing its own; a
      kind whose wait is a condition over other emanations (a group wait) owns its own park and
      reuses only ``_warm``.

    ``EmanationLoop.__init__`` wires the TTL fields; a subclass calls
    ``super().__init__(ttl=..., warm_interval=...)`` with its config default and attaches its
    connection once it has one through ``_bind_tasks``.
    """

    def __init__(
            self,
            *,
            ttl: float = DEFAULT_LOOP_TTL,
            warm_interval: float = PROMPT_CACHE_TTL_SECONDS,
    ) -> None:
        value = float(ttl)
        if value <= 0:
            raise ValueError("emanation loop ttl must be positive")
        self._ttl = value
        self._warm_interval = float(warm_interval)
        self._park_deadline: float | None = None
        self._tasks: EmanationTasks | None = None

    @property
    def ttl(self) -> float:
        """The wait TTL in seconds — public-internal: notices, module callers and tests read it."""
        return self._ttl

    def set_ttl(self, ttl: float) -> None:
        """Set the wait TTL; when a wait is active, its deadline moves with the new value."""
        value = float(ttl)
        if value <= 0:
            raise ValueError("emanation loop ttl must be positive")
        self._ttl = value
        if self._park_deadline is not None:
            self._park_deadline = time.monotonic() + value

    def _bind_tasks(self, connection: Any, *, logger: logging.Logger | None = None) -> None:
        """Give the waiting state its off-record caller (the warm ping's transport)."""
        if connection is not None and self._tasks is None:
            self._tasks = EmanationTasks(connection, logger=logger)

    async def _warm(self, session: EmanationSession) -> None:
        """One off-record ping over the provider's prefix-cache window; failures are logged."""
        if self._tasks is None:
            return
        try:
            anchor = await session.to_anchor()
            await self._tasks.ping(anchor)
        except Exception:
            log = getattr(self, "_logger", None) or logging.getLogger("moss.emanation")
            log.info(
                "%s: warm ping failed for %s", self.info.kind, self.unique_name, exc_info=True,
            )

    @staticmethod
    def _drain_inbox(session: EmanationSession) -> _Inbox | None:
        """Pull the inbox messages and other hinted rooms out of the session, when it can."""
        reader = getattr(session, "read_inbox", None)
        if not callable(reader):
            return None
        try:
            messages, others = reader()
        except Exception:
            return None
        return _Inbox(messages=list(messages), others=list(others))

    async def _park(self, session: EmanationSession) -> _Inbox | Message | None:
        """Wait for the next message — a visible message-box update, or a quiet TTL expiry.

        Idling drains the inbox first: unread inbox messages are pulled out and carried to the
        turn as inputs, not left for a `read` call. A wait that outlasts the provider's prefix
        cache window sends one warm ping per window; it does not count as activity.
        """
        drained = self._drain_inbox(session)
        if drained is not None and (drained.messages or drained.others):
            return drained
        hint: asyncio.Future | None = None
        now = time.monotonic()
        self._park_deadline = now + self._ttl
        next_warm = now + self._warm_interval if self._warm_interval > 0 else float("inf")
        try:
            while True:
                now = time.monotonic()
                remaining = (self._park_deadline or now) - now
                if remaining <= 0:
                    return None
                if now >= next_warm:
                    # The provider's prefix cache is about to go cold: one ping keeps the next
                    # real turn on the same warm family. A ping is not activity — no reset.
                    await self._warm(session)
                    next_warm = time.monotonic() + self._warm_interval
                    continue
                timeout = min(_PARK_PROBE, remaining, max(0.0, next_warm - now))
                if hint is None or hint.done():
                    hint = asyncio.ensure_future(session.wait_messagebox_hint(timeout))
                await asyncio.wait({hint}, timeout=timeout)
                if hint.done():
                    message = hint.result()
                    hint = None
                    if message is not None:
                        drained = self._drain_inbox(session)
                        if drained is None:
                            return message
                        if drained.messages or drained.others:
                            return drained._replace(hint=message)
                        # A stale hint: nothing is unread anymore — keep waiting.
                if await session.is_busy():
                    now = time.monotonic()
                    self._park_deadline = now + self._ttl
                    if self._warm_interval > 0:
                        next_warm = now + self._warm_interval
        finally:
            self._park_deadline = None
            if hint is not None and not hint.done():
                hint.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await hint

    @property
    @abstractmethod
    def id(self) -> str:
        """Identity of this run — it rides every ``EmanationOutput.loop_id``.

        Unique among the runs alive at one time: the module keys its bookkeeping by it, so an id
        shared by two live runs would merge two conversations into one signal.
        """

    @property
    @abstractmethod
    def info(self) -> EmanationInfo:
        """The address and description this instance routes by."""

    @property
    def unique_name(self) -> str:
        return self.info.unique_name

    @property
    def depend_next_ego_step(self) -> bool:
        """Whether this run must be forked from the ego's *next* step edge, or may start now.

        Both fork the ego session; they differ in the coordinate. Queued (the default) waits for
        the next edge, which is the one that carries the request itself. Immediate forks at the
        last edge the module saw — ``None`` before the first, meaning a session that inherits no
        conversation — and is for work that need not see what the ego is saying now.
        """
        return True

    @abstractmethod
    def validate_against(self, module: EmanationModule) -> None:
        """Refuse a loop that cannot be started against this module.

        Checked on the loop's own declarations — what it is, what it needs to run — and free of
        side effects, because it is the last point where a refusal can still reach a caller.
        """

    @property
    @abstractmethod
    def session(self) -> EmanationSession:
        """The transport, while the run holds it open.

        A kind reaches its own live session through its channel commands; nothing in the module
        reads this. Before the task starts and after it ends there is no transport to return.
        """

    @abstractmethod
    def state_notice(self) -> str:
        """the state of this loop, for emanation channel named notice"""
        ...

    @abstractmethod
    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        """Drive the run until it ends.

        ``module`` is the one that accepted this run, handed over for the duration of the call:
        it is what the transport is built from, and nothing else about it belongs to the loop.

        The coordinate is the edge this run was dispatched for. The transport is built from it
        here, so the fork cut and the ghost's own instruction and memory are read at one instant
        — the moment the run starts.

        Publish the run's own states as it goes; its ending is the module's to report, so a run
        that dies cannot also be the one that says it survived. Close what you opened — this is
        the only owner — and let cancellation through: it is how a run ends.
        """

    def new_output(self, state: EmanationLoopState, *messages: Message | str, reason: str = '') -> EmanationOutput:
        _messages: list[Message] = []
        for msg in messages:
            if isinstance(msg, str):
                _msg = Message().with_content(msg)
                _messages.append(_msg)
            elif isinstance(msg, Message):
                _messages.append(msg)
            else:
                raise AttributeError(f"Unknown message type {type(msg)}")
        return EmanationOutput(
            info=self.info,
            loop_id=self.id,
            state=state,
            reason=reason,
            messages=_messages,
        )


LOOP = TypeVar("LOOP", bound=EmanationLoop)


def catalog_brief(names: Sequence[str], noun: str, *, newest: int = 3) -> str:
    """``3 lines · latest: a, b, c`` — the shared shape of a kind's persistent brief.

    A brief is a memory fact: a kind keeps its inventory index in memory (built once at open,
    kept current by its own verbs) and hands the manager this one clause. Nothing here may
    read a file or a memento line — the catalog refresh calls it often.
    """
    ordered = [name for name in names if name]
    if not ordered:
        return ""
    label = noun if len(ordered) == 1 else f"{noun}s"
    text = f"{len(ordered)} {label}"
    if newest > 0:
        text += " · latest: " + ", ".join(ordered[-newest:])
    return text


class EmanationModule(Generic[LOOP], ABC):
    """The live half of one kind: the runs it holds, and the face the ego reads.

    One module per loaded kind per process, built and opened by the manager. **The manager owns
    every loaded module**: it opens on `load` and closes on `unload`, and the ego's channel only
    views the module — a ``clear`` on that channel never tears down its runs.

    Entering a module is what makes it able to accept runs. ``_open`` is the shared, cheap part;
    anything expensive belongs to a run, which is where a session and a transport live.

    Two kinds of run live here and nowhere else: **queued** ones have been accepted but have no
    coordinate yet, **running** ones have a task. Only the module knows which, which is why the
    receipts and the state face are written here rather than in each kind.
    """

    @property
    @abstractmethod
    def meta(self) -> EmanationMeta:
        """
        the meta this module is created from
        """

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Whether the module is open — entered, and not yet closed again."""

    @abstractmethod
    def running_loops(self) -> dict[str, LOOP]:
        """A copy, keyed by instance name — the runs that own a task right now."""

    @abstractmethod
    def pending_loops(self) -> dict[str, LOOP]:
        """A copy, keyed by instance name — accepted runs waiting for a coordinate.

        A queued run holds nothing yet, so it needs no teardown; it still needs an ending.
        """

    @abstractmethod
    def loop_states(self) -> dict[str, str]:
        """The state face, keyed by instance name — what the channel's notice renders.

        Exactly ``queued`` (accepted, no task) | ``progress`` | ``idled`` (the last state the run
        published). An ended run is **absent**: omission is how a notice says "gone", and the
        framework announces it once, then for free.
        """

    def live_brief(self) -> str:
        """The runs this module holds in memory right now — ``2 running, 1 queued``, or ``""``."""
        parts: list[str] = []
        running = len(self.running_loops())
        queued = len(self.pending_loops())
        if running:
            parts.append(f"{running} running")
        if queued:
            parts.append(f"{queued} queued")
        return ", ".join(parts)

    def brief(self) -> str:
        """The live tail of this kind's catalog hint — counts and the newest few.

        Called on every root meta refresh, so it reads only memory: the default is
        :meth:`live_brief`. A kind with persistent records overrides it to append
        :func:`catalog_brief` over its in-memory inventory index — built once at ``_open`` and
        kept current by the kind's own verbs. A brief that reads a path or a memento line is
        a defect: refresh is per-step, and disk on the refresh path is fatal on small boards.
        """
        return self.live_brief()

    @abstractmethod
    def on_output(self, callback: Callable[[EmanationOutput], None]) -> Callable[[], None]:
        """Subscribe to what this kind's runs say. A callback enqueues and returns."""

    @abstractmethod
    async def add(self, loop: LOOP) -> str:
        """Accept one loop: the last point where a refusal still reaches a caller.

        What cannot be honored is refused here — the module is closed, the name is taken, the
        loop belongs elsewhere — and nothing is opened, so a queued run costs nothing while it
        waits. The receipt is the module's own, because the module is what knows whether the run
        started or is waiting for an edge.

        Async because the immediate path starts the run's task: anything that creates a task has
        to run on the loop, and the signature says so instead of leaving it to a comment.
        """

    @abstractmethod
    async def stop(self, name: str, reason: str = "") -> str:
        """End one instance: cancel and wait within the deadline; return a receipt.

        A queued one never started, so it is ended rather than cancelled — and says so.
        """

    @abstractmethod
    async def stop_all(self, reason: str = "") -> str:
        """Stop every instance of this kind — queued ones included — in parallel."""

    @abstractmethod
    async def tick(self, anchor: DshSessionAnchor) -> int:
        """Carry one ego step edge in: the scheduler's only input.

        Every queued run starts with this coordinate, which travels with it from here on. The
        module binds itself to one ego session: an edge from another session is not a coordinate
        anything here can be forked from, so the queue is ended instead.

        Async and **non-blocking**: it creates the runs' tasks and returns without waiting for
        any of them. It must be awaited on the loop, because that is where tasks are created.
        """

    @abstractmethod
    def as_ego_channel(self) -> PrimeChannel | None:
        """Build the ego-facing channel for this kind — or ``None`` for a headless kind.

        A headless module has runtime logic but no verbs: its runs are created by something else
        (a signal, a schedule, another module). It still appears in ``instances`` and can be
        stopped from there — an organ the ego cannot address is not an organ that is invisible.
        """

    @abstractmethod
    def new_emanation_session(
            self,
            *,
            name: str,
            description: str,
            position_paragraphs: Sequence[str] | None = None,
            anchor: DshSessionAnchor | None = None,
            workspace: Path | None = None,
            writable: Path | None = None,
            cwd: Path | None = None,
            main_commands: Callable[[PrimeChannel], None] | None = None,
            exclude_tools: list[str] | None = None,
            channels: Sequence[Channel] | None = None,
            epoch_context: dict[str, Callable[[], list[Message]]] | None = None,
            epoch_refreshers: Sequence[Callable[[], Awaitable[None]]] | None = None,
            provider: str = "",
            model: str = "",
            effort: str = "",
            turn_timeout: float | None = None,
            compact_after_turns: int | None = None,
            compact_notice: str = "",
            minimal: bool = False,
    ) -> EmanationSession:
        """Build one run's transport — bound now, opened when it is entered.

        Construction binds what the run is for: the connection, the ghost context, the sandboxed
        working directory. Nothing is created until the session is entered, so a loop calls this
        inside ``run`` and enters it straight away; between the two calls it holds nothing.

        :param name: unique within its kind.
        :param description: the human-facing line that rides the run's info.
        :param position_paragraphs: the kind's own paragraphs for the session position. The
            session builds the ``SessionPosition`` and renders the ``<session-position>``
            container; a kind never writes the frame around it.
        :param workspace: the cognitive scope — the session's cwd, relative paths, project docs.
        :param writable: the assigned workspace — the directory the session's session-position
            names as the place writes belong (a convention, not sandbox enforcement: every
            emanation runs with the ego's permissions). None carries a read-only marker instead.
        :param cwd: the directory the session stands in — independent of ``writable``, so a
            read-only-marked session can sit in a target directory. None falls back to
            ``writable``, then the project home.
        :param main_commands: a builder for the body's primary verbs (e.g. reply / commit).
            Applied to the main channel after the system primitives; not gated.
        :param anchor: the coordinate to fork from; None starts from an empty conversation.
        :param exclude_tools: inherited ego tools to disable — disabled, never hidden.
        :param channels: this body's organs. They are mounted as **gated** virtual children of
            the main channel: the model sees their catalog and mounts the one it needs.
        :param epoch_context: buckets re-delivered at every epoch boundary. The loop's motive
            belongs here: compaction may drop the conversation, never why the run exists.
        :param provider: model provider route to pin; empty inherits the ego's selection.
        :param model: model id to pin; empty inherits the ego's selection.
        :param effort: fixed thinking depth for this session; empty uses the model's default.
        :param turn_timeout: safety bound for one turn; None means the transport's own default.
        :param compact_after_turns: turn-budget fallback for compaction; None disables it.
        :param compact_notice: the text that replaces the compacted surface.
        :param minimal: skip the session-level extras — no default messagebox, no memory
            snapshot, no workspace ground; the epoch still carries the session position and
            the body's own (empty) facade baseline. For a one-shot body that needs no organs.
        """
        ...

    @abstractmethod
    async def __aenter__(self) -> Self:
        """要求实现可以反复 async with, 但启动后不可重入的生命周期边界."""

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """退出时应该清理所有资源, 同时允许重新打开."""


class EmanationsConfig(ConfigType):
    """The emanation organ's global config — the only non-code surface of the subsystem."""

    enabled: bool = Field(
        default=True,
        description="Whether the emanation organ is mounted at all.",
    )
    whitelist: list[str] | None = Field(
        default=None,
        description="When set, only these kinds are offered.",
    )
    blacklist: list[str] | None = Field(
        default=None,
        description="Kinds excluded from the root, whatever the whitelist says.",
    )
    description: str = Field(
        default="Your parallel selves — the channels that start and address them.",
    )
    channel_instruction: str = Field(
        default=(
            "The catalog lists every discovered kind — its static description and whether it is "
            "loaded. Only a **mounted** kind is a child channel, its verbs callable; every "
            "loaded but unmounted kind rides the notice as one hint line of counts and the "
            "newest few, and `mount(kind)` opens its channel (the hint is then dropped); "
            "`unmount(kind)` puts it back to a hint. `load` installs a kind from your code "
            "space; `unload` closes it (and unmounts it). Each kind's commands create instances "
            "of that kind, and what an instance produces reaches you later as an output, never "
            "as the command's return value. `instances` lists instances as `kind/name` behind a "
            "summary line (filters: kind/state/limit/offset) and `stop` stops one; "
            "`send(kind/name, text__)` leaves a message in that emanation's inbox "
            "(`emanation/kind/name:inbox`), and answers come back the same way. "
            "A create verb may take an `anchor` — an `owner/coord` memento anchor to fork "
            "from (`\"\"` starts a fresh session; omitted forks from your next step edge). The "
            "anchor may also be another emanation's memento anchor (emanation to emanation, not "
            "only the ego's); forking from a historical anchor misses the shared prefix cache, "
            "so weigh that cost before reaching back. When it helps, tell the human what you "
            "can run in parallel and with which verbs — so effort and cost stay a shared call."
        ),
        description="The root instruction; a kind's own instruction rides its child channel.",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "emanations"


class EmanationsManager(ABC):
    """The registry — custody, not policy.

    It holds the discovered kinds, the modules loaded from them, and the root channel. It never
    runs a loop: admitting, dispatching, cancelling and cleaning up belong to the module that
    owns them.
    What it does own is **addressability** — ``kind/name`` resolves to a module — and the
    **edge**: the moment an ego step ends, when every module is handed the same coordinate.

    Two wires are the implementation's, and neither is policy:

    - ``tick`` subscribes to the ego lifecycle's step end. A run accepted inside a step starts at
      the end of that same step; nothing else calls it.
    - every module's outputs are forwarded to :meth:`on_output`. The module relays what its runs
      say; the manager is where that becomes a signal, so priority and retention are decided once.

    It is a ghost-level service: the composition root builds and enters it once the shared
    context exists, registers it in IoC for the kind channels, and closes it on shutdown.
    """

    @property
    @abstractmethod
    def config(self) -> EmanationsConfig:
        ...

    @abstractmethod
    def manifest(self) -> dict[str, EmanationMeta]:
        """Every declared kind — the declaration layer, independent of what is running."""

    @abstractmethod
    def modules(self) -> dict[str, EmanationModule]:
        """Every loaded module, keyed by kind.

        Built from ``meta.factory(container)`` and entered by the manager; nothing else
        constructs or closes a module. ``default_child`` decides what is loaded at boot, not
        what stays alive — a kind loaded by `load` is held the same way.
        """

    @abstractmethod
    def kind_states(self) -> dict[str, tuple[str, str]]:
        """Each loaded kind's lifecycle state, and the reason when it is not running.

        ``running`` | ``not started`` | ``failed``. Read by the root notice and by
        ``instances``: a kind that is silent because it never started has to say so, otherwise
        the ego reads a dead organ as a healthy empty one.
        """

    @property
    @abstractmethod
    def logger(self) -> logging.Logger:
        ...

    @abstractmethod
    async def set_metas(self, *metas: EmanationMeta) -> None:
        """Replace the kind registry and load its default children — tests or embedding only."""

    @abstractmethod
    async def set_meta(self, meta: EmanationMeta) -> str:
        """Install or replace one kind at runtime — the incremental path, never a full rebuild.

        The kind is built first; only then is an older module of the same kind closed and
        swapped out, so a failed build leaves the running kind untouched. A replacement stops
        the old module's runs; the new module is entered by the manager, and its channel is a
        fresh object, so the root's next refresh sees the new verbs.

        The receipt is the manager's: what was loaded, whether it replaced something, and how
        many runs were stopped.
        """

    @abstractmethod
    async def unload(self, kind: str) -> str:
        """Close one loaded kind and drop it from the child surface — the explicit ending.

        The declaration stays in the registry: the kind is still listed in the notice and
        `load` brings it back. The module's runs are stopped; a queued or running run does not
        survive an unload. The next boot loads it again only when ``default_child`` says so.
        """

    @abstractmethod
    async def load_spec(self, spec: str) -> str:
        """Load one or more declarations from a code-space spec — the `load` command's backend.

        The spec grammar is the one ``on_idle`` uses for caps, minus the ``cap:`` prefix::

            module                      scan the module's module-level EmanationMeta instances
            module:Class(k=v)           instantiate a declaration class with literal kwargs
            module:instance             use a module-level declaration instance as-is

        The module is reloaded before the declaration is read, so loading is the moment a
        changed kind takes effect. An import, build or config-filter failure is returned as a
        receipt; the previously loaded kind of the same name stays in place.
        """

    @abstractmethod
    def mounted_kinds(self) -> set[str]:
        """The kinds whose channel is currently a child of the root — the ego's open view.

        Loading a kind only makes its module live; its channel joins the child tree when the
        ego mounts it (`mount(kind)`) and leaves when it unmounts (`unmount(kind)`). Until
        then the kind appears only as a hint on the root notice — a line of counts and the
        newest few — so an unused kind costs the facade no instructions and no verbs.
        """

    @abstractmethod
    async def mount(self, kind: str) -> str:
        """Open one loaded kind's channel to the ego — add it to the mounted set."""

    @abstractmethod
    async def unmount(self, kind: str) -> str:
        """Put a mounted kind's channel away again — back to a root-notice hint."""

    @abstractmethod
    def on_output(self, callback: Callable[[EmanationOutput], None] | None) -> None:
        """Install (or clear, with None) the output hook.

        This is where a run's word becomes a signal, so priority, ordering and retention are
        decided once.
        """

    # ── lifecycle: the manager answers for the edge and for the root channel ──

    @abstractmethod
    async def tick(self, anchor: DshSessionAnchor) -> int:
        """Hand one step edge to every open module; return how many runs started.

        The other half of admission: a run accepted now starts at the next edge, and this is
        where the edge arrives. One kind that fails costs its own queue, never another's.

        Non-blocking: each module only creates tasks, so the await never waits for a run — it
        exists because task creation is loop-bound, and this must say so.
        """

    @abstractmethod
    def as_ego_channel(self) -> PrimeChannel:
        """Return the channel the ego controls emanations with — the root organ.

        One organ: its mounted kinds are children; an unmounted kind rides the notice as a
        one-line hint. The implementation owns the verbs, the notices and the availability
        switch, and reads the manager itself for live state.
        """

    @abstractmethod
    async def __aenter__(self) -> Self:
        """Open the manager, discover the kinds, and load the default children."""
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        ...


class EmanationSession(ABC):
    """One emanation's run inside one dsh session — the same mind, a different body.

    The ghost forks itself. The prefix is byte-identical to the ego's (instruction plus memory),
    so the cache still hits; the conversation is cut at a coordinate and continues here, in
    parallel. What makes this a *different* mind rather than a copy is the session position and
    the body: where the session stands, and the shell it holds.

    ## What it adds on top of a dsh session

    1. **a shell** — the channel system works here too, with an independent facade: this body
       holds different organs from the ego's, and the model drives them with its own logos.
    2. **the ghost's own prefix** — the same instruction and memory the ego reads.
    3. **moment and epoch** — the ego's attention protocol, with its own epoch content and its
       own compaction.

    ## Context, and how it survives compaction

    1. the prefix from ``DoloresContext`` — identical to the ego's;
    2. optionally, everything the parent session had up to the fork coordinate;
    3. an epoch frame, rebuilt after every compaction, from the session position, whatever the
       loop registered as its own epoch content, and the shell's baseline facade;
    4. compaction drops 2 and 3 and recomposes 1 and 3. Continuity across a compaction is the
       loop's business: anything that must survive belongs in an epoch context.

    ## Talking to it while it runs

    - ``steer`` — cut the current turn, add input, run again;
    - ``inject`` — drop a per-step message without starting a turn;
    - ``cancel`` — stop the current turn, keep the session;
    - ``state`` / ``compact`` / ``to_anchor`` — read it, shrink it, cut a coordinate from it.

    ## Lifetime

    The module builds the object, but nothing is *opened* until ``async with``: the dsh session,
    the shell and the epoch appear there and disappear on exit. Exiting **detaches** — it revokes
    the identity and nothing else, because a transport does not decide what a conversation is
    worth. A loop enters the session inside ``run``, so the fork cut and the prefix come from one
    instant, and its last act is ``settle_session``: a quiet conversation is archived, one someone
    is still talking in is left alive under the revoked identity.

    A run never re-enters a session. The next run on the same scope builds a new one — forked at
    the ego's turn, forked at an anchor, or from nothing — so archiving at the end costs no
    continuity: continuity is the line's, never the conversation's. That is what lets a mind
    outlive any context window; a session that is reused is a context that only grows.
    """

    @property
    @abstractmethod
    def info(self) -> EmanationInfo:
        """The address this run is known by.

        An emanation outlives any single dsh session — it can be rebuilt from memento — so its
        identity is the address, not the session.
        """
        ...

    @property
    @abstractmethod
    def anchor(self) -> DshSessionAnchor | None:
        """The coordinate this session was forked from, when it was forked at all."""
        ...

    @property
    @abstractmethod
    def session_id(self) -> str | None:
        """The live dsh session's id, or None while the object is closed.

        The loop records it when the run opens and hands it back on the next run: the same
        scope resumes the same session instead of minting a new one.
        """
        ...

    @property
    @abstractmethod
    def thinking_token(self) -> str | None:
        """The token the plugin minted for this emanation session — the archive path needs it."""
        ...

    @property
    def title(self) -> str:
        """The dsh session's title.

        A run is archived under this name, with the time appended then, so the archives of one
        emanation sort by when they ran.
        """
        return f"{NIRMANAKAYA_SESSION_SYMBOL} {self.info.unique_name}"

    @property
    @abstractmethod
    def ctx(self) -> DoloresContext:
        """The ghost's context — the instruction and memory the ego builds from too."""
        ...

    @property
    @abstractmethod
    def session_position(self) -> SessionPosition:
        """Where this session stands — the structured position carried by its epoch frames.

        The position is the first block of the epoch opening frame (ahead of memory): a reading
        of role and coordinates, not an identity statement. It is re-delivered on every epoch
        rebuild; the latest one in the record is authoritative.
        """
        ...

    @abstractmethod
    def excluded_tools(self) -> list[str]:
        """Ego tools this session may see but must not call.

        Disabled, not hidden: a call fails loudly instead of a tool quietly disappearing from a
        surface the model trusts.
        """
        ...

    @property
    @abstractmethod
    def shell(self) -> MOSShell[PrimeChannel]:
        """This body's shell — its own channels, separate from the ego's."""
        ...

    @property
    def main_channel(self) -> PrimeChannel:
        return self.shell.main_channel

    @property
    @abstractmethod
    def observer(self) -> Observer:
        """The attention that produces moments here, wired the way the ego's is.

        It takes echoes and percepts the same way, so a loop writes against one protocol whether
        it is driving an emanation or the ego.
        """
        ...

    def with_epoch_context(
            self, key: str, context_func: Callable[[], list[Message]],
    ) -> Disposer:
        """Register content that is re-delivered after every epoch refresh or compaction.

        The same mechanism the ego's epoch uses, with this emanation's own content. Returns the
        disposer: a registration stays live for as long as the session does, so it must be
        revocable.
        """
        return self.observer.with_epoch_context(key, context_func)

    # --- runtime surface: only while the session is open --- #

    @property
    @abstractmethod
    def session(self) -> DshSession:
        """The dsh session itself.

        Rebuilt on every start and archived on exit, so it is never resident: what persists
        between runs is the emanation, not the session.
        """
        ...

    @abstractmethod
    async def steer(
            self,
            messages: list[Message],
            *,
            timeout: float | None = None,
    ) -> DshRunResult:
        """Cut the current turn, add these messages, and run until it settles.

        :raise asyncio.TimeoutError: it did not settle in time.
        """
        ...

    @abstractmethod
    async def inject(self, messages: list[Message]) -> None:
        """Add context for the next step without starting one — a note into a run already going."""
        ...

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Whether a session is open — answerable before ``__aenter__``, where it is False."""

    async def cancel(self) -> None:
        """Stop the current turn; the session stays open."""
        await self.session.cancel()

    @abstractmethod
    async def compact(self, *, cut_turn: int, notice: str) -> None:
        """Shrink the context and rebuild the epoch from what the loop registered."""
        ...

    @abstractmethod
    async def to_anchor(self) -> DshSessionAnchor:
        """Cut a coordinate at the current position, so this run can be resumed or forked here."""
        ...

    async def state(self) -> SessionState:
        """The transport's own state — pulled, not pushed; it is awaited."""
        return await self.session.session_state()

    @abstractmethod
    async def __aenter__(self) -> Self:
        """Open the dsh session, the shell and the epoch. Before this there is nothing to talk to."""
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Stop what is running and revoke the identity — the gate closes.

        With no identity the session is no longer an emanation: its next step runs as a bypass
        session (read-only, stamped as a sidecar). The conversation itself is untouched — its log
        stays and its turn keeps its own history. Putting it away is ``archive``, taken by the
        loop when it means to end the conversation rather than hand it over.
        """
        ...

    @abstractmethod
    async def archive(self) -> None:
        """Put this conversation away: hide it, release its live handle. One way, once."""
        ...

    @abstractmethod
    async def is_busy(self) -> bool:
        """Whether a turn is in flight (or queued) right now — asked before archiving.

        An unreadable state answers True: a conversation that cannot be checked must not be put
        away under the person who may be talking in it.
        """
        ...


async def settle_session(
        session: EmanationSession,
        *,
        logger: logging.Logger | None = None,
        label: str = "",
) -> None:
    """Put a run's conversation away — the loop's last act, never the transport's.

    Every kind ends the same way, so every kind shares this: a quiet conversation is archived, and
    one someone is still talking in is left alive under the revoked identity (archiving it would
    cut a person mid-sentence; the identity is already gone, so it continues as a bypass session).

    The next run builds a new session regardless — from the ego's fork, from an anchor, or from
    nothing — which is why archiving costs no continuity. Continuity is the line's.

    A failure here is logged and swallowed: the run is already ending, and a conversation left
    behind is a smaller harm than an exception raised out of a `finally`.
    """
    try:
        if await session.is_busy():
            return
        await session.archive()
    except Exception:
        # A loop holds no logger of its own — the module does — so the fallback is by name.
        (logger or logging.getLogger("moss.emanation")).warning(
            "%s: could not settle its session", label or "emanation", exc_info=True,
        )


