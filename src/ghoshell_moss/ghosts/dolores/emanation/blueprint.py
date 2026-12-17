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
import inspect
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Generic, NamedTuple, Self, TypeVar

from ghoshell_common.helpers import generate_import_path
from ghoshell_container import IoCContainer
from pydantic import BaseModel, Field

from ghoshell_moss import new_prime_channel
from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.contracts.configs import ConfigType
from ghoshell_moss.core.blueprint.moment import Disposer, Observer
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.shell import MOSShell
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    DshConnection,
    DshRunResult,
    DshSession,
    DshSessionAnchor,
    SessionState,
)
from ghoshell_moss.ghosts.dolores.constants import NIRMANAKAYA_SESSION_PREFIX
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.task import EmanationTasks, PROMPT_CACHE_TTL_SECONDS
from ghoshell_moss.ghosts.dolores.position import SessionPosition
from ghoshell_moss.message import Message

__all__ = [
    "DOLORES_EMANATION_PACKAGE",
    "AbsEmanationModule",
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
        :param writable: the strict write fence: one root or several. None means read-only.
            It may narrow ``workspace`` (the plugin enforces it); it never widens it silently.
        :param cwd: the directory the session stands in — independent of ``writable``, so a
            read-only session can read a target directory without write access. None falls
            back to ``writable``, then the project home.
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
            "from (`\"\"` starts a fresh session; omitted forks from your next step edge)."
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

    # ── routing and lifecycle: concrete, so every manager behaves the same ────

    def selected(self, meta: EmanationMeta) -> bool:
        """Whether this kind is allowed on the ghost's surface right now.

        The one filter: building a module and mounting a kind's channel both ask here, so a kind
        can never be half-mounted — built but hidden, or listed but unbuildable. ``config`` is
        read live, which is what lets a refresh change the answer without a restart.
        """
        config = self.config
        if not config.enabled:
            return False
        kind = meta.kind()
        if config.whitelist is not None and kind not in config.whitelist:
            return False
        if config.blacklist and kind in config.blacklist:
            return False
        return True

    def _module_or_raise(self, kind: str) -> EmanationModule:
        module = self.modules().get(kind)
        if module is None or not module.is_running:
            raise EmanationNotRunningError(f"emanation kind {kind!r} is not running")
        return module

    async def stop_emanation(self, unique_name: str, reason: str = "") -> str:
        """Stop one instance by address. The ladder lives in the module, not here."""
        info = EmanationInfo.unpack(unique_name)
        return await self._module_or_raise(info.kind).stop(info.name, reason)

    async def stop_emanation_by_kind(self, kind: str, reason: str = "") -> str:
        """Stop every instance of one kind — queued ones included, so the receipt is honest."""
        module = self.modules().get(kind)
        if module is None:
            raise EmanationNotRunningError(f"emanation kind {kind!r} is unknown")
        if not module.is_running:
            return f"no running {kind} emanation"
        return await module.stop_all(reason)

    async def tick(self, anchor: DshSessionAnchor) -> int:
        """Hand one step edge to every open module; return how many runs started.

        The other half of admission: a run accepted now starts at the next edge, and this is
        where the edge arrives. One kind that fails costs its own queue, never another's.

        Non-blocking: each module only creates tasks, so the await never waits for a run — it
        exists because task creation is loop-bound, and this must say so.
        """
        started = 0
        for kind, module in self.modules().items():
            if not module.is_running:
                continue
            try:
                started += await module.tick(anchor)
            except Exception:
                self.logger.exception("emanation kind %r failed to tick", kind)
        return started

    # ── channel ──────────────────────────────────────────────────────────────

    def _organ_available(self) -> bool:
        """The organ's own switch: off means the channel stays but loses its whole face."""
        return self.config.enabled

    def build_emanations_channel_commands(self, channel: PrimeChannel) -> None:  # noqa: B027
        """A hook for extra root verbs. The three control verbs are built for every manager.

        Listing and stopping are the same for every kind, so they are written once, here: a
        kind that had to re-implement them would be re-implementing custody.
        """

    def as_ego_channel(self) -> PrimeChannel:
        """return the channel that ego can control emanations with"""
        channel = new_prime_channel(
            name="emanations",
            description=self.config.description,
            # The root is one organ; its children are the loaded kinds. No gate: a loaded kind
            # is a child the ego can speak to, and unloading it is an explicit `unload`.
            uid="dolores:emanations",
        )
        # build instruction
        channel.build.instruction(self.config.channel_instruction)
        # The organ answers to its config on every refresh: switched off means every command it
        # carries is unavailable, so nothing can be started behind a closed door.
        channel.build.available(self._organ_available)

        def _virtual_children() -> dict[str, Channel]:
            """Re-read on every refresh — this is where runtime governance lives.

            Only **mounted** kinds are children: loading a kind makes its module live, and
            `mount(kind)` brings its channel into the tree (its instruction, notice and verbs).
            Until then the kind is a one-line hint on the root notice — a brief of counts and
            the newest few — so an unmounted kind costs the facade no instructions and no
            verbs, and its channel is never evaluated on refresh. Each module owns its channel
            and hands back the same one; a reloaded module is a new object with a fresh
            channel, so the tree replaces the old runtime.
            """
            children: dict[str, Channel] = {}
            mounted = self.mounted_kinds()
            for kind, module in self.modules().items():
                if kind not in mounted or not self.selected(module.meta):
                    continue
                child = module.as_ego_channel()
                if child is None:
                    # Headless: nothing to open. Listed by `instances`, stoppable from there.
                    continue
                children[kind] = child
            return children

        channel.build.virtual_children(_virtual_children)

        @channel.build.command()
        async def instances(
            kind: str = "",
            state: str = "",
            limit: int = 20,
            offset: int = 0,
        ) -> str:
            """List emanation instances — a summary line first, then one page of rows.

            The summary counts every loaded kind and every queued/running instance; the
            filters narrow the rows below it, not the summary. A kind that never started,
            or failed to, is printed with its reason: silence has two meanings, and the
            ego must be able to tell "nothing is running" from "this kind never came up".

            :param kind: only this kind's rows.
            :param state: only instance rows whose state text contains this word
                (queued / running / waiting).
            :param limit: page size (20 by default).
            :param offset: start position in the filtered rows.
            """
            kind_filter = (kind or "").strip()
            state_filter = (state or "").strip().lower()
            page_size = max(1, int(limit)) if limit is not None else 20
            start = max(0, int(offset))
            states = self.kind_states()
            loaded = self.modules()
            instance_rows: list[str] = []
            status_rows: list[str] = []
            total_instances = 0
            active = 0
            queued = 0
            for kind_name, module in loaded.items():
                if module.is_running:
                    loop_states = module.loop_states()
                    if not loop_states:
                        if not kind_filter or kind_filter == kind_name:
                            status_rows.append(f"{kind_name}: running (no instances)")
                    for name, text in loop_states.items():
                        total_instances += 1
                        if text == "queued":
                            queued += 1
                        else:
                            active += 1
                        if kind_filter and kind_name != kind_filter:
                            continue
                        if state_filter and state_filter not in text.lower():
                            continue
                        instance_rows.append(f"{kind_name}/{name}: {text}")
                    continue
                status, reason = states.get(kind_name, ("not started", ""))
                if not kind_filter or kind_filter == kind_name:
                    status_rows.append(
                        f"{kind_name}: {status}" + (f" — {reason}" if reason else "")
                    )
            for kind_name, meta in self.manifest().items():
                if kind_name in loaded or not self.selected(meta):
                    continue
                if kind_filter and kind_filter != kind_name:
                    continue
                status, reason = states.get(kind_name, ("not loaded", ""))
                status_rows.append(
                    f"{kind_name}: {status}" + (f" — {reason}" if reason else "")
                )
            rows = instance_rows if state_filter else instance_rows + status_rows
            if not rows and total_instances == 0 and not status_rows:
                if not loaded and not self.manifest():
                    return "no emanation kind is discovered"
            summary = (
                f"emanations: {len(loaded)} loaded kind(s) · {total_instances} instance(s) "
                f"({active} active, {queued} queued)"
            )
            if state_filter:
                summary += f" · filtered by state={state_filter}"
            if kind_filter:
                summary += f" · kind={kind_filter}"
            if not rows:
                return summary + "\n(no matching emanation instance)"
            total = len(rows)
            page = rows[start:start + page_size]
            if not page:
                return summary + f"\n(offset {start} is past the {total} matching row(s))"
            lines = [summary, *page]
            end = start + len(page)
            if end < total or start > 0:
                lines.append(
                    f"... rows {start + 1}-{end} of {total} · pass offset={end} for the next page"
                )
            return "\n".join(lines)

        @channel.build.command()
        async def stop(unique_name: str, reason: str = "") -> str:
            """Stop one instance, queued or running.

            :param unique_name: the full address `kind/name`, as `instances` prints it.
            :param reason: one line recorded with the run's end.
            """
            return await self.stop_emanation(unique_name, reason)

        @channel.build.command()
        async def stop_kind(kind: str, reason: str = "") -> str:
            """Stop every instance of one kind, queued ones included.

            :param kind: the kind name — one child of this channel.
            :param reason: one line recorded with each run's end.
            """
            return await self.stop_emanation_by_kind(kind, reason)

        @channel.build.command(always_observe=True)
        async def load(text__: str) -> str:
            """Install an emanation kind from your code space — no restart.

            Write the kind (a module-level `EmanationMeta`), then load it:

            - `module` — scan the module's declarations;
            - `module:Class(k=v)` — instantiate a class with literal kwargs;
            - `module:instance` — use a module-level instance.

            The module is reloaded, so loading is how an edit takes effect. Loading a loaded
            kind replaces it; a failed load leaves the current kind in place. `unload` closes a
            loaded kind.

            The spec is the tag's own text, not an attribute.

            :param text__: the load spec.
            """
            return await self.load_spec(text__)

        @channel.build.command()
        async def unload(kind: str) -> str:
            """Close a loaded kind — its module stops; the declaration stays listed until `load`.

            :param kind: the kind name — one child of this channel.
            """
            return await self.unload(kind)

        @channel.build.command()
        async def mount(kind: str) -> str:
            """Mount a loaded kind's channel — its instruction, notice and verbs become visible.

            Only mounted kinds are children of this channel. The notice keeps a one-line hint
            (counts and the newest few) for every loaded kind until it is mounted; after
            mounting the hint is dropped, because the channel itself speaks. Mounting is scoped
            to this process; `unload` also unmounts.

            :param kind: the loaded kind to mount — e.g. `commune`.
            """
            return await self.mount(kind)

        @channel.build.command()
        async def unmount(kind: str) -> str:
            """Unmount a kind's channel — it goes back to a one-line hint on the notice.

            :param kind: the mounted kind to put away.
            """
            return await self.unmount(kind)

        @channel.build.command(always_observe=False)
        async def send(target: str, text__: str = "") -> str:
            """Send a message to one emanation — it lands in `emanation/kind/name:inbox`.

            `target` is `kind/name`, the same address `instances` prints (e.g.
            `explorer/stage3-review`). The message goes to that emanation's own message-box
            inbox: a waiting run wakes on it, a running one reads it at its next wait, and its
            answers and questions come back through the same inbox.

            :param target: the emanation address without the `emanation/` prefix:
                `kind/name`.
            :param text__: the message body (the tag's own text).
            """
            raw = (target or "").strip().strip("/").removeprefix("emanation/")
            parts = raw.split("/")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                return (
                    f"[emanations] `send` wants `kind/name` (as `instances` prints it), "
                    f"got {target!r}"
                )
            kind, name = parts
            if kind not in self.modules():
                loaded = ", ".join(sorted(self.modules())) or "none"
                return f"[emanations] no loaded kind `{kind}` (loaded: {loaded})"
            address = f"emanation/{kind}/{name}"
            from ghoshell_moss.core.blueprint.channel_builder import CommandUtil
            from ghoshell_moss.core.blueprint.message_bus import MessageBus

            try:
                bus = CommandUtil.get_contract(MessageBus)
            except Exception:
                bus = None
            if bus is None:
                return "[emanations] no message bus is mounted — the message was not sent"
            try:
                bus.account(address)
                sender = bus.account(None)
                message = sender.send(address, text__ or "")
            except Exception as error:
                return f"[emanations] could not send to `{address}`: {error}"
            return f"sent #{message.seq} to `{message.room}`"

        async def _kind_hints() -> dict[str, str | None]:
            # One named fragment per loaded kind: its brief while unmounted — counts and the
            # newest few, from memory only (module.brief). Once mounted the fragment is dropped
            # (`None` is a removal), because the channel's own notice now speaks for it. A
            # kind that failed to start is an alarm, not silence: it stays until looked at.
            hints: dict[str, str] = {}
            mounted = self.mounted_kinds()
            states = self.kind_states()
            for kind, module in self.modules().items():
                if kind in mounted:
                    continue
                try:
                    text = module.brief().strip()
                except Exception:
                    self.logger.exception("emanation kind %r brief failed", kind)
                    text = ""
                hints[kind] = text or "idle"
            for kind, (state, reason) in states.items():
                if state == "failed":
                    hints[kind] = f"failed — {reason}" if reason else "failed"
            return hints

        def _catalog() -> str:
            # Static by design: description is why/when, and the live numbers ride the hints.
            loaded = self.modules()
            rows = []
            for kind, meta in self.manifest().items():
                if not self.selected(meta):
                    continue
                marker = "loaded" if kind in loaded else "not loaded"
                rows.append(f"[{kind}]: {meta.description} ([{marker}])")
            return "\n".join(rows) if rows else "no emanation kind discovered"

        async def _notices() -> dict[str, str | None]:
            notices: dict[str, str | None] = {"catalog": _catalog()}
            notices.update(await _kind_hints())
            return notices

        channel.build.named_notices(_notices)
        self.build_emanations_channel_commands(channel)
        return channel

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
        return f"{NIRMANAKAYA_SESSION_PREFIX} {self.info.unique_name}"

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


_EmanationName = str


class AbsEmanationModule(Generic[LOOP], EmanationModule[LOOP], ABC):
    """Custody of one kind's runs — the only place a run's task is owned.

    A kind writes two things: ``build_ego_channel`` (the vocabulary the ego speaks) and, when it
    owns resources of its own, ``_open`` / ``_close``. Admission, dispatch, cancellation and
    cleanup live here, once: a kind that re-implements them is rebuilding this class.
    """

    def __init__(
            self,
            *,
            meta: EmanationMeta,
            connection: DshConnection,
            context: DoloresContext,
            logger: logging.Logger | None = None,
            stop_grace: float = 2.0,
            container: IoCContainer | None = None,
    ) -> None:
        self._meta = meta
        self._container = container
        self._logger = logger or logging.getLogger(f"moss.emanation.{meta.kind()}")
        self._running_loops: dict[_EmanationName, LOOP] = {}
        self._pending_loops: dict[_EmanationName, LOOP] = {}
        self._loop_tasks: dict[_EmanationName, asyncio.Task[None]] = {}
        # The ids of the runs that are still live — queued ones included, because a queued loop
        # can still end (module closed, ego session rebuilt) and that ending is an output too.
        # ``_running_loops`` is keyed by name (the address); an output carries the run id.
        self._live: set[str] = set()
        # The state each live run last published, keyed by instance name — the warm face the
        # channel's notice renders. Absent means "nothing published yet" or "already gone".
        self._last_state: dict[_EmanationName, EmanationLoopState] = {}
        self._callbacks: set[Callable[[EmanationOutput], None]] = set()
        # Built once per module and then handed back unchanged: a channel rebuilt on every meta
        # refresh reads as a new child to the runtime and to the ego's facade.
        self._ego_channel: PrimeChannel | None = None
        self._ctx = context
        self._connection = connection
        # Tasks that outlived stop(). Held strongly on purpose: a collected task that is still
        # running is invisible and unstoppable at the same time.
        self._abandoned: set[asyncio.Task[None]] = set()
        self._running = False
        self._closing = False
        self._dropped = 0
        # Which ego session this module is scheduling for, and the edge it last saw. The id is
        # bound on the first tick: an anchor from another session is not a coordinate this
        # module can fork from, so a change invalidates the queue rather than being ignored.
        self._ego_session_id: str | None = None
        self._last_anchor: DshSessionAnchor | None = None
        self._stop_grace = stop_grace

    # ── identity and registry ────────────────────────────────────────────────

    @property
    def meta(self) -> EmanationMeta:
        return self._meta

    @property
    def is_running(self) -> bool:
        return self._running

    def running_loops(self) -> dict[str, LOOP]:
        return dict(self._running_loops)

    def pending_loops(self) -> dict[str, LOOP]:
        return dict(self._pending_loops)

    def loop_states(self) -> dict[str, str]:
        states: dict[str, str] = dict.fromkeys(self._pending_loops, "queued")
        for name, loop in self._running_loops.items():
            state = loop.state_notice() or self._last_state.get(name, None)
            states[name] = state
        return states

    # ── outputs ──────────────────────────────────────────────────────────────

    def on_output(self, callback: Callable[[EmanationOutput], None]) -> Callable[[], None]:
        if inspect.iscoroutinefunction(callback):
            raise TypeError(
                "output callbacks are synchronous by contract: they enqueue and return. An "
                "async callback would be dropped here, or would block the loop it belongs to."
            )
        self._callbacks.add(callback)

        def _discard() -> None:
            self._callbacks.discard(callback)

        return _discard

    def _emit(self, output: EmanationOutput) -> None:
        """Hand one output to every subscriber. Never raises into the run."""
        if self._closing:
            # The module is going down: a burst of last words from every loop is noise. Count
            # them, report once — a drop that is invisible to the reader is a silent failure.
            self._dropped += 1
            return
        if output.loop_id not in self._live:
            # A run that was abandoned or already forgotten may still publish; its output has
            # nowhere to go.
            return
        # The warm face is fed from the same place the ego's signals are, so the notice can
        # never disagree with the last thing the run actually said.
        self._last_state[output.info.name] = output.state
        for callback in tuple(self._callbacks):
            try:
                callback(output)
            except Exception:
                self._logger.exception("emanation output callback failed for %r", self._meta.kind())

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def __aenter__(self) -> Self:
        if self._running:
            return self
        await self._open()
        self._running = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._running:
            return
        self._closing = True
        try:
            report = await self.stop_all("module is exiting")
            self._logger.info("emanation module %r: %s", self._meta.kind(), report)
            if self._dropped:
                self._logger.info(
                    "emanation module %r dropped %d output(s) while closing",
                    self._meta.kind(), self._dropped,
                )
            alive = sum(1 for task in self._abandoned if not task.done())
            if alive:
                self._logger.error(
                    "%d abandoned emanation task(s) are still running", alive,
                )
        finally:
            self._running = False
            self._closing = False
            self._dropped = 0
            self._running_loops.clear()
            self._loop_tasks.clear()
            self._pending_loops.clear()
            self._live.clear()
            try:
                await self._close()
            except Exception:
                self._logger.exception("emanation module %r failed to close", self._meta.kind())

    # ── starting ─────────────────────────────────────────────────────────────

    async def add(self, loop: LOOP) -> str:
        if not self._running:
            raise EmanationNotRunningError(
                f"module {self._meta.kind()!r} is not running; start its channel first"
            )
        loop.validate_against(self)
        name = loop.info.name
        # Queued counts as taken: the queued loop is a promise that this name belongs to it,
        # and silently replacing it would drop a request nobody was told about.
        if name in self._running_loops or name in self._pending_loops:
            raise EmanationAlreadyRunningError(
                f"{self._meta.kind()}/{name} is already queued or running"
            )
        # The run is live from the moment it is accepted: a queued loop can still end before it
        # starts, and that ending must reach the ego like any other.
        self._live.add(loop.id)
        if loop.depend_next_ego_step:
            self._pending_loops[name] = loop
            return (
                f"{loop.unique_name} queued; it starts when your next step ends, "
                "forked at that edge"
            )
        self._start_loop(loop, self._last_anchor)
        return f"{loop.unique_name} started"

    async def tick(self, anchor: DshSessionAnchor) -> int:
        if not self._running:
            return 0
        if self._ego_session_id is None:
            self._ego_session_id = anchor.session_id
        elif anchor.session_id != self._ego_session_id:
            # The ego was rebuilt: every coordinate this module holds points into a session that
            # is no longer readable. End the queue instead of forking from a dead edge.
            self._ego_session_id = anchor.session_id
            self._last_anchor = None
            self._abort_pending(
                f"the ego session changed to {anchor.session_id} before this run started"
            )
        self._last_anchor = anchor
        started = 0
        for name in list(self._pending_loops):
            loop = self._pending_loops.get(name)
            if loop is None:
                continue
            # Start first, then drop the queue entry: a loop's ending always has an owner, and
            # ``stop`` prefers the task, so the overlap between the two dicts is never ambiguous.
            self._start_loop(loop, anchor)
            self._pending_loops.pop(name, None)
            started += 1
        return started

    def _start_loop(self, loop: LOOP, anchor: DshSessionAnchor | None) -> None:
        """Register the run and hand it what it needs: this module, and its coordinate.

        Both travel with the run rather than living on it, so a later edge cannot retarget a run
        that already has one, and a finished loop holds no way back to its module.
        """
        name = loop.info.name
        task = asyncio.create_task(
            self._drive(loop, anchor), name=f"emanation[{loop.unique_name}]",
        )
        self._running_loops[name] = loop
        self._loop_tasks[name] = task

    async def _drive(self, loop: LOOP, anchor: DshSessionAnchor | None) -> None:
        """Run one loop to its end, and report that it ended — however it ended.

        The only place a run's ending is consumed, because an un-awaited task would end invisibly.
        A plain return is the most common ending of all, so it is reported like the others.
        """
        try:
            await loop.run(self, anchor, self._emit)
        except asyncio.CancelledError:
            self._emit(self._outcome(loop, EmanationLoopState.stopped, "cancelled"))
            raise
        except Exception as error:
            self._logger.exception("emanation %s failed", loop.unique_name)
            self._emit(self._outcome(
                loop, EmanationLoopState.error, f"{type(error).__name__}: {error}",
            ))
        else:
            self._emit(self._outcome(loop, EmanationLoopState.done, ""))
        finally:
            self._forget(loop)

    def _outcome(
            self, loop: EmanationLoop, state: EmanationLoopState, reason: str,
    ) -> EmanationOutput:
        return EmanationOutput(info=loop.info, loop_id=loop.id, state=state, reason=reason)

    def _forget(self, loop: EmanationLoop) -> None:
        name = loop.info.name
        if self._running_loops.get(name) is loop:
            self._running_loops.pop(name, None)
        if self._loop_tasks.get(name) is asyncio.current_task():
            self._loop_tasks.pop(name, None)
        self._last_state.pop(name, None)
        self._live.discard(loop.id)

    def _drop_pending(self, name: str, reason: str) -> EmanationLoop | None:
        """End a queued loop without starting it. An accepted request always gets an ending."""
        loop = self._pending_loops.pop(name, None)
        if loop is None:
            return None
        self._emit(self._outcome(loop, EmanationLoopState.stopped, reason))
        self._last_state.pop(name, None)
        self._live.discard(loop.id)
        return loop

    def _abort_pending(self, reason: str) -> int:
        names = list(self._pending_loops)
        if not names:
            return 0
        # A shutdown is expected; any other reason means the queue was invalidated, which is
        # worth a louder line. Neither is silent: every one of them ends as an output.
        log = self._logger.info if self._closing else self._logger.warning
        log("emanation module %r ends %d queued run(s): %s", self._meta.kind(), len(names), reason)
        return sum(1 for name in names if self._drop_pending(name, reason) is not None)

    # ── stopping ─────────────────────────────────────────────────────────────

    async def stop(self, name: str, reason: str = "") -> str:
        """End one run: cancel it, and stop waiting once the deadline passes."""
        loop = self._running_loops.get(name)
        task = self._loop_tasks.get(name)
        if loop is None or task is None:
            # Never started: nothing to wait on, but it is still a request that must be closed.
            if self._drop_pending(name, reason or "stopped before it started") is not None:
                return f"{self._meta.kind()}/{name} cancelled before it started"
            raise EmanationNotRunningError(f"{self._meta.kind()}/{name} is not running")
        task.cancel(reason)
        # ``asyncio.wait`` does not raise when the task it waits on was cancelled — the reason
        # it is used here instead of ``await task``.
        done, _ = await asyncio.wait({task}, timeout=self._stop_grace)
        if task in done:
            # Retrieve the outcome, so a failure does not surface later as "never retrieved".
            with contextlib.suppress(BaseException):
                task.exception()
            if self._running_loops.get(name) is loop:
                # A task cancelled before its first step never ran ``_drive``'s finally —
                # the registry must still forget it.
                self._forget(loop)
            if self._loop_tasks.get(name) is task and task.done():
                # ``_forget`` only pops its own task; the caller's stop is another task.
                self._loop_tasks.pop(name, None)
            return f"{loop.unique_name} stopped"
        self._logger.error(
            "emanation %s did not stop within %.1fs; abandoning the task",
            loop.unique_name, self._stop_grace,
        )
        self._forget(loop)
        self._abandoned.add(task)
        return (
            f"{loop.unique_name} did not stop within {self._stop_grace:g}s; "
            "its task was abandoned"
        )

    async def stop_all(self, reason: str = "") -> str:
        # Queued first: they have no task, so waiting for them would be waiting for nothing —
        # but they are still requests the caller made, and every one of them gets an ending.
        queued = self._abort_pending(reason or "stopped before it started")
        names = list(self._loop_tasks)
        if not names:
            if queued:
                return f"{queued} queued {self._meta.kind()} emanation(s) cancelled before start"
            return f"no running {self._meta.kind()} emanation"
        results = await asyncio.gather(
            *(self.stop(name, reason) for name in names), return_exceptions=True,
        )
        failed = 0
        for result in results:
            if isinstance(result, BaseException):
                failed += 1
                self._logger.error(
                    "emanation %r failed to stop: %s", self._meta.kind(), result,
                )
        stopped = len(results) - failed
        parts = [f"{stopped} stopped"]
        if queued:
            parts.append(f"{queued} cancelled before start")
        if failed:
            parts.append(f"{failed} failed to stop")
        return ", ".join(parts)

    # ── sessions ─────────────────────────────────────────────────────────────

    async def new_emanation_session(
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
        """Build one run's transport, bound to this ghost's connection and context.

        A loop calls this inside ``run``, once it has the coordinate it was dispatched with; it
        never resolves the container itself. The adapter is imported here so the contract module
        stays free of the harness implementation.
        """
        from .session import DshEmanationSession
        from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel

        # Every ordinary emanation gets the read face of the message plane by convention; the
        # kind does not decide whether it has one. A minimal one-shot body opts out of every
        # extra: no messagebox, no memory, no workspace ground — its epoch is session-position
        # plus the body's own empty facade baseline (the baseline is never absent).
        body_channels = list(channels or ())
        if not minimal and not any(channel.name() == "messagebox" for channel in body_channels):
            body_channels.append(new_messagebox_channel(
                f"emanation/{self.meta.kind()}/{name}",
            ))

        # Defaults from the kind first, then the call's own values: an explicit argument always
        # wins over the kind's blanket default.
        kwargs: dict[str, Any] = {
            **self._emanation_session_kwargs(),
            "info": self.meta.new_info(name, description=description),
            "ctx": self._ctx,
            "position_paragraphs": position_paragraphs,
            # The module's default is None: no workspace attach unless the kind asks for one.
            "workspace": workspace,
            "writable": writable,
            "cwd": cwd,
            "main_commands": main_commands,
            "anchor": anchor,
            "exclude_tools": exclude_tools,
            "channels": body_channels,
            "epoch_context": epoch_context,
            "epoch_refreshers": epoch_refreshers,
            "provider": provider,
            "model": model,
            "effort": effort,
            "turn_timeout": turn_timeout,
            "compact_after_turns": compact_after_turns,
            "compact_notice": compact_notice,
            "minimal": minimal,
            "parent_container": self._container,
            "logger": self._logger,
        }

        return DshEmanationSession(
            self._connection,
            **kwargs,
        )

    def _emanation_session_kwargs(self) -> dict[str, Any]:
        # override this method to define more default kwargs
        return {}


    # ── channel ──────────────────────────────────────────────────────────────

    @abstractmethod
    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        """The ego's command surface for this kind — the one business extension point."""

    async def _open(self) -> None:
        """Optional: open what the kind shares. Runs when the channel starts."""

    async def _close(self) -> None:
        """Optional: release what ``_open`` acquired. Runs after every loop has stopped."""

    def source_hint(self) -> str:
        """Where this kind's mechanism lives — generated, never written by a kind.

        The interface already reflects the verbs; what it cannot say is the implementation.
        A hand-written path rots the moment the class moves, so the line is derived from the
        module's own class instead of being maintained in ``ego_instruction``.
        """
        return (
            "## Source\n"
            f"This kind is implemented by `{generate_import_path(type(self))}`. When the "
            "mechanism itself has to be understood — not just the verbs — read that source."
        )

    @property
    def channel_instruction(self) -> str:
        """The ego-facing instruction: the kind's own words, then where its source is."""
        return f"{self.meta.ego_instruction}\n\n{self.source_hint()}".strip()

    def as_ego_channel(self) -> PrimeChannel | None:
        """The kind's channel, or ``None`` — a headless kind overrides this to return ``None``.

        **The manager owns the module**: this channel is a view, and closing it never closes
        the runs behind it. A loaded kind is already open, so the channel has no start step and
        no close step; `unload` is the only ending.
        """
        if self._ego_channel is not None:
            return self._ego_channel
        channel = new_prime_channel(
            name=self.meta.kind(),
            description=self.meta.description,
        )
        channel.build.instruction(self.channel_instruction)
        channel.build.named_notices(self.loop_states)

        self._ego_channel = self.build_ego_channel(channel)
        return self._ego_channel
