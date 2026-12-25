"""The shared implementation base for emanation kinds: ``AbsEmanationModule``.

The contract a kind author reads is ``blueprint.EmanationModule``; this module is its one shared
implementation — admission, dispatch, cancellation and cleanup live here, once, so a kind that
writes only ``build_ego_channel`` (and the resources it owns) does not rebuild custody.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Generic, Self

from ghoshell_common.helpers import generate_import_path
from ghoshell_container import IoCContainer

from ghoshell_moss import new_prime_channel
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection, DshSessionAnchor
from ghoshell_moss.ghosts.dolores.constants import NIRMANAKAYA_SESSION_SYMBOL
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.message import Message

from .sessions import EmanationSessionLedger, omega_title

from .blueprint import (
    LOOP,
    EmanationLoop,
    EmanationLoopState,
    EmanationMeta,
    EmanationModule,
    EmanationOutput,
    EmanationSession,
)

__all__ = ["AbsEmanationModule"]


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
        ghost_home = getattr(context, "ghost_home", None)
        ledger_root: Path | None = None
        if ghost_home:
            ledger_root = Path(ghost_home) / ".memento" / meta.kind() / "sessions"
        self._session_ledger = EmanationSessionLedger(ledger_root)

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
        # 上次进程留下的未归档 session: 开机对账并收掉 (Ω title + archive).
        with contextlib.suppress(Exception):
            await self._reconcile_sessions()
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
            # 关机时被 cancel 的 loop 可能没来得及归档 (is_busy 跳过); 这里收尾一次.
            with contextlib.suppress(Exception):
                await self._reconcile_sessions()

    # ── session ledger (durable record + reap) ────────────────────────────────

    def pending_sessions(self) -> list[dict[str, Any]]:
        """Sessions this kind minted that were never archived (read from the ledger)."""
        return self._session_ledger.pending()

    async def _reconcile_sessions(self) -> int:
        """Reap leftover sessions from this ledger: rename to Ω title, then archive.

        Runs at module enter and exit, so a session whose loop was cancelled mid-turn (and
        whose ``settle_session`` skipped the archive because the agent was still busy) does
        not survive as an unmarked dsh conversation.
        """
        pending = self._session_ledger.pending()
        if not pending or self._connection is None:
            return 0
        try:
            archived = set(await self._connection.archived_session_ids())
        except Exception:
            archived = set()
        reaped = 0
        for rec in pending:
            sid = str(rec.get("session_id") or "")
            if not sid:
                continue
            if sid in archived:
                self._session_ledger.mark_archived(sid, omega=str(rec.get("omega_title") or ""))
                continue
            try:
                stored_title = str(
                    rec.get("title")
                    or f"{NIRMANAKAYA_SESSION_SYMBOL} {self._meta.kind()}/{rec.get('name', '')}"
                )
                omega = omega_title(stored_title)
                rename = getattr(self._connection, "rename_session", None)
                if callable(rename):
                    try:
                        await rename(sid, omega)
                    except Exception:
                        self._logger.warning(
                            "emanation session %s: Ω rename failed", sid, exc_info=True,
                        )
                archive = getattr(self._connection, "archive_session", None)
                if not callable(archive):
                    continue
                await archive(sid, stop=True)
                self._session_ledger.mark_archived(sid, omega=omega)
                reaped += 1
            except Exception:
                self._logger.warning("emanation session %s: reap failed", sid, exc_info=True)
        if reaped:
            self._logger.info(
                "emanation kind %r: reaped %d leftover session(s)", self._meta.kind(), reaped,
            )
        return reaped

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
            title: str = "",
            minimal: bool = False,
    ) -> EmanationSession:
        """Build one run's transport, bound to this ghost's connection and context.

        A loop calls this inside ``run``, once it has the coordinate it was dispatched with; it
        never resolves the container itself. The adapter is imported here so the contract module
        stays free of the harness implementation.
        """
        from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel

        from .session import DshEmanationSession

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
            "title": title,
            "minimal": minimal,
            "parent_container": self._container,
            "logger": self._logger,
            "session_ledger": self._session_ledger,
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
