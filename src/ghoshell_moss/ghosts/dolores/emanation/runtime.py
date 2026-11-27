"""The emanation runtime — custody for running instances.

One runtime per ghost process. It owns the live instances, one task per instance, the input
queue, and the output hook. It does not own policy: a kind decides how its instances run and
what they produce; the runtime starts them, forwards what they yield, routes what arrives,
and guarantees nothing is left running when the ghost goes down.

Lifecycle is strict: nothing works before ``__aenter__`` (the nucleus owns it), and
``stop_all`` runs before the container unwinds, because the loops' ``finally`` blocks still
need the sessions that the shutdown is about to close.

Construction happens during mindflow wiring, before the ghost publishes its context and dsh
connection. Those dependencies are resolved lazily on first use, so building the runtime at
that stage is safe.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable

from ghoshell_container import IoCContainer

from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.core.blueprint.mindflow import Signal
from ghoshell_moss.message import Message

from ..context import DoloresContext
from .module import EmanationInput, EmanationInstance, EmanationOutput, EmanationRuntime
from .signals import EmanationOutputSignalMeta

__all__ = [
    "EmanationConflictError",
    "EmanationRuntimeNotStartedError",
    "LocalEmanationRuntime",
]

InputHandler = Callable[[EmanationInput], Awaitable[None]]
OutputHandler = Callable[[Signal], Awaitable[None]]


class EmanationRuntimeNotStartedError(RuntimeError):
    """A key runtime operation was attempted before ``__aenter__``."""


class EmanationConflictError(RuntimeError):
    """An instance's uniqueness strategy rejected it against the running set."""


class LocalEmanationRuntime(EmanationRuntime):
    """The in-process runtime: a registry, a task per instance, one input dispatcher."""

    def __init__(self, container: IoCContainer) -> None:
        # Only the container is required here: the ghost is still booting when the nucleus
        # constructs this. Context and the output hook arrive later.
        self._container = container
        # The subsystem's one logger: the container's LoggerItf when the ghost has wired it,
        # the moss fallback only for a runtime built outside a booted ghost.
        self._logger: LoggerItf = container.get(LoggerItf) or get_moss_logger()

        self._instances: dict[str, EmanationInstance] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._inputs: asyncio.Queue[EmanationInput] = asyncio.Queue()
        self._input_task: asyncio.Task | None = None
        self._input_handlers: dict[str, InputHandler] = {}
        self._output: OutputHandler | None = None
        self._memory_lock = asyncio.Lock()
        self._running = False

    # ── lazy ghost dependencies ───────────────────────────────────────

    @property
    def container(self) -> IoCContainer:
        return self._container

    @property
    def logger(self) -> LoggerItf:
        return self._logger

    @property
    def ctx(self) -> DoloresContext:
        ctx = self._container.get(DoloresContext)
        if ctx is None:
            raise RuntimeError(
                "emanation runtime requires the DoloresContext — the ghost has not finished "
                "booting"
            )
        return ctx

    # ── reads ─────────────────────────────────────────────────────────

    def instances(self) -> dict[str, EmanationInstance]:
        return dict(self._instances)

    def is_running(self) -> bool:
        return self._running

    def describe(self) -> str:
        if not self._running:
            return "emanation runtime not started"
        if not self._instances:
            return "no running emanation"
        return ", ".join(
            f"{name} ({instance.info.description})"
            for name, instance in sorted(self._instances.items())
        )

    # ── lifecycle ─────────────────────────────────────────────────────

    async def __aenter__(self) -> LocalEmanationRuntime:
        if self._running:
            return self
        self._running = True
        self._input_task = asyncio.create_task(
            self._dispatch_inputs(), name="emanation-runtime-inputs",
        )
        self._logger.info("emanation runtime started")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._running:
            return
        self._running = False
        if self._input_task is not None:
            self._input_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._input_task
            self._input_task = None
        await self.stop_all("emanation runtime closed")
        self._input_handlers.clear()
        self._logger.info("emanation runtime stopped")

    def _require_running(self) -> None:
        if not self._running:
            raise EmanationRuntimeNotStartedError(
                "emanation runtime is not entered — call __aenter__ first"
            )

    # ── instance supervision ──────────────────────────────────────────

    async def run(self, instance: EmanationInstance) -> None:
        """Validate and start one instance. Duplicate names and branch collisions refuse."""
        self._require_running()
        name = instance.info.unique_name
        if name in self._instances:
            raise EmanationConflictError(f"emanation {name!r} is already running")
        errors = self._validate(instance)
        if errors:
            raise EmanationConflictError("; ".join(errors))
        self._instances[name] = instance
        task = asyncio.create_task(self._drive(name, instance), name=f"emanation:{name}")
        self._tasks[name] = task
        task.add_done_callback(lambda done: self._on_done(name, done))
        self._logger.info("emanation %s started", name)

    def _validate(self, instance: EmanationInstance) -> list[str]:
        errors: list[str] = []
        for other in self._instances.values():
            if other is instance:
                continue
            errors.extend(instance.validate_against(other))
            errors.extend(other.validate_against(instance))
        return errors

    async def _drive(self, name: str, instance: EmanationInstance) -> None:
        """Run one instance's loop and forward its outputs.

        Exceptions are logged and turned into a final output: a kind's bug must surface on
        the ghost's surface, not disappear into a finished task. Cancellation is not an
        error and does not post anything — the caller who stopped it already knows.
        """
        final_posted = False
        cancelled = False
        try:
            async for output in instance.loop():
                if output.final:
                    final_posted = True
                await self._emit(instance, output)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as error:
            self._logger.exception("emanation %s failed", name)
            with contextlib.suppress(Exception):
                await self._emit(instance, EmanationOutput(
                    description=f"emanation {name} failed: {error!r}",
                    final=True,
                ))
            final_posted = True
        finally:
            if not final_posted and not cancelled:
                with contextlib.suppress(Exception):
                    await self._emit(instance, EmanationOutput(
                        description=f"emanation {name} closed",
                        final=True,
                    ))

    async def _emit(self, instance: EmanationInstance, output: EmanationOutput) -> None:
        signal = output.signal
        if signal is None:
            session = instance.session
            turn = output.turn or (session.last_turn if session is not None else 0)
            signal = EmanationOutputSignalMeta.build(
                emanation_name=instance.info.unique_name,
                messages=output.messages,
                description=output.description or instance.info.description,
                owner=instance.owner,
                turn=turn,
                coord=output.coord,
                final=output.final,
            )
        if self._output is None:
            self._logger.warning(
                "emanation output dropped: no on_output hook (instance %s)",
                instance.info.unique_name,
            )
            return
        try:
            await self._output(signal)
        except Exception:
            # A broken sink must not kill the loop; the next output (or the final one) may
            # find a healthy bus again.
            self._logger.exception("emanation output sink failed (instance %s)", instance.info.unique_name)

    async def stop(self, unique_name: str, reason: str = "") -> None:
        self._require_running()
        task = self._tasks.get(unique_name)
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        self._forget(unique_name)
        self._logger.info("emanation %s stopped: %s", unique_name, reason)

    async def stop_kind(self, kind: str, reason: str = "") -> None:
        self._require_running()
        prefix = f"{kind}/"
        for name in [name for name in self._tasks if name.startswith(prefix)]:
            await self.stop(name, reason)

    async def stop_all(self, reason: str = "") -> None:
        """Stop every instance; the runtime stays entered so its owner can close normally.

        Not gated on ``_running``: the shutdown path sets the flag first and still needs
        every child task awaited before the sessions underneath it go away.
        """
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._instances.clear()
        self._tasks.clear()
        self._logger.info("emanation runtime stopped all instances: %s", reason)

    def _forget(self, unique_name: str) -> None:
        self._instances.pop(unique_name, None)
        self._tasks.pop(unique_name, None)

    def _on_done(self, unique_name: str, task: asyncio.Task) -> None:
        if not task.cancelled():
            error = task.exception()
            if error is not None and not isinstance(error, asyncio.CancelledError):
                self._logger.error("emanation %s task failed: %r", unique_name, error)
        self._forget(unique_name)
        self._logger.info("emanation %s finished", unique_name)

    # ── output ────────────────────────────────────────────────────────

    def on_output(self, callback: OutputHandler | None) -> None:
        self._output = callback

    # ── input routing ─────────────────────────────────────────────────

    def register_input_handler(self, kind: str, handler: InputHandler) -> Callable[[], None]:
        self._input_handlers[kind] = handler

        def dispose() -> None:
            if self._input_handlers.get(kind) is handler:
                self._input_handlers.pop(kind, None)

        return dispose

    def submit(self, input: EmanationInput) -> None:
        self._require_running()
        self._inputs.put_nowait(input)

    async def _dispatch_inputs(self) -> None:
        while True:
            item = await self._inputs.get()
            kind = item.emanation_name.split("/", 1)[0] if item.emanation_name else ""
            handler = self._input_handlers.get(kind)
            if handler is None:
                await self._emit_no_route(item)
                continue
            try:
                await handler(item)
            except Exception:
                self._logger.exception(
                    "emanation %s rejected an input", item.emanation_name,
                )

    async def _emit_no_route(self, input: EmanationInput) -> None:
        signal = EmanationOutputSignalMeta.build(
            emanation_name=input.emanation_name,
            messages=[Message.new(tag="emanation").with_content(
                f"no live emanation {input.emanation_name!r} accepts input"
            )],
            description=f"no input route for {input.emanation_name!r}",
            final=True,
        )
        if self._output is None:
            self._logger.warning("emanation input dropped: no output hook (%s)", input.emanation_name)
            return
        try:
            await self._output(signal)
        except Exception:
            self._logger.exception("emanation input rejection could not be delivered")

    # ── memory ────────────────────────────────────────────────────────

    async def refresh_memory(self) -> None:
        """Refresh the shared memory under the runtime's cross-instance lock."""
        self._require_running()
        async with self._memory_lock:
            await self.ctx.refresh_memory()


# The runtime's own failure surface: every loop task ends in `_on_done`, which logs the
# exception before dropping the registry entry. Nothing here may raise into the event loop.
