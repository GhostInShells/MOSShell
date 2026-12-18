"""Routine — a code-defined behaviour living with the ego's lifecycle.

A routine is the CAP + runtime-mounted form of an ``EgoLifecycleModule``: a small piece of
code in the ghost's code space that attaches to the live ``EgoLifecycle`` and an ``IoCContainer``
for as long as it is mounted. Many routines coexist, which is what distinguishes them from the
single-slot ``WhenMindflowIdle`` hook.

A routine is **not an emanation**: it has no session, no model, no memento line and no
workspace. If a behaviour needs a context to think in, it is an emanation kind, not a routine.

Write one as a ``Routine`` subclass in the ghost's code space, then mount it::

    from ghoshell_moss.ghosts.dolores.mindset.routine import Routine

    class WatchSomething(Routine):
        def __init__(self, interval: float = 30.0):
            self._interval = interval

        async def mount(self, ioc, lifecycle):
            self._discard = lifecycle.on_commit(self._on_commit)

        async def unmount(self):
            self._discard()

        def notice(self):
            return "watching"

        def description(self):
            return "one line for `list`"

    # CTML: <ghost.routines:load>DOLORES.hooks:WatchSomething(interval=30.0)</ghost.routines:load>

The module is reloaded on every ``load``, so loading is how an edit takes effect. Loading a
class whose name is already mounted replaces it (mount(new) first, then unmount(old)); a failed
mount leaves the old routine in place. Routines are in-process only: a restart does not
re-mount them unless a boot spec does so.

Contract notes:

- ``mount`` runs on the loop; keep it fast. Long or periodic work belongs in a task the routine
  starts and cancels in ``unmount`` (or in ``Mindflow.when_idle`` / the scheduler).
- Lifecycle listeners also run on the loop. ``startup`` / ``thinking_start`` are blocking
  phases — a slow listener there stalls the ego; the other phases are non-blocking tasks.
- ``notice()`` feeds the channel's named NOTICE dict: a string is warm state, ``None`` means
  the fragment is gone, ``""`` means unchanged. A broken ``notice()`` must not break the meta
  refresh — the manager catches it and reports the failure as text.
- Signal emission goes through the same monitored path as ``_idle_tick``:
  ``ioc.force_fetch(Matrix).send_signal_to_ghost(signal)``.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import importlib
import logging
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ghoshell_common.helpers import import_from_path
from pydantic import Field

from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.contracts.configs import ConfigType
from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel, new_prime_channel

if TYPE_CHECKING:
    from ghoshell_container import IoCContainer

    from .ego_lifecycle import EgoLifecycle

__all__ = [
    "DEFAULT_ROUTINE_SPECS",
    "Routine",
    "RoutineSpec",
    "RoutinesConfig",
    "RoutinesManager",
    "build_routines_channel",
    "load_routine_class",
    "parse_routine_spec",
]

DEFAULT_ROUTINE_SPECS: tuple[str, ...] = (
    "ghoshell_moss.ghosts.dolores.mindset.routines.journal:JournalRoutine",
    "ghoshell_moss.ghosts.dolores.mindset.routines.features:FeaturesRoutine",
)
"""The routines mounted when ``ghost.routines`` starts — the default boot set."""


class Routine(CAP, ABC):
    """One code-defined behaviour living with the ego's lifecycle.

    Mounted by name through ``ghost.routines``; many routines coexist. Subclass it, take
    literal kwargs in ``__init__``, implement ``mount(ioc, lifecycle)``, and release what
    mount took in ``unmount()``. The optional ``notice()`` is shown as a named notice.
    """

    @abstractmethod
    async def mount(self, ioc: IoCContainer, lifecycle: EgoLifecycle) -> None:
        """Attach: register lifecycle listeners, subscribe services, start tasks.

        ``ioc`` is the live runtime container (Matrix, MessageBus, Mindflow, EgoState,
        DoloresContext, … are reachable through it); ``lifecycle`` is the registration-only
        ``EgoLifecycle`` surface. Keep this fast — it runs on the loop in the command path.
        """

    async def unmount(self) -> None:
        """Release what ``mount`` took. Called once on unload and on ghost shutdown."""

    def notice(self) -> str | None:
        """Optional one-line warm state, shown as this routine's named notice."""
        return None

    def description(self) -> str:
        """One line for ``list`` — what this routine is for."""
        return ""


class RoutinesConfig(ConfigType):
    """The ghost's default routines — the load specs mounted when ``ghost.routines`` starts.

    An empty ``defaults`` list disables the boot mount (nothing is loaded automatically).
    """

    defaults: list[str] = Field(
        default_factory=lambda: list(DEFAULT_ROUTINE_SPECS),
        description=(
            "Routine load specs (`module:Class(k=v)`) mounted once at ghost.routines startup; "
            "empty turns the default mount off."
        ),
    )

    @classmethod
    def conf_name(cls) -> str:
        return "routines"


# ── the spec ─────────────────────────────────────────────────────────────────


_MODULE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_ATTR = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


@dataclass(frozen=True)
class RoutineSpec:
    """The parsed form of one ``load`` body: ``module:Class(k=v)``."""

    module: str
    attr: str
    kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def address(self) -> str:
        return f"{self.module}:{self.attr}"


def parse_routine_spec(text: str) -> RoutineSpec:
    """Parse ``module:Class(k=v)``; every value must be a Python literal.

    Only keyword arguments are accepted, like ``on_idle``'s cap spec and emanation ``load``:
    a routine is configured by name-value pairs, never positional magic.
    """
    spec = (text or "").strip()
    if not spec:
        raise ValueError("routine spec must be `module:Class(k=v)`")
    path, sep, tail = spec.partition("(")
    path = path.strip()
    kwargs: dict[str, Any] = {}
    if sep:
        tail = tail.rstrip()
        if not tail.endswith(")"):
            raise ValueError(f"routine call is not closed: {spec!r}")
        args = tail[:-1].strip()
        if args:
            kwargs = _parse_kwargs(args)
    module, colon, attr = path.partition(":")
    module, attr = module.strip(), attr.strip()
    if not colon or not module or not attr:
        raise ValueError("routine spec must be `module:Class(k=v)`")
    if not _MODULE.match(module):
        raise ValueError(f"routine spec: {module!r} is not a dotted module path")
    if not _ATTR.match(attr):
        raise ValueError(f"routine spec: {attr!r} is not a class attribute")
    return RoutineSpec(module=module, attr=attr, kwargs=kwargs)


def _parse_kwargs(args: str) -> dict[str, Any]:
    try:
        call = ast.parse(f"f({args})", mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"routine spec: cannot parse arguments: {exc.msg}") from None
    if not isinstance(call, ast.Call) or call.args:
        raise ValueError("routine spec: only keyword arguments are supported")
    kwargs: dict[str, Any] = {}
    for keyword in call.keywords:
        if keyword.arg is None:
            raise ValueError("routine spec: **kwargs is not supported")
        try:
            kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        except (ValueError, TypeError, SyntaxError):
            raise ValueError(
                f"routine spec: argument {keyword.arg!r} is not a literal"
            ) from None
    return kwargs


def load_routine_class(spec: RoutineSpec) -> type[Routine]:
    """Resolve ``module:Class``, reloading an already-loaded module.

    Reloading here is deliberate: loading is the moment an edited routine file takes effect,
    so the ghost never has to remember a second command to see its own edit.
    """
    existing = sys.modules.get(spec.module)
    if existing is not None:
        importlib.reload(existing)
    cls = import_from_path(spec.address)
    if not (isinstance(cls, type) and issubclass(cls, Routine)):
        raise TypeError(f"`{spec.address}` is not a Routine subclass")
    return cls


# ── the manager ──────────────────────────────────────────────────────────────


class RoutinesManager:
    """The ghost's mounted routines — a process-local map of name → live routine.

    The manager is the one owner of mount/unmount ordering: mount the new instance before
    unmounting an old one of the same name, keep the old one untouched when the new mount
    fails, and unmount everything in reverse on close. It does not persist: a restart starts
    with no routines mounted.
    """

    def __init__(
            self,
            container: IoCContainer,
            lifecycle: EgoLifecycle,
            *,
            logger: LoggerItf | None = None,
            defaults: Sequence[str] | None = None,
    ) -> None:
        self._container = container
        self._lifecycle = lifecycle
        self._logger = logger or get_moss_logger()
        self._defaults: tuple[str, ...] | None = (
            None if defaults is None
            else tuple(str(spec).strip() for spec in defaults if str(spec).strip())
        )
        self._defaults_started = False
        self._routines: dict[str, Routine] = {}
        self._lock = asyncio.Lock()
        self._closed = False

    @property
    def routines(self) -> dict[str, Routine]:
        """A snapshot of mounted routines, keyed by their name (the class name)."""
        return dict(self._routines)

    @property
    def defaults(self) -> tuple[str, ...]:
        """The load specs that ``start_defaults`` will mount (resolved lazily when configured)."""
        if self._defaults is None:
            self._defaults = self._resolve_defaults()
        return self._defaults

    def _resolve_defaults(self) -> tuple[str, ...]:
        """Read ``RoutinesConfig`` from the ghost's config store when it is bound."""
        getter = getattr(self._container, "get", None)
        if not callable(getter):
            return DEFAULT_ROUTINE_SPECS
        try:
            from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

            store = getter(DoloresConfigStore)
        except Exception:
            store = None
        if store is None:
            return DEFAULT_ROUTINE_SPECS
        try:
            config = store.get_or_create(RoutinesConfig())
            return tuple(str(spec) for spec in config.defaults)
        except Exception:
            self._logger.exception("routines: cannot read RoutinesConfig; using built-in defaults")
            return DEFAULT_ROUTINE_SPECS

    async def start_defaults(self) -> str:
        """Mount the configured defaults once — idempotent across startup paths.

        The channel's startup lifecycle calls this; the flag makes sure a second startup
        (or a manual call) never mounts the defaults twice. A failed default costs only itself.
        """
        async with self._lock:
            if self._defaults_started or self._closed:
                return ""
            self._defaults_started = True
            specs = self._defaults
        if specs is None:
            specs = self._resolve_defaults()
            self._defaults = specs
        receipts: list[str] = []
        for spec in specs:
            receipt = await self.load_spec(spec)
            if receipt:
                receipts.append(receipt)
        return "; ".join(receipts)

    def notices(self) -> dict[str, str | None]:
        """Named-notice fragments, one per mounted routine — the default warm state."""
        fragments: dict[str, str | None] = {}
        for name, routine in self._routines.items():
            try:
                fragments[name] = routine.notice()
            except Exception as exc:
                self._logger.exception("routine %s: notice() failed", name)
                fragments[name] = f"notice error: {type(exc).__name__}"
        return fragments

    async def load_spec(self, spec: str) -> str:
        """Load or replace one routine from ``module:Class(k=v)``; return a receipt."""
        text = (spec or "").strip()
        try:
            parsed = parse_routine_spec(text)
            routine_cls = load_routine_class(parsed)
            routine = routine_cls(**parsed.kwargs)
        except (ValueError, TypeError, ImportError, AttributeError) as exc:
            return f"[routines] cannot load `{text}`: {type(exc).__name__}: {exc}"
        except Exception as exc:
            self._logger.exception("routine load failed for %r", spec)
            return f"[routines] cannot load `{text}`: {type(exc).__name__}: {exc}"
        name = type(routine).__name__
        async with self._lock:
            if self._closed:
                return f"[routines] `{name}` not mounted: the ghost is shutting down"
            old = self._routines.get(name)
            try:
                await routine.mount(self._container, self._lifecycle)
            except Exception as exc:
                with contextlib.suppress(Exception):
                    await routine.unmount()
                self._logger.exception("routine %s: mount failed", name)
                return f"[routines] `{name}` not mounted: {type(exc).__name__}: {exc}"
            self._routines[name] = routine
            if old is not None:
                await self._unmount_quietly(name, old)
                return f"[routines] reloaded `{name}`"
            return f"[routines] mounted `{name}`"

    async def unload(self, name: str) -> str:
        """Unmount one routine by name; an unknown name is a receipt, not an error."""
        async with self._lock:
            routine = self._routines.pop(name, None)
        if routine is None:
            return f"[routines] no routine `{name}`"
        await self._unmount_quietly(name, routine)
        return f"[routines] unmounted `{name}`"

    async def close(self) -> None:
        """Unmount every routine in reverse mount order; idempotent."""
        async with self._lock:
            self._closed = True
            items = list(self._routines.items())
            self._routines.clear()
        for name, routine in reversed(items):
            await self._unmount_quietly(name, routine)

    async def _unmount_quietly(self, name: str, routine: Routine) -> None:
        try:
            await routine.unmount()
        except Exception:
            self._logger.exception("routine %s: unmount failed", name)

    def describe(self) -> str:
        """The `list` command's body — one row per mounted routine."""
        if not self._routines:
            return (
                "no routine is mounted — load one with "
                "`load module:Class(k=v)` (e.g. "
                "`ghoshell_moss.ghosts.dolores.mindset.routines.messagebox_wake:MessageboxWake`)"
            )
        lines = [f"routines — {len(self._routines)} mounted:"]
        for name, routine in self._routines.items():
            cls = type(routine)
            row = f"  {name}  {cls.__module__}:{cls.__name__}"
            try:
                description = routine.description()
            except Exception:
                description = ""
            if description:
                row += f" — {description}"
            try:
                notice = routine.notice()
            except Exception as exc:
                notice = f"notice error: {type(exc).__name__}"
            if notice:
                row += f" · {notice}"
            lines.append(row)
        return "\n".join(lines)


# ── the channel ──────────────────────────────────────────────────────────────

_ROUTINES_INSTRUCTION = (
    "## Routines (lifecycle-attached code)\n"
    "Routines are small code-defined behaviours that live with this ghost's ego lifecycle — "
    "mounted from the code space, many at once. They have no session, model, memento line or "
    "workspace: if a behaviour needs a context to think in, use an emanation kind instead.\n"
    "`load` takes `module:Class(k=v)` with literal keyword arguments (the module is reloaded, "
    "and loading a mounted class's name replaces it; a failed load keeps the old mount). "
    "`unload` releases a routine by name; `list` shows the mounted routines and their notices. "
    "Each routine's `notice()` appears here as a named notice. Mounted routines are in-process "
    "only — a restart does not re-mount them (configured defaults from `RoutinesConfig` mount "
    "once when this channel starts).\n"
    "Reference samples: `ghoshell_moss.ghosts.dolores.mindset.routines.messagebox_wake:"
    "MessageboxWake`; the default boot routine is "
    "`ghoshell_moss.ghosts.dolores.mindset.routines.journal:JournalRoutine`."
)


def build_routines_channel(
        manager: RoutinesManager,
        *,
        name: str = "routines",
        description: str | None = None,
) -> PrimeChannel:
    """Assemble the ghost's routines channel — load / unload / list plus named notices."""
    desc = description or (
        "Routines — runtime-loaded CAP behaviours attached to the ego lifecycle."
    )
    channel = new_prime_channel(name=name, description=desc, gate=False)
    channel.build.instruction(_ROUTINES_INSTRUCTION)
    channel.build.named_notices(manager.notices)

    async def _start_defaults() -> None:
        """Channel startup: mount the configured default routines once."""
        try:
            receipt = await manager.start_defaults()
            if receipt:
                logging.getLogger("moss.routines").info("routines: %s", receipt)
        except Exception:
            logging.getLogger("moss.routines").exception("routines: default mount failed")

    channel.build.startup(_start_defaults)

    @channel.build.command(name="load", always_observe=True)
    async def load(text__: str) -> str:
        """Mount a Routine CAP from the code space — or replace one with the same name.

        The spec is `module:Class(k=v)`: keyword arguments only, each a Python literal.
        The module is reloaded before the class is read, so editing the file and calling
        `load` again is the hot-reload path. The new instance is mounted before an old
        instance of the same class name is unmounted; a failed mount keeps the old one.

        :param text__: the routine spec, e.g. `DOLORES.hooks:WatchSomething(interval=30.0)`.
        """
        return await manager.load_spec(text__)

    @channel.build.command()
    async def unload(name: str) -> str:
        """Unmount one routine by name (its class name) and release what it registered.

        :param name: the routine name, as `list` prints it.
        """
        return await manager.unload(name)

    @channel.build.command(name="list")
    async def list_routines() -> str:
        """List the mounted routines — name, class address, description and current notice."""
        return manager.describe()

    return channel
