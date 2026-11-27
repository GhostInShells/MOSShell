"""Emanation modules — a kind is a config class, a channel, and runtime-hosted instances.

An emanation **module** is declared by one ``EmanationMeta`` subclass. The meta is the kind's
config (a ``ConfigType``, so the ghost's own config store materializes it and the ghost can
edit it) and its ``factory`` builds the per-kind control channel. That channel is the language
the ego speaks: its commands create, address, and stop instances of this kind.

Instances are **not** channels. The runtime hosts them, so the ego's channel tree is fixed at
boot by the discovered kinds and never grows per spawn. This is the difference from the older
``EmanationMeta``/``EmanationLoop`` pair: the kind no longer owns a loop policy, it owns a
channel; the instance no longer owns a state machine, it owns one run.

Four lines, one object each:

- ``EmanationMeta``     — the kind: discovery entry, config, control-channel factory.
- ``EmanationModule``   — the kind's live helper: fork a branch, open a session, list, stop.
- ``EmanationInstance`` — one run: a branch, an optional session, and a loop of outputs.
- ``EmanationRuntime``  — custody: registry, tasks, output forwarding, input routing.

The harness is an organ, not the framework: ``session`` is optional, so a mechanical kind may
run with no dsh at all. Where a kind does speak to a harness, it composes
``EmanationSession``; where it does not, it just yields outputs.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, Self

from ghoshell_container import IoCContainer
from pydantic import BaseModel, Field

from ghoshell_moss.contracts.configs import ConfigStore, ConfigType
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.core.blueprint.channel_builder import MutableChannel
from ghoshell_moss.core.blueprint.ghost import GhostHome
from ghoshell_moss.core.blueprint.mindflow import Signal
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel, new_prime_channel
from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection, DshSessionAnchor
from ghoshell_moss.memento import Branch, Memento
from ghoshell_moss.message import Message

from ..context import DoloresContext
from .session import DEFAULT_TURN_TIMEOUT, EmanationInfo, EmanationSession

if TYPE_CHECKING:
    from ghoshell_moss.core.concepts.channel import Channel

__all__ = [
    "EmanationInput",
    "EmanationInstance",
    "EmanationMeta",
    "EmanationModule",
    "EmanationOutput",
    "EmanationRuntime",
    "build_emanation_channel",
    "new_emanation_channel",
    "resolve_runtime",
]

_EMANATION_SUFFIXES = ("Emanation", "Meta")


def _to_snake_case(name: str) -> str:
    """``ExploreEmanation`` → ``explore``; ``DeepReview`` → ``deep_review``."""
    for suffix in _EMANATION_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
    head = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", head).lower()


class EmanationMeta(ConfigType, ABC):
    """The metadata that defines one kind of emanation module.

    1. manifests the module in a scanned import path by a subclass;
    2. creates one control channel, bound under the ghost's ``emanation`` root, that holds
       the lifecycle of this kind's instances;
    3. offers that channel's commands to control the emanations of this kind;
    4. hands its instances to the emanation runtime;
    5. declares the mutable configuration through the ghost's config store.

    ``enabled`` decides whether the kind may run at all. ``autostart`` decides how its
    channel is mounted under the root: a sustain channel when true, a virtual (gated)
    channel that the ego opens on demand when false.
    """

    enabled: bool = Field(
        default=False,
        description="Whether this emanation module may run.",
    )
    autostart: bool = Field(
        default=False,
        description=(
            "Whether this module's channel is a sustain child of the emanation root "
            "(always visible) or a virtual child the ego opens on demand."
        ),
    )

    shared_branch: ClassVar[bool] = False
    """When true, instances of this kind may share one memento branch; their commit keys
    must still be unique. Default false: one branch per instance."""

    @classmethod
    def conf_name(cls) -> str:
        """The config store key. One file per kind under the ghost's configs dir."""
        return f"emanation_{cls.kind()}"

    @classmethod
    def kind(cls) -> str:
        """The unique kind name — the first half of every instance's address."""
        return _to_snake_case(cls.__name__)

    @classmethod
    def default_description(cls) -> str:
        """The channel's description: the subclass docstring's first line, else the kind."""
        for line in (cls.__doc__ or "").strip().splitlines():
            if line.strip():
                return line.strip()
        return cls.kind()

    @classmethod
    def default_value(cls) -> Self:
        """The seed config materialized on first use. Subclasses should give every field a
        default; a required field would make this fail before the store ever sees the file."""
        return cls()

    @abstractmethod
    def factory(self, container: IoCContainer) -> Channel:
        """Factory the channel that controls this kind of emanations.

        The pattern:
        1. use commands to define how to create / address / stop instances;
        2. use an instruction to describe only what signatures cannot say;
        3. use named notices to track the instances that are still running;
        4. use a description to make the channel discoverable by the ghost.
        """


class EmanationInput(BaseModel):
    """One input delivery to a loop, parsed from an input signal."""

    emanation_name: str = Field(default="", description="kind/name of the target instance")
    messages: list[Message] = Field(default_factory=list)
    op: Literal["inject", "interrupt"] = Field(default="inject")


class EmanationOutput(BaseModel):
    """One loop output, before the runtime turns it into a signal.

    ``signal`` is the escape hatch: a kind that needs a hand-built envelope sets it and the
    runtime sends it unchanged. Otherwise the runtime builds the standard output signal
    (``EmanationOutputSignalMeta``) and carries ``messages`` as its payload.
    """

    messages: list[Message] = Field(default_factory=list)
    description: str = Field(default="")
    turn: int = Field(default=0)
    coord: str = Field(default="")
    final: bool = Field(default=False)
    signal: Signal | None = Field(default=None)


class EmanationInstance(ABC):
    """One running emanation: a branch, an optional session, and a loop of outputs.

    The instance owns its trajectory (branch) and its transport (session, when the kind
    speaks to a harness). It does **not** own its task or its lifecycle: the runtime starts
    ``loop()`` as a task, cancels it on stop, and removes the instance when the iterator
    ends. The loop's ``finally`` is the right place for a final commit and a session close.
    """

    shared_branch: ClassVar[bool] = False

    @property
    @abstractmethod
    def info(self) -> EmanationInfo:
        """The address (kind/name) and description this instance routes by."""

    @property
    @abstractmethod
    def branch(self) -> Branch:
        """The memento branch holding this instance's trajectory; may be shared."""

    @property
    def owner(self) -> str:
        """The memento owner holding ``branch``; empty means the ghost's own owner.

        It rides every output signal so the ego can read the producing span with
        ``owner`` + ``coord`` — a separate owner is not reachable otherwise.
        """
        return ""

    @property
    def session(self) -> EmanationSession | None:
        """The harness session, when this kind has one. Mechanical kinds return None."""
        return None

    @property
    def kind(self) -> str:
        return self.info.kind

    @property
    def unique_name(self) -> str:
        return self.info.unique_name

    @abstractmethod
    def loop(self) -> AsyncIterator[EmanationOutput]:
        """The run itself. Yields outputs as they happen; ends when the run is done."""

    def validate_against(self, other: EmanationInstance) -> list[str]:
        """The default uniqueness strategy. Override for lane / branch policies."""
        errors: list[str] = []
        if not self.shared_branch and self.branch.ref.name == other.branch.ref.name:
            errors.append(
                f"branch {self.branch.ref.name!r} is already owned by "
                f"{other.info.unique_name!r}"
            )
        return errors


class EmanationRuntime(ABC):
    """The central runtime — custody, not policy.

    It owns the live instances, one task per instance, and the two signal directions. It
    never decides how a kind runs; it only starts it, forwards what it produces, routes what
    arrives, and makes sure nothing is left running at shutdown.

    It is a ghost-level service: the composition root constructs and enters it once the shared
    context exists, registers it in IoC for the kind channels, and closes it on shutdown. The
    mindflow nucleus only adapts signals to it — it never creates or enters it.
    """

    @abstractmethod
    def instances(self) -> dict[str, EmanationInstance]:
        """Every running instance, keyed by ``kind/name``."""

    @abstractmethod
    def is_running(self) -> bool:
        """Whether the runtime has been entered (it rejects key operations before that)."""

    @abstractmethod
    def describe(self) -> str:
        """One line describing what is running now — for the nucleus status surface."""

    @property
    @abstractmethod
    def logger(self) -> LoggerItf:
        """The subsystem's shared logger.

        The runtime and the components it hosts report through one sink, so a component the
        runtime owns (the nucleus, for one) takes this instead of creating a second logger.
        """

    @abstractmethod
    async def run(self, instance: EmanationInstance) -> None:
        """Validate and start one instance; it runs until its loop ends or is stopped."""

    @abstractmethod
    async def stop(self, unique_name: str, reason: str = "") -> None:
        """Cancel one instance's task, wait for it, and remove it from the registry."""

    @abstractmethod
    async def stop_kind(self, kind: str, reason: str = "") -> None:
        """Stop every instance of one kind — the kind channel's close path."""

    @abstractmethod
    async def stop_all(self, reason: str = "") -> None:
        """Stop every instance now, keeping the runtime entered (ghost shutdown)."""

    @abstractmethod
    def on_output(self, callback: Callable[[Signal], Awaitable[None]] | None) -> None:
        """Install (or clear, with None) the output hook.

        This is the only way an instance's result reaches the ghost: the runtime produces
        signals, and the nucleus — its owner — decides how they become impulses.
        """

    @abstractmethod
    def submit(self, input: EmanationInput) -> None:
        """Queue one input delivery; the runtime dispatches it to the kind's handler."""

    @abstractmethod
    def register_input_handler(
            self,
            kind: str,
            handler: Callable[[EmanationInput], Awaitable[None]],
    ) -> Callable[[], None]:
        """Register the handler for one kind's input signals; returns the unregister."""

    @abstractmethod
    async def __aenter__(self) -> EmanationRuntime:
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        ...


def resolve_runtime(container: IoCContainer) -> EmanationRuntime:
    """Fetch the one runtime; a channel factory must not build a second one."""
    runtime = container.get(EmanationRuntime)
    if runtime is None:
        raise RuntimeError(
            "no EmanationRuntime is registered — the emanation nucleus was not wired "
            "into this ghost"
        )
    return runtime


class EmanationModule:
    """The live helper for one kind — the mechanics every kind channel would repeat.

    It resolves the ghost's shared dependencies lazily from the container (the channel is
    assembled during boot, before the ghost publishes everything), and it is the only place
    that knows how to turn a name into a branch + session pair.
    """

    def __init__(self, meta: EmanationMeta, container: IoCContainer) -> None:
        self._meta = meta
        self._container = container

    @property
    def meta(self) -> EmanationMeta:
        return self._meta

    @property
    def container(self) -> IoCContainer:
        return self._container

    @property
    def kind(self) -> str:
        return self._meta.kind()

    @property
    def runtime(self) -> EmanationRuntime:
        return resolve_runtime(self._container)

    @property
    def ctx(self) -> DoloresContext:
        ctx = self._container.get(DoloresContext)
        if ctx is None:
            raise RuntimeError(
                "emanation module requires the DoloresContext — the ghost has not booted"
            )
        return ctx

    @property
    def memento(self) -> Memento:
        memento = self._container.get(Memento)
        if memento is None:
            raise RuntimeError(
                "emanation module requires the ghost's Memento — none is registered"
            )
        return memento

    @property
    def connection(self) -> DshConnection:
        connection = self._container.get(DshConnection)
        if connection is None:
            raise RuntimeError(
                "emanation module requires a DshConnection — the ghost has not finished booting"
            )
        return connection

    def memento_owner(self, owner: str, *, writable: bool = True) -> Memento:
        """Open one trajectory scope by name — not the ego's.

        A kind with its own owner (e.g. ``deep_reasoning``) reads/writes its branches here.
        The returned object is weakly held by the manager, so the caller keeps a strong
        reference for as long as it needs the owner open.
        """
        from ..mementos import DoloresMementos

        mementos = self._container.get(DoloresMementos)
        if mementos is None:
            raise RuntimeError(
                "emanation module requires DoloresMementos — none is registered"
            )
        return mementos.get(owner, or_create=True, writable=writable)

    # ── instance construction ────────────────────────────────────────

    def new_info(self, name: str, description: str = "") -> EmanationInfo:
        """Build one instance address. The description falls back to the kind's own."""
        return EmanationInfo(
            name=name,
            kind=self.kind,
            description=description or self._meta.default_description(),
        )

    async def fork_branch(
            self,
            name: str,
            description: str = "",
            *,
            parent: str = "main",
            commit_id: str = "",
    ) -> Branch:
        """Fork one instance's trajectory from the ego's line (or create it when absent).

        Forking references the parent instead of copying it: the emanation inherits the
        ghost's trajectory by pointer, which is what makes it the same self in another
        context rather than a detached agent.
        """
        memento = self.memento
        parent_branch = memento.get_branch(parent)
        if parent_branch is None:
            return memento.create_branch(name, description)
        return await parent_branch.afork(name, description, commit_id=commit_id)

    async def new_session(
            self,
            info: EmanationInfo,
            *,
            instruction: str | None = None,
            main_channel: PrimeChannel | None = None,
            workspace: Path | None = None,
            writable: Path | None = None,
            anchor: DshSessionAnchor | None = None,
            title: str = "",
            effort: str = "",
            turn_timeout: float = DEFAULT_TURN_TIMEOUT,
    ) -> EmanationSession:
        """Open the harness transport for one instance.

        ``instruction`` overrides the ghost's own prompt for kinds that must not carry it
        (a read-only thinking thread is not the ego). ``main_channel`` is the instance's own
        organ tree: when given, the emanation's body has channels it can actually drive
        instead of a bare shell. The default workspace comes from the shared ghost context,
        read at this boundary — never captured earlier.
        """
        ctx = self.ctx
        return EmanationSession(
            self.connection,
            info=info,
            instruction=instruction if instruction is not None else ctx.instruction(),
            workspace=workspace if workspace is not None else ctx.project_home,
            writable=writable,
            anchor=anchor,
            main_channel=main_channel,
            title=title,
            effort=effort,
            turn_timeout=turn_timeout,
        )

    # ── read / control surface ───────────────────────────────────────

    def instances(self) -> dict[str, EmanationInstance]:
        """The running instances of this kind only."""
        prefix = f"{self.kind}/"
        return {
            name: instance
            for name, instance in self.runtime.instances().items()
            if name.startswith(prefix)
        }

    async def stop(self, name: str, reason: str = "") -> str:
        """Stop one instance by its bare name; the receipt says whether it was running."""
        unique_name = name if "/" in name else f"{self.kind}/{name}"
        if unique_name not in self.runtime.instances():
            return f"no running emanation {unique_name!r}"
        await self.runtime.stop(unique_name, reason or "stopped by the ghost")
        return f"stopped {unique_name}"

    def notice(self) -> str:
        """The kind's live listing — the text its named notice carries.

        A notice is read during every meta refresh, including before the runtime is wired;
        absence of the runtime means "nothing running", not an error on the ego's face.
        """
        try:
            instances = self.instances()
        except RuntimeError:
            return ""
        if not instances:
            return ""
        return "\n".join(
            f"{instance.info.name} — {instance.info.description}"
            for instance in instances.values()
        )


def new_emanation_channel(
        module: EmanationModule,
        *,
        instruction: str | Callable[[], str] | None = None,
        description: str = "",
) -> MutableChannel:
    """Build one kind's control channel with the verbs every kind shares.

    A kind calls this, then registers its own commands (typically one create command per
    kind, with typed parameters — not a generic meta JSON). ``instances`` and ``stop`` are
    the generic half: they address the runtime's registry, not the kind's internals.
    """
    chan = new_prime_channel(
        name=module.kind,
        description=description or module.meta.default_description(),
    )
    if instruction is not None:
        chan.build.instruction(instruction)

    @chan.build.command()
    async def instances() -> str:
        """List this kind's running emanations: name, description, and what each is."""
        return module.notice() or f"no running {module.kind} emanation"

    @chan.build.command()
    async def stop(name: str, reason: str = "") -> str:
        """Stop one running emanation of this kind.

        :param name: the instance name given at creation (no kind prefix).
        :param reason: one line the record keeps; empty uses the default.
        """
        return await module.stop(name, reason)

    @chan.build.named_notices
    async def _instances_notice() -> dict[str, str | None]:
        # The notice is the cheap face: it changes only when the set changes, so an idle
        # kind costs nothing after its first frame.
        return {"instances": module.notice() or None}

    return chan


def build_emanation_channel(
        container: IoCContainer,
        *,
        package: str | None = None,
        roots: list[str] | None = None,
) -> MutableChannel | None:
    """Assemble the ghost's ``emanation`` root from every discovered, enabled kind.

    Returns None when no kind is enabled — the ghost then has no emanation organ at all and
    its channel surface stays exactly as before. Discovery errors are logged and skipped;
    one broken module must not take the root down.
    """
    from .discovery import EMANATION_KINDS_PACKAGE, EmanationDiscovery, load_config

    ghost_home = container.get(GhostHome)
    scan_roots: list[str] = list(roots or [])
    if ghost_home is not None:
        from ..constants import DOLORES_EMANATIONS_SUBPATH

        scan_roots.append(str(ghost_home.home() / DOLORES_EMANATIONS_SUBPATH))

    discovery = EmanationDiscovery(
        package=package if package is not None else EMANATION_KINDS_PACKAGE,
        roots=scan_roots,
    )
    store = _config_store(container)

    metas: list[EmanationMeta] = []
    for entry in discovery.discover():
        if entry.meta is None:
            discovery.logger.warning(
                "emanation module skipped (%s): %r", entry.import_path, entry.error,
            )
            continue
        meta = load_config(entry.meta, store) if store is not None else entry.meta
        if meta.enabled:
            metas.append(meta)
    if not metas:
        return None

    root = new_prime_channel(
        name="emanation",
        description=(
            "Your parallel selves — one channel per emanation kind; each channel's "
            "commands create, address, and stop the instances of that kind."
        ),
        gate=True,
    )

    @root.build.instruction
    async def _instruction() -> str:
        # Only what the signatures cannot say: an instance's result is not this channel's
        # return value, and a closed child is a catalog entry, not a missing capability.
        return (
            "Each child channel is one kind of emanation; its commands create, address, and "
            "stop that kind's instances. Each instance keeps its own branch and session — "
            "what it produces reaches you later as a delivery, never as the command's return "
            "value. A closed child appears only in the catalog; mount it before speaking to it."
        )

    virtual: dict[str, Channel] = {}
    built = 0
    for meta in metas:
        try:
            kind_chan = meta.factory(container)
        except Exception:
            # One kind's assembly failure must not take the whole organ down: the others
            # still become available, and the trace names the broken one.
            discovery.logger.exception(
                "emanation kind %r failed to build its channel", meta.kind(),
            )
            continue
        if meta.autostart:
            root.import_channels(kind_chan)
        else:
            virtual[meta.kind()] = kind_chan
        built += 1
    if built == 0:
        # Every enabled kind failed to build: do not leave an empty organ on the ego's face.
        return None
    if virtual:
        root.build.virtual_children(lambda: virtual)
    return root


def _config_store(container: IoCContainer) -> ConfigStore | None:
    """The ghost's own store, and only that one.

    Emanation configs belong to this ghost instance. Reading them from the process-wide
    store would let one ghost pick up another's modules — the reason these configs live
    under the ghost home. A missing store is not an error here: the declarations' defaults
    are used, and every discovered kind stays ``enabled=False``.
    """
    from ..configs import DoloresConfigStore

    return container.get(DoloresConfigStore)
