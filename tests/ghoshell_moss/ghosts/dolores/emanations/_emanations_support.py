"""Real, minimal kinds shared by the emanation tests.

No mocks and no fakes here: a declaration, a module and a loop written the way a kind writes
them, small enough to read. Nothing in these tests opens a session, so the connection and the
context a module is handed stay ``None`` for the whole file — a module that never builds a
transport never looks at them.

``GatedLoop`` is the piece that makes the tests deterministic: ``send`` returns only after the
loop has published the output, so no test has to sleep and hope a callback ran.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from ghoshell_container import Container
from pydantic import Field

from ghoshell_moss.core.blueprint.mindflow import Impulse
from ghoshell_moss.ghosts.dolores.emanation import blueprint as bp
from ghoshell_moss.ghosts.dolores.emanation.manager import LocalEmanationsManager
from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule
from ghoshell_moss.ghosts.dolores.emanation.nucleus import EmanationNucleus


class GatedLoop(bp.EmanationLoop):
    """A loop whose outputs are driven by the test, one at a time."""

    def __init__(
            self,
            name: str = "alpha",
            *,
            kind: str = "probe",
            depend_next_ego_step: bool = False,
    ) -> None:
        self._info = bp.EmanationInfo(kind=kind, name=name, description="a gated loop")
        self._depend = depend_next_ego_step
        self._queue: asyncio.Queue[tuple[bp.EmanationLoopState | None, tuple[str, ...], str,
                                         asyncio.Event]] = asyncio.Queue()

    @property
    def id(self) -> str:
        return f"{self._info.unique_name}#1"

    @property
    def info(self) -> bp.EmanationInfo:
        return self._info

    @property
    def depend_next_ego_step(self) -> bool:
        return self._depend

    def validate_against(self, module: bp.EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")

    @property
    def session(self) -> bp.EmanationSession:
        raise AssertionError("a gated loop opens no transport")

    def state_notice(self) -> str:
        # An empty notice means "no self-description": the module falls back to the last
        # published output state, which is what this probe wants to exercise.
        return ""

    async def run(self, module, anchor, output) -> None:
        while True:
            state, texts, reason, ack = await self._queue.get()
            if state is None:
                ack.set()
                return
            try:
                output(self.new_output(state, *texts, reason=reason))
            finally:
                ack.set()

    async def send(self, state: bp.EmanationLoopState, *texts: str, reason: str = "") -> None:
        """Publish one output; returns after the loop has handed it to the module."""
        ack = asyncio.Event()
        await self._queue.put((state, tuple(texts), reason, ack))
        await ack.wait()


class ProbeModule(AbsEmanationModule):
    """The smallest real module: no shared resources, no extra verbs."""

    def build_ego_channel(self, channel: bp.PrimeChannel) -> bp.PrimeChannel:
        return channel


class _DefaultMeta(bp.EmanationMeta):
    """Test declarations are boot-loaded unless a test says otherwise."""

    default_child: bool = Field(default=True)


class ProbeMeta(_DefaultMeta):
    description: str = Field(default="a kind for tests")
    ego_instruction: str = Field(default="create an instance")

    def factory(self, container) -> bp.EmanationModule:
        return ProbeModule(meta=self, connection=None, context=None)  # type: ignore[arg-type]


class OtherMeta(_DefaultMeta):
    description: str = Field(default="another kind for tests")
    ego_instruction: str = Field(default="create an instance")

    def factory(self, container) -> bp.EmanationModule:
        return ProbeModule(meta=self, connection=None, context=None)  # type: ignore[arg-type]


class BrokenMeta(_DefaultMeta):
    description: str = Field(default="a declaration that cannot build")
    ego_instruction: str = Field(default="never mounted")

    def factory(self, container) -> bp.EmanationModule:
        raise RuntimeError("this declaration is broken on purpose")


class BrokenTickModule(ProbeModule):
    """A module whose scheduler fails — the neighbour must not notice."""

    def tick(self, anchor) -> int:
        raise RuntimeError("this scheduler is broken on purpose")


class BrokenTickMeta(_DefaultMeta):
    description: str = Field(default="a kind whose scheduler fails")
    ego_instruction: str = Field(default="never mounted")

    def factory(self, container) -> bp.EmanationModule:
        return BrokenTickModule(meta=self, connection=None, context=None)  # type: ignore[arg-type]


def new_manager(config: bp.EmanationsConfig | None = None) -> LocalEmanationsManager:
    return LocalEmanationsManager(Container(), config=config or bp.EmanationsConfig())


@dataclass
class EmanationsRig:
    manager: LocalEmanationsManager
    nucleus: EmanationNucleus
    module: bp.EmanationModule
    loop: GatedLoop
    fired: list[Impulse]


@contextlib.asynccontextmanager
async def emanations_rig(
        config: bp.EmanationsConfig | None = None,
        *,
        depend_next_ego_step: bool = False,
) -> AsyncGenerator[EmanationsRig, None]:
    """A manager, its one kind, a live loop, and a nucleus wired to the manager."""
    manager = new_manager(config)
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()

    nucleus = EmanationNucleus(manager)
    fired: list[Impulse] = []
    nucleus.with_bus(lambda signal: None, fired.append)
    await nucleus.__aenter__()

    module = manager.modules()["probe"]
    await module.__aenter__()
    loop = GatedLoop(depend_next_ego_step=depend_next_ego_step)
    await module.add(loop)
    try:
        yield EmanationsRig(manager, nucleus, module, loop, fired)
    finally:
        await nucleus.__aexit__(None, None, None)
        await module.__aexit__(None, None, None)
        await manager.__aexit__(None, None, None)


class HeadlessModule(ProbeModule):
    """A module with runtime logic and no verbs — its runs come from somewhere else."""

    def as_ego_channel(self):
        return None


class HeadlessMeta(_DefaultMeta):
    description: str = Field(default="a kind with no ego surface")
    ego_instruction: str = Field(default="")

    def factory(self, container) -> bp.EmanationModule:
        return HeadlessModule(meta=self, connection=None, context=None)  # type: ignore[arg-type]


class ExplodingModule(ProbeModule):
    """A module that refuses to start — the neighbour must still come up."""

    async def __aenter__(self):
        raise RuntimeError("cannot start on purpose")


class ExplodingMeta(_DefaultMeta):
    description: str = Field(default="a kind that cannot start")
    ego_instruction: str = Field(default="never mounted")

    def factory(self, container) -> bp.EmanationModule:
        return ExplodingModule(meta=self, connection=None, context=None)  # type: ignore[arg-type]
