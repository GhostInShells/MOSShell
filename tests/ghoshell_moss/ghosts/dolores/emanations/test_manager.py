"""What the manager owns: which kinds exist, and when an edge dispatches a run.

Every test assembles real objects — a manager, real declarations, real modules and loops. The
connection and context a module holds are ``None`` because nothing here opens a session.
"""

import asyncio

import pytest
from _emanations_support import (
    BrokenMeta,
    BrokenTickMeta,
    GatedLoop,
    OtherMeta,
    ProbeMeta,
    ProbeModule,
    new_manager,
)
from pydantic import Field

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor
from ghoshell_moss.ghosts.dolores.emanation import blueprint as bp


def _anchor(seq: int) -> DshSessionAnchor:
    return DshSessionAnchor(session_id="s-1", seq=seq)


# ── which kinds exist ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_one_module_per_declared_kind():
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta())

    assert set(manager.manifest()) == {"probe", "other"}
    assert set(manager.modules()) == {"probe", "other"}
    assert manager.modules()["probe"].meta is manager.manifest()["probe"]


@pytest.mark.asyncio
async def test_a_kind_is_built_once_even_when_its_channel_is_read_twice():
    builds = []

    class Counting(bp.EmanationMeta):
        description: str = Field(default="counts its own builds")
        ego_instruction: str = Field(default="")

        def factory(self, container):
            builds.append(self.kind())
            return ProbeModule(meta=self, connection=None, context=None)  # type: ignore[arg-type]

    manager = new_manager()
    await manager.set_metas(Counting())
    manager.as_ego_channel()
    manager.as_ego_channel()

    assert builds == ["counting"]


@pytest.mark.asyncio
async def test_a_filtered_kind_is_never_built():
    builds = []

    class Counting(bp.EmanationMeta):
        description: str = Field(default="counts its own builds")
        ego_instruction: str = Field(default="")

        def factory(self, container):
            builds.append(self.kind())
            return ProbeModule(meta=self, connection=None, context=None)  # type: ignore[arg-type]

    manager = new_manager(bp.EmanationsConfig(whitelist=["probe"]))
    await manager.set_metas(ProbeMeta(), Counting())

    assert set(manager.modules()) == {"probe"}
    assert builds == []


@pytest.mark.asyncio
async def test_a_disabled_organ_builds_nothing():
    manager = new_manager(bp.EmanationsConfig(enabled=False))
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()

    assert manager.enabled is False
    assert manager.modules() == {}
    assert manager.as_ego_channel().name() == "emanations"


@pytest.mark.asyncio
async def test_a_broken_declaration_costs_only_itself():
    manager = new_manager()
    await manager.set_metas(BrokenMeta(), ProbeMeta())

    assert set(manager.modules()) == {"probe"}


@pytest.mark.asyncio
async def test_the_root_channel_holds_autostarted_kinds_and_gates_the_rest():
    manager = new_manager()
    await manager.set_metas(ProbeMeta(autostart=True), OtherMeta())

    channel = manager.as_ego_channel()

    assert set(channel.children()) == {"probe"}
    assert set(channel.virtual_children()) == {"other"}


# ── when an edge dispatches a run ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_tick_starts_a_queued_run_and_its_output_reaches_the_hook():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()
    outputs = []
    manager.on_output(outputs.append)

    module = manager.modules()["probe"]
    async with module:
        loop = GatedLoop(depend_next_ego_step=True)
        receipt = await module.add(loop)
        assert "queued" in receipt

        assert await manager.tick(_anchor(1)) == 1
        await loop.send(bp.EmanationLoopState.progress, "hello")

    assert [output.state for output in outputs] == [bp.EmanationLoopState.progress]
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_one_kind_failing_to_tick_does_not_stop_the_others():
    manager = new_manager()
    await manager.set_metas(BrokenTickMeta(), ProbeMeta())
    await manager.__aenter__()

    broken = manager.modules()["broken_tick"]
    healthy = manager.modules()["probe"]
    await broken.__aenter__()
    await healthy.__aenter__()

    broken_loop = GatedLoop(kind="broken_tick", depend_next_ego_step=True)
    healthy_loop = GatedLoop(depend_next_ego_step=True)
    await broken.add(broken_loop)
    await healthy.add(healthy_loop)

    assert await manager.tick(_anchor(2)) == 1
    await healthy_loop.send(bp.EmanationLoopState.done)

    await healthy.__aexit__(None, None, None)
    await broken.__aexit__(None, None, None)
    await manager.__aexit__(None, None, None)


# ── what exit means ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_exit_closes_every_module_it_built():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()
    module = manager.modules()["probe"]
    await module.__aenter__()

    await manager.__aexit__(None, None, None)

    assert module.is_running is False


@pytest.mark.asyncio
async def test_replacing_the_kinds_closes_what_they_replaced():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()
    first = manager.modules()["probe"]
    await first.__aenter__()

    await manager.set_metas(OtherMeta())

    assert first.is_running is False
    assert set(manager.modules()) == {"other"}
    await manager.__aexit__(None, None, None)


# ── governance: what the surface shows, and when ──────────────────────────


@pytest.mark.asyncio
async def test_a_kind_added_at_runtime_appears_without_rebuilding_the_root():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    channel = manager.as_ego_channel()
    assert "other" not in channel.virtual_children()

    await manager.set_metas(ProbeMeta(), OtherMeta())

    assert "other" in channel.virtual_children()


@pytest.mark.asyncio
async def test_a_filtered_kind_never_appears_as_a_child():
    manager = new_manager(bp.EmanationsConfig(blacklist=["other"]))
    await manager.set_metas(ProbeMeta(), OtherMeta())

    children = manager.as_ego_channel().virtual_children()

    assert set(children) == {"probe"}


@pytest.mark.asyncio
async def test_a_kind_the_config_drops_disappears_on_the_next_refresh():
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta())
    channel = manager.as_ego_channel()
    assert set(channel.virtual_children()) == {"probe", "other"}

    manager.config.blacklist = ["other"]

    assert set(channel.virtual_children()) == {"probe"}


@pytest.mark.asyncio
async def test_a_kind_channel_keeps_its_identity_across_rebuilds():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    first = manager.modules()["probe"]
    channel = first.as_ego_channel()

    assert first.as_ego_channel() is channel
    assert channel.id() == "emanation:probe"

    await manager.set_metas(ProbeMeta())
    rebuilt = manager.modules()["probe"]

    assert rebuilt is not first
    assert rebuilt.as_ego_channel().id() == channel.id()


@pytest.mark.asyncio
async def test_the_root_organ_is_available_only_while_the_config_is_enabled():
    enabled = new_manager()
    disabled = new_manager(bp.EmanationsConfig(enabled=False))

    assert enabled.as_ego_channel().build.is_available() is True
    assert disabled.as_ego_channel().build.is_available() is False


@pytest.mark.asyncio
async def test_the_lifecycle_step_edge_starts_a_queued_run():
    """The regression this wiring exists for: an edge from the real bus starts a queued run.

    Both the listener and ``tick`` are async because task creation is loop-bound. A sync listener
    would be run off-loop by an earlier bus design, and the run would never start.
    """
    from ghoshell_moss.ghosts.dolores.mindset.ego_lifecycle import StepEndEvent
    from ghoshell_moss.ghosts.dolores.mindset.ego_lifecycle_bus import EgoLifecycleBus

    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()
    module = manager.modules()["probe"]
    await module.__aenter__()
    loop = GatedLoop(depend_next_ego_step=True)
    assert "queued" in await module.add(loop)

    async def on_step_end(event: StepEndEvent) -> None:
        await manager.tick(DshSessionAnchor(
            session_id=event.session_id, turn=event.turn, seq=event.seq,
        ))

    bus = EgoLifecycleBus()
    async with bus:
        bus.on_step_end(on_step_end)
        bus.fire_step_end(StepEndEvent(session_id="s-1", turn=2, step=3, seq=42))
        await bus.wait_all_done(timeout=2.0)
    await asyncio.sleep(0)

    assert set(module.running_loops()) == {"alpha"}

    await module.__aexit__(None, None, None)
    await manager.__aexit__(None, None, None)
