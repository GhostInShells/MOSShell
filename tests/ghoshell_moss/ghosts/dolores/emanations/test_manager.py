"""What the manager owns: which kinds exist, and when an edge dispatches a run.

Every test assembles real objects — a manager, real declarations, real modules and loops. The
connection and context a module holds are ``None`` because nothing here opens a session.
"""

import asyncio

import pytest
from _emanations_support import (
    BrokenMeta,
    BrokenTickMeta,
    ExplodingMeta,
    GatedLoop,
    HeadlessMeta,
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
    await manager.set_metas(Counting(default_child=True))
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
async def test_only_mounted_kinds_are_children_of_the_root():
    """Loaded kinds stay out of the child tree until mounted — unmounted, they are hints."""
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta())

    channel = manager.as_ego_channel()
    assert set(channel.children()) == set()
    assert set(channel.virtual_children()) == set()

    await manager.mount("probe")
    await manager.mount("other")
    assert set(channel.virtual_children()) == {"probe", "other"}

    await manager.unmount("other")
    assert set(channel.virtual_children()) == {"probe"}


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
    # Loaded, still only a hint: the child tree changes on mount, not on load.
    assert "other" not in channel.virtual_children()
    await manager.mount("other")

    assert "other" in channel.virtual_children()


@pytest.mark.asyncio
async def test_a_filtered_kind_never_appears_as_a_child():
    manager = new_manager(bp.EmanationsConfig(blacklist=["other"]))
    await manager.set_metas(ProbeMeta(), OtherMeta())
    await manager.mount("probe")

    children = manager.as_ego_channel().virtual_children()

    assert set(children) == {"probe"}


@pytest.mark.asyncio
async def test_a_kind_the_config_drops_disappears_on_the_next_refresh():
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta())
    await manager.mount("probe")
    await manager.mount("other")
    channel = manager.as_ego_channel()
    assert set(channel.virtual_children()) == {"probe", "other"}

    manager.config.blacklist = ["other"]

    assert set(channel.virtual_children()) == {"probe"}


@pytest.mark.asyncio
async def test_a_rebuilt_kind_gets_a_fresh_channel_identity():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    first = manager.modules()["probe"]
    old_id = first.as_ego_channel().id()

    await manager.set_metas(ProbeMeta())
    rebuilt = manager.modules()["probe"]

    assert rebuilt is not first
    assert rebuilt.as_ego_channel().id() != old_id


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


# ── who starts a module, and who may close it ────────────────────────────


@pytest.mark.asyncio
async def test_a_loaded_module_belongs_to_the_manager_not_its_channel():
    """The manager owns every loaded module: closing the view must leave the module up."""
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()

    module = manager.modules()["probe"]
    assert module.is_running  # the manager opened it, before any channel existed

    channel = module.as_ego_channel()
    async with channel.bootstrap():
        assert module.is_running

    assert module.is_running  # closing the view is not closing the module
    await manager.__aexit__(None, None, None)
    assert not module.is_running


@pytest.mark.asyncio
async def test_a_loaded_kind_is_started_by_the_manager_and_its_channel_is_only_a_view():
    """Every loaded module runs; opening or closing its channel never changes that."""
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()

    module = manager.modules()["probe"]
    assert module.is_running

    channel = module.as_ego_channel()
    async with channel.bootstrap():
        assert module.is_running

    assert module.is_running
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_a_headless_kind_is_readable_even_though_it_has_no_channel():
    """No verbs is not invisibility: `instances` has to name it and say it never started."""
    manager = new_manager()
    await manager.set_metas(HeadlessMeta())
    await manager.__aenter__()

    root = manager.as_ego_channel()
    assert root.virtual_children() == {}  # nothing to mount, and no crash

    async with root.bootstrap() as runtime:
        text = await runtime.execute_command("instances")

    assert "headless: running" in text
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_instances_is_summarized_and_paged():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()
    module = manager.modules()["probe"]
    async with module:
        for name in ("alpha", "beta", "gamma"):
            await module.add(GatedLoop(name=name, depend_next_ego_step=True))

        root = manager.as_ego_channel()
        async with root.bootstrap() as runtime:
            full = await runtime.execute_command("instances")
            page = await runtime.execute_command(
                "instances", kwargs={"limit": 1, "offset": 1}
            )
            queued = await runtime.execute_command(
                "instances", kwargs={"state": "queued"}
            )

    assert "emanations: 1 loaded kind(s) · 3 instance(s) (0 active, 3 queued)" in full
    assert "probe/alpha: queued" in full and "probe/gamma: queued" in full
    assert "probe/beta: queued" in page
    assert "probe/alpha" not in page and "probe/gamma" not in page
    assert "rows 2-2 of 3" in page
    assert "filtered by state=queued" in queued
    assert "probe/alpha: queued" in queued
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_a_module_that_fails_to_start_costs_only_its_own_kind():
    """The ghost still boots; the reason is data the ego can read, not a swallowed exception."""
    manager = new_manager()
    await manager.set_metas(ExplodingMeta(), ProbeMeta())
    await manager.__aenter__()

    states = manager.kind_states()
    assert states["exploding"][0] == "failed"
    assert "cannot start on purpose" in states["exploding"][1]
    assert states["probe"][0] == "running"

    root = manager.as_ego_channel()
    async with root.bootstrap() as runtime:
        text = await runtime.execute_command("instances")

    assert "exploding: failed" in text
    assert "cannot start on purpose" in text
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_a_rebuild_while_running_leaves_the_new_default_module_open():
    """Nothing else would have opened it: the manager rebuilds, so the manager must start."""
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()

    first = manager.modules()["probe"]
    assert first.is_running

    await manager.set_metas(ProbeMeta())

    rebuilt = manager.modules()["probe"]
    assert rebuilt is not first
    assert rebuilt.is_running
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_a_kind_channel_points_at_its_own_source():
    """Verbs ride the interface; the mechanism lives in the class. The path is generated, so a
    kind never has to maintain it — and a moved class cannot leave a stale line behind."""
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    module = manager.modules()["probe"]

    instruction = module.channel_instruction

    assert "create an instance" in instruction  # the kind's own words come first
    assert "ProbeModule" in instruction
    assert "read that source" in instruction


@pytest.mark.asyncio
async def test_only_default_children_are_loaded_at_boot():
    """Discovery is not loading: a non-default kind is listed, not built, until `load`."""
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta(default_child=False))
    await manager.__aenter__()

    assert set(manager.modules()) == {"probe"}
    assert set(manager.manifest()) == {"probe", "other"}
    assert manager.as_ego_channel().virtual_children() == {}
    await manager.mount("probe")
    assert set(manager.as_ego_channel().virtual_children()) == {"probe"}
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_unload_closes_a_kind_and_leaves_it_in_the_notice():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()
    module = manager.modules()["probe"]
    assert module.is_running

    receipt = await manager.unload("probe")

    assert "unloaded `probe`" in receipt
    assert "probe" not in manager.modules()
    assert not module.is_running
    assert "probe" in manager.manifest()
    assert manager.as_ego_channel().virtual_children() == {}
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_load_restores_an_unloaded_kind():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()
    await manager.unload("probe")

    receipt = await manager.set_meta(manager.manifest()["probe"])

    assert "loaded `probe`" in receipt
    assert manager.modules()["probe"].is_running
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_unload_of_a_kind_that_is_not_loaded_is_a_receipt():
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta(default_child=False))

    receipt = await manager.unload("other")

    assert "is not loaded" in receipt


@pytest.mark.asyncio
async def test_the_root_notice_lists_every_kind_with_its_loaded_state():
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta(default_child=False))

    root = manager.as_ego_channel()
    async with root.bootstrap() as runtime:
        await runtime.refresh_metas()
        catalog = runtime.self_meta().named_notices["catalog"]

    assert "[probe]: a kind for tests ([loaded])" in catalog
    assert "[other]: another kind for tests ([not loaded])" in catalog


@pytest.mark.asyncio
async def test_an_unmounted_kind_carries_a_brief_hint_until_mounted_then_the_hint_is_dropped():
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta())
    root = manager.as_ego_channel()
    async with root.bootstrap() as runtime:
        await runtime.refresh_metas()
        named = dict(runtime.self_meta().named_notices)
        assert named.get("probe") == "idle"
        assert named.get("other") == "idle"
        assert "probe" not in root.virtual_children()

        await manager.mount("probe")
        await runtime.refresh_metas()
        named = dict(runtime.self_meta().named_notices)
        assert named.get("probe") is None
        assert "probe" in root.virtual_children()
        assert named.get("other") == "idle"

        await manager.unmount("probe")
        await runtime.refresh_metas()
        named = dict(runtime.self_meta().named_notices)
        assert named.get("probe") == "idle"


@pytest.mark.asyncio
async def test_brief_reports_live_counts_from_memory():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    await manager.__aenter__()
    module = manager.modules()["probe"]
    async with module:
        loop = GatedLoop(depend_next_ego_step=True)
        await module.add(loop)
        assert module.brief() == "1 queued"
        assert await manager.tick(_anchor(1)) == 1
        assert module.brief() == "1 running"
        await module.stop("alpha", "test")
    await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_mount_refuses_a_kind_that_is_not_loaded():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())

    receipt = await manager.mount("other")

    assert "is not loaded" in receipt
    assert "probe" in receipt
    assert manager.mounted_kinds() == set()


@pytest.mark.asyncio
async def test_send_lands_a_message_in_the_emanations_inbox(tmp_path):
    """The root sugar: `send(kind/name, text__)` is the one way to message any emanation."""
    from ghoshell_container import Container

    from ghoshell_moss.core.blueprint.message_bus import MessageBus
    from ghoshell_moss.ghosts.dolores.emanation.manager import LocalEmanationsManager
    from ghoshell_moss.project.messagebox.bus import LocalMessageBus
    from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

    bus = LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"),
        default_account="ghost/moss",
    )
    container = Container()
    container.set(MessageBus, bus)
    manager = LocalEmanationsManager(container, config=bp.EmanationsConfig())
    await manager.set_metas(ProbeMeta())
    root = manager.as_ego_channel()
    try:
        async with root.bootstrap(container) as runtime:
            receipt = await runtime.execute_command(
                "send", kwargs={"target": "probe/alpha", "text__": "hello there"}
            )
            assert "sent #" in receipt
            assert "emanation/probe/alpha:inbox" in receipt

            box = bus.account("emanation/probe/alpha")
            messages = box.read("emanation/probe/alpha", limit=10)
            assert [message.body for message in messages] == ["hello there"]
            assert messages[0].sender == "ghost/moss"

            bad = await runtime.execute_command(
                "send", kwargs={"target": "not-a-target", "text__": "x"}
            )
            assert "kind/name" in bad
            unknown = await runtime.execute_command(
                "send", kwargs={"target": "nope/x", "text__": "x"}
            )
            assert "no loaded kind" in unknown
    finally:
        bus.close()
