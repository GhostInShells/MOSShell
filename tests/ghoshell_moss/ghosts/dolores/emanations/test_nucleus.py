"""What the nucleus promises: one output becomes one impulse, and nothing is lost in between.

The rig is real end to end — manager, module, loop, nucleus — so a test never pokes a private
buffer: it sends an output through the loop and reads what the nucleus offers back.
"""

import pytest
from _emanations_support import emanations_rig
from ghoshell_container import Container

from ghoshell_moss.core.blueprint.mindflow import ChallengeMode, Priority, Signal
from ghoshell_moss.ghosts.dolores.emanation import blueprint as bp
from ghoshell_moss.ghosts.dolores.emanation.manager import LocalEmanationsManager
from ghoshell_moss.ghosts.dolores.emanation.nucleus import (
    NAME,
    OUTPUT_TAG,
    EmanationNucleus,
    EmanationNucleusMeta,
)

# ── one output, one impulse ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_one_output_becomes_one_impulse():
    async with emanations_rig() as rig:
        await rig.loop.send(bp.EmanationLoopState.progress, "hello")

        assert len(rig.fired) == 1
        impulse = rig.fired[0]
        assert impulse.source == NAME
        assert impulse.role == "mind"
        assert impulse.priority is Priority.BACKGROUND
        assert impulse.mode == ChallengeMode.next.value
        assert impulse.complete is True
        assert "probe/alpha" in impulse.description
        assert "progress" in impulse.description


@pytest.mark.asyncio
async def test_the_impulse_carries_one_container_with_the_run_identity():
    async with emanations_rig() as rig:
        await rig.loop.send(
            bp.EmanationLoopState.idled, "waiting", "for a steer", reason="idle",
        )

        assert len(rig.fired) == 1
        impulse = rig.fired[0]
        assert len(impulse.messages) == 1

        container = impulse.messages[0]
        assert container.meta.tag == OUTPUT_TAG
        assert container.meta.attributes["name"] == "probe/alpha"
        assert container.meta.attributes["state"] == bp.EmanationLoopState.idled.value
        assert container.meta.attributes["at"]
        assert len(container.contents) == 2


@pytest.mark.asyncio
async def test_a_terminal_output_without_messages_does_not_knock():
    async with emanations_rig() as rig:
        await rig.loop.send(bp.EmanationLoopState.done)

        # A bare ending carries no word for the ego: the kind's named notice already shows
        # the run is gone, so the nucleus neither fires nor buffers an impulse for it.
        assert rig.fired == []
        assert rig.nucleus.status() == ""


@pytest.mark.asyncio
async def test_a_terminal_output_with_a_message_still_arrives():
    async with emanations_rig() as rig:
        await rig.loop.send(bp.EmanationLoopState.done, "the answer")

        assert len(rig.fired) == 1
        container = rig.fired[0].messages[0]
        assert container.meta.attributes["state"] == bp.EmanationLoopState.done.value
        assert len(container.contents) == 1


# ── the buffer lifecycle ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_peek_ranks_without_consuming_and_attended_delivers_the_burst():
    async with emanations_rig() as rig:
        await rig.loop.send(bp.EmanationLoopState.progress, "one")
        await rig.loop.send(bp.EmanationLoopState.progress, "two")

        first = rig.nucleus.peek()
        assert first is not None
        assert rig.nucleus.peek() is first  # still buffered, not consumed

        carrier = rig.nucleus.attended(first)
        assert carrier is not None
        assert len(carrier.messages) == 2
        assert rig.nucleus.peek() is None


@pytest.mark.asyncio
async def test_suppress_keeps_the_delivery_and_holds_the_next_offer():
    async with emanations_rig() as rig:
        await rig.loop.send(bp.EmanationLoopState.progress, "one")
        assert len(rig.fired) == 1

        rig.nucleus.suppress(rig.fired[0])
        await rig.loop.send(bp.EmanationLoopState.progress, "two")

        # Losing an arbitration never loses content: the second output is buffered, not offered.
        assert len(rig.fired) == 1
        carrier = rig.nucleus.attended(rig.nucleus.peek())
        assert carrier is not None
        assert len(carrier.messages) == 2


@pytest.mark.asyncio
async def test_ignored_drops_one_delivery():
    async with emanations_rig() as rig:
        await rig.loop.send(bp.EmanationLoopState.progress, "one")
        await rig.loop.send(bp.EmanationLoopState.progress, "two")

        rig.nucleus.ignored(rig.nucleus.peek())
        carrier = rig.nucleus.attended(rig.nucleus.peek())

        assert carrier is not None
        assert len(carrier.messages) == 1


@pytest.mark.asyncio
async def test_status_reports_only_while_something_is_pending():
    async with emanations_rig() as rig:
        assert rig.nucleus.status() == ""

        await rig.loop.send(bp.EmanationLoopState.progress, "one")
        assert rig.nucleus.status().startswith("pending: 1")

        rig.nucleus.attended(rig.nucleus.peek())
        assert rig.nucleus.status() == ""


# ── nothing comes in, and exit unhooks ────────────────────────────────────


@pytest.mark.asyncio
async def test_no_signal_is_routed_into_the_nucleus():
    async with emanations_rig() as rig:
        assert rig.nucleus.signals() == []
        rig.nucleus.add_signal(Signal(name="anything"))
        assert rig.nucleus.status() == ""


@pytest.mark.asyncio
async def test_exit_unhooks_the_output_path():
    async with emanations_rig() as rig:
        await rig.nucleus.__aexit__(None, None, None)
        await rig.loop.send(bp.EmanationLoopState.progress, "after exit")

        assert rig.fired == []
        assert rig.nucleus.peek() is None


def test_the_meta_builds_a_nucleus_from_the_container():
    container = Container()
    manager = LocalEmanationsManager(container, config=bp.EmanationsConfig())
    container.set(bp.EmanationsManager, manager)

    nucleus = EmanationNucleusMeta().factory(container)

    assert isinstance(nucleus, EmanationNucleus)
    assert EmanationNucleus.__abstractmethods__ == frozenset()
