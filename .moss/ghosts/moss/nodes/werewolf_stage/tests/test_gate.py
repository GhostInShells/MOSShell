"""The gate: pause holds, step releases exactly one action, stop raises."""

from __future__ import annotations

import asyncio

from stage.game import GameStopped, Gate


def test_step_releases_exactly_one_checkpoint() -> None:
    async def scenario() -> None:
        gate = Gate()
        results = []

        async def worker() -> None:
            for index in range(3):
                await gate.checkpoint(consume_step=True)
                results.append(index)

        gate.pause()
        task = asyncio.create_task(worker())
        await asyncio.sleep(0.02)
        assert results == []
        gate.step()
        await asyncio.sleep(0.02)
        assert results == [0]
        gate.step()
        await asyncio.sleep(0.02)
        assert results == [0, 1]
        assert gate.paused is True
        gate.resume()
        await task
        assert results == [0, 1, 2]

    asyncio.run(scenario())


def test_stop_raises_at_the_next_checkpoint() -> None:
    async def scenario() -> bool:
        gate = Gate()
        gate.pause()
        gate.stop()
        try:
            await gate.checkpoint(consume_step=True)
        except GameStopped:
            return True
        return False

    assert asyncio.run(scenario()) is True
