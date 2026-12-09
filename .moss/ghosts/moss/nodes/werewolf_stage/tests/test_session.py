"""A whole scripted game: the session's event pipeline and secret discipline."""

from __future__ import annotations

import asyncio
from pathlib import Path

from stage.game import GameSession, ScriptedPlayer


class Stage:
    def __init__(self) -> None:
        self.events = []

    def enqueue(self, event: dict) -> None:
        self.events.append(event)

    async def wait_shown(self, seq: int) -> None:
        return None


def _run(seed: int = 7) -> GameSession:
    async def scenario() -> GameSession:
        ScriptedPlayer._delay = 0
        stage = Stage()
        session = GameSession(stage, seed, demo=True, workspace=Path("."))
        await session.run()
        return session

    return asyncio.run(scenario())


def test_a_scripted_nine_player_game_reaches_an_end() -> None:
    session = _run()
    assert session.status == "done"
    assert session.game.winner() is not None
    assert len(session.state(False)["players"]) == 9
    assert any(event["kind"] == "night.death" for event in session.events)
    assert any(event["kind"] == "speech" for event in session.events)
    assert any("投给" in line for line in session.game.log)


def test_public_state_hides_secret_events_and_god_view_shows_them() -> None:
    session = _run()
    hidden = session.state(reveal=False)
    shown = session.state(reveal=True)
    assert not any(event.get("secret") for event in hidden["events"])
    assert any(event.get("secret") for event in shown["events"])
    assert all("查验" not in line for line in session.game.log)
    assert all("女巫" not in line for line in session.game.log)


def test_export_carries_secrets_for_the_archive() -> None:
    session = _run()
    data = session.export()
    assert data["seed"] == 7
    assert len(data["players"]) == 9
    assert any(event.get("secret") for event in data["events"])


class _GatedStage:
    """Presentation that only moves when the test releases it."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.waited: list[int] = []
        self.release = asyncio.Event()

    def enqueue(self, event: dict) -> None:
        self.events.append(event)

    async def wait_shown(self, seq: int) -> None:
        self.waited.append(seq)
        await self.release.wait()


def test_the_game_waits_for_the_show_at_every_turn() -> None:
    """A stalled presentation holds the table at the turn boundary — the bug a
    free-running game caused: it finished behind a paused page."""

    async def scenario() -> None:
        ScriptedPlayer._delay = 0
        stage = _GatedStage()
        session = GameSession(stage, 7, demo=True, workspace=Path("."))
        task = asyncio.create_task(session.run())
        await asyncio.sleep(0.05)
        assert [event["kind"] for event in stage.events] == ["game.start"]
        assert not task.done()
        stage.release.set()
        await asyncio.wait_for(task, timeout=5)
        assert session.status == "done"
        assert len(stage.waited) > 10
        assert stage.waited == sorted(stage.waited)

    asyncio.run(scenario())
