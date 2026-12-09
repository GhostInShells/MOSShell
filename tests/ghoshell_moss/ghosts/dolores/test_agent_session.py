"""Contract tests for DoloresAgent — the natural-language protocol over one session."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from ghoshell_moss.agents.blueprint.agentic_class import (
    AgentMethodUnavailableError,
    AgentRecursionError,
    agent_execution,
)
from ghoshell_moss.ghosts.dolores.agent.session import DoloresAgent


def _user_event(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        meta=SimpleNamespace(type="user/message"),
        data={"content": [{"type": "text", "text": text}]},
    )


class _FakeEngine:
    def __init__(self) -> None:
        self.cancels = 0
        self.runs: list[tuple[str, str, float | None]] = []
        self.injected: list[tuple[str, str]] = []

    async def cancel(self) -> None:
        self.cancels += 1

    async def inject(self, text: str, *, wait: str = "claimed") -> None:
        self.injected.append((text, wait))

    async def run(self, text: str, *, mode: str = "queue", timeout: float | None = None):
        self.runs.append((text, mode, timeout))
        return SimpleNamespace(final_response="pong", events=[_user_event(text)])


class _FakeCarrier:
    def __init__(self) -> None:
        self.engine_session = _FakeEngine()
        self.cancelled: list[str] = []

    async def cancel(self, reason: str = "") -> None:
        self.cancelled.append(reason)


def test_steer_is_one_steered_turn() -> None:
    async def _run() -> None:
        agent = DoloresAgent()
        carrier = _FakeCarrier()
        agent._session = carrier  # the only seam that avoids a live dsh

        answer = await agent.steer("hello", timeout=7.0)

        assert answer == "pong"
        assert carrier.engine_session.cancels == 1  # the stale turn is cleared first
        assert carrier.engine_session.runs == [("hello", "steer", 7.0)]

    asyncio.run(_run())


def test_steer_rejects_a_foreign_turn() -> None:
    class _ForeignEngine(_FakeEngine):
        async def run(self, text: str, *, mode: str = "queue", timeout: float | None = None):
            self.runs.append((text, mode, timeout))
            return SimpleNamespace(final_response="not mine", events=[_user_event("someone else")])

    async def _run() -> None:
        agent = DoloresAgent()
        carrier = _FakeCarrier()
        carrier.engine_session = _ForeignEngine()
        agent._session = carrier

        with pytest.raises(AgentMethodUnavailableError, match="not opened by this message"):
            await agent.steer("hello")

    asyncio.run(_run())


def test_inject_lays_context_without_a_turn() -> None:
    async def _run() -> None:
        agent = DoloresAgent()
        carrier = _FakeCarrier()
        agent._session = carrier

        await agent.inject("you are player 3")

        assert carrier.engine_session.injected == [("you are player 3", "accepted")]
        assert carrier.engine_session.runs == []

    asyncio.run(_run())


def test_cancel_injects_the_reason() -> None:
    async def _run() -> None:
        agent = DoloresAgent()
        carrier = _FakeCarrier()
        agent._session = carrier

        await agent.cancel("stop now")

        assert carrier.cancelled == ["stop now"]

    asyncio.run(_run())


def test_class_values_are_instantiation_defaults() -> None:
    class Custom(DoloresAgent):
        """A custom agent."""

        preset = "minimal"
        workspace = "."
        readonly = False

    agent = Custom(workspace="sub", readonly=True, timeout=None)

    assert agent.preset == "minimal"
    assert agent.workspace == "sub"
    assert agent.readonly is True
    assert agent.timeout is None


def test_an_agent_cannot_be_constructed_inside_a_call() -> None:
    with agent_execution():
        with pytest.raises(AgentRecursionError):
            DoloresAgent()


class _CancellingEngine:
    def __init__(self) -> None:
        self.cancels = 0

    async def cancel(self) -> None:
        self.cancels += 1

    async def run(self, text: str, *, mode: str = "queue", timeout: float | None = None):
        raise asyncio.CancelledError("stop now")


def test_steer_cancels_with_the_cancellation_message() -> None:
    async def _run() -> None:
        agent = DoloresAgent()
        carrier = _FakeCarrier()
        carrier.engine_session = _CancellingEngine()
        agent._session = carrier

        try:
            await agent.steer("hello")
        except asyncio.CancelledError:
            pass
        else:  # pragma: no cover - the fake always cancels
            raise AssertionError("steer did not propagate the cancellation")

        assert carrier.cancelled == ["stop now"]

    asyncio.run(_run())


class _CloseEngine:
    def __init__(self) -> None:
        self.archived = 0

    async def archive_session(self, *, stop: bool = False) -> None:
        self.archived += 1


class _CloseCarrier:
    def __init__(self) -> None:
        self.engine_session = _CloseEngine()
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1


def test_close_archives_an_owned_session() -> None:
    async def _run() -> None:
        agent = DoloresAgent()
        carrier = _CloseCarrier()
        agent._session = carrier

        await agent.close()

        assert carrier.engine_session.archived == 1
        assert carrier.closed == 1

    asyncio.run(_run())


def test_close_detaches_a_borrowed_session() -> None:
    async def _run() -> None:
        agent = DoloresAgent(session_id="borrowed-1")
        carrier = _CloseCarrier()
        agent._session = carrier

        await agent.close()

        assert carrier.engine_session.archived == 0
        assert carrier.closed == 1

    asyncio.run(_run())
