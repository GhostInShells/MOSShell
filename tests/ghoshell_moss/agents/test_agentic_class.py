"""Contract tests for the agentic class surface — a fake driver, no dsh."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from ghoshell_moss.agents.blueprint.agentic_class import (
    AgentClassDriver,
    AgentConfig,
    AgentCtx,
    AgentMethodError,
    AgentMethodUnavailableError,
    CallRecord,
    agent_class,
    agent_method,
)


class FakeDriver(AgentClassDriver):
    _last: FakeDriver | None = None

    @classmethod
    def for_loop(cls) -> FakeDriver:
        if cls._last is None:
            cls._last = cls()
        return cls._last

    def __init__(self) -> None:
        self.prepared: list[tuple[AgentCtx, object, str]] = []
        self.called: list[tuple[object, str, list, dict]] = []

    async def prepare(self, ctx: AgentCtx, target: object, method) -> None:
        self.prepared.append((ctx, target, method.__name__))

    async def call(self, ctx: AgentCtx, target: object, method, *args, **kwargs):
        self.called.append((target, method.__name__, list(args), dict(kwargs)))
        result = f"secret={target.secret}"
        ctx.calls.append(
            CallRecord(
                method=method.__name__,
                args=list(args),
                kwargs=dict(kwargs),
                returned=result,
                session_id=ctx.session_id,
            )
        )
        return result


def _example():
    @agent_class(AgentConfig(effort="high"), driver=FakeDriver)
    class Example:
        def __init__(self, secret: str) -> None:
            self.secret = secret

        @agent_method
        async def tell_secret(self) -> str:
            ...

    return Example


def test_context_is_per_instance_and_session_is_bindable() -> None:
    FakeDriver._last = None
    Example = _example()

    async def _run() -> None:
        driver = FakeDriver.for_loop()
        first = Example("a")
        second = Example("b")
        first_ctx = AgentCtx.get(first)
        second_ctx = AgentCtx.get(second)
        assert first_ctx is not None
        assert second_ctx is not None
        assert first_ctx is not second_ctx

        first_ctx.set_session_id("session-a")
        assert await first.tell_secret() == "secret=a"
        assert await second.tell_secret() == "secret=b"

        assert driver.called[0][0] is first
        assert driver.called[1][0] is second
        assert first_ctx.session_id == "session-a"
        assert first_ctx.last_call is not None
        assert first_ctx.last_call.returned == "secret=a"
        assert first_ctx.last_call.session_id == "session-a"

    asyncio.run(_run())


def test_session_id_is_frozen_after_the_first_call() -> None:
    FakeDriver._last = None
    Example = _example()

    async def _run() -> None:
        instance = Example("a")
        await instance.tell_secret()
        ctx = AgentCtx.get(instance)
        assert ctx is not None
        with pytest.raises(AgentMethodError, match="before the first call"):
            ctx.set_session_id("late")

    asyncio.run(_run())


def test_unbound_method_is_refused() -> None:
    class Other:
        @agent_method
        async def tell_secret(self) -> str:
            ...

    with pytest.raises(AgentMethodUnavailableError, match="not bound"):
        asyncio.run(Other().tell_secret())


# ── the answer protocol — one syntax, three blocks ───────────────────────


def test_raw_block_is_taken_verbatim() -> None:
    from ghoshell_moss.agents.blueprint.agentic_class_protocol import parse_answer as _parse_answer

    parsed = _parse_answer("<raw>\n这是一段话, 不是代码。\n</raw>")

    assert parsed.raw == "这是一段话, 不是代码。"
    assert parsed.run is None
    assert parsed.debug is None
    assert parsed.error is None


def test_raw_block_keeps_the_payload_text() -> None:
    from ghoshell_moss.agents.blueprint.agentic_class_protocol import parse_answer as _parse_answer

    parsed = _parse_answer("<raw>\n  keep spaces\nand lines\n</raw>")

    assert parsed.raw == "  keep spaces\nand lines"


def test_a_run_block_still_answers() -> None:
    from ghoshell_moss.agents.blueprint.agentic_class_protocol import parse_answer as _parse_answer

    parsed = _parse_answer("<run>\nasync def __run__(self):\n    return 1\n</run>")

    assert parsed.raw is None
    assert parsed.debug is None
    assert parsed.run is not None


def test_the_old_prefix_is_not_a_dialect() -> None:
    from ghoshell_moss.agents.blueprint.agentic_class_protocol import parse_answer as _parse_answer

    parsed = _parse_answer("raw:\n这是一段话。")

    assert parsed.raw is None
    assert parsed.run is None
    assert parsed.debug is None
    assert parsed.error is None


def test_two_blocks_are_a_protocol_error() -> None:
    from ghoshell_moss.agents.blueprint.agentic_class_protocol import parse_answer as _parse_answer

    parsed = _parse_answer(
        "<debug>\nasync def debug(self) -> str:\n    return 'x'\n</debug>\n"
        "<run>\nasync def __run__(self):\n    return 1\n</run>"
    )

    assert parsed.error is not None
    assert "whole answer" in parsed.error


def test_prose_before_a_block_is_not_an_answer() -> None:
    from ghoshell_moss.agents.blueprint.agentic_class_protocol import parse_answer as _parse_answer

    parsed = _parse_answer("Here is the answer:\n<run>\nasync def __run__(self):\n    return 1\n</run>")

    assert parsed.run is None
    assert parsed.error is None  # no block at the start: the retry path, not a parse


def test_quoted_blocks_inside_a_payload_are_content() -> None:
    from ghoshell_moss.agents.blueprint.agentic_class_protocol import parse_answer as _parse_answer

    parsed = _parse_answer(
        "<run>\nasync def __run__(self):\n"
        "    # answer with <debug> only if needed\n"
        "    return '<debug>x</debug>'\n</run>"
    )

    assert parsed.error is None
    assert parsed.run is not None


def test_a_debug_block_compiles_and_runs_against_the_live_instance() -> None:
    """The <debug> block must be executable Python: CPython refuses to bind ``__debug__``,
    so the block defines ``debug`` and that is the name the driver looks up."""
    from types import ModuleType

    from ghoshell_moss.agents.blueprint.agentic_class_protocol import compile_generated as _compile_generated

    namespace = ModuleType("debug_facsimile")
    code = "async def debug(self, name: str = 'x') -> str:\n    return f'{self.secret}:{name}'"
    fn = _compile_generated(namespace, code, "debug")

    async def _run() -> None:
        assert await fn(SimpleNamespace(secret="s"), "n") == "s:n"

    asyncio.run(_run())


def test_dsml_style_is_not_a_second_syntax() -> None:
    from ghoshell_moss.agents.blueprint.agentic_class_protocol import parse_answer as _parse_answer

    parsed = _parse_answer("<|run|>\nasync def __run__(self):\n    return 1\n<|/run|>")

    assert parsed.run is None
    assert parsed.error is None


class _Event:
    def __init__(self, kind: str, text: str) -> None:
        self.meta = SimpleNamespace(type=kind)
        self.data = {"content": [{"type": "text", "text": text}]}


def test_turn_ownership_is_proven_by_the_call_id() -> None:
    from ghoshell_moss.ghosts.dolores.agent.driver import _turn_opened_by

    events = [_Event("user/message", '<call id="abc123" method="ask">')]

    assert _turn_opened_by(events, "abc123") is True
    assert _turn_opened_by(events, "ffff") is False


class _HangingDriver(AgentClassDriver):
    _last = None

    @classmethod
    def for_loop(cls):
        if cls._last is None:
            cls._last = cls()
        return cls._last

    def __init__(self) -> None:
        self.cancelled: list[str] = []

    async def prepare(self, ctx, target, method) -> None:
        pass

    async def call(self, ctx, target, method, *args, **kwargs):
        await asyncio.sleep(30)

    async def cancel(self, ctx, reason: str = "") -> None:
        self.cancelled.append(reason)


def test_cancellation_carries_a_reason() -> None:
    _HangingDriver._last = None

    @agent_class(AgentConfig(), driver=_HangingDriver)
    class Slow:
        @agent_method
        async def wait(self) -> str:
            ...

    async def _run() -> None:
        driver = _HangingDriver.for_loop()
        instance = Slow()
        task = asyncio.create_task(instance.wait())
        await asyncio.sleep(0.01)
        task.cancel("user interrupted")
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        assert driver.cancelled == ["user interrupted"]

    asyncio.run(_run())
