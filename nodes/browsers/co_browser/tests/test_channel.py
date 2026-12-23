"""co_browser exec is async by default — receipt now, result by notify signal."""

from __future__ import annotations

import asyncio

import pytest

import ghoshell_co_browser.channel as channel_mod
from ghoshell_co_browser.channel import build_co_browser_channel
from ghoshell_co_browser.frame import FrameState
from ghoshell_co_browser.store import FrameStore


class FakeSurface:
    def __init__(self) -> None:
        self.frames: list[dict] = []

    async def broadcast(self, frame: dict) -> None:
        self.frames.append(frame)


class FakeEval:
    delay = 0.0
    fail = False

    def __init__(self, *args, **kwargs) -> None:
        self.source = "FAKE_DOMAIN_SOURCE"
        self.ran: list[str] = []

    async def start(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    def interrupt(self) -> None:
        return None

    def history(self, n: int = 10) -> str:
        return ""

    async def exec(self, code: str, timeout: float | None = None) -> str:
        self.ran.append(code)
        await asyncio.sleep(FakeEval.delay)
        if FakeEval.fail:
            raise RuntimeError("boom")
        return f"result:{code}"


@pytest.fixture(autouse=True)
def fake_eval(monkeypatch):
    FakeEval.delay = 0.0
    FakeEval.fail = False
    monkeypatch.setattr(channel_mod, "ModuleEval", FakeEval)
    yield


def _channel():
    store = FrameStore()
    surface = FakeSurface()
    signals: list = []
    chan = build_co_browser_channel(
        "domain.py", None, store=store, surface=surface, signaler=signals.append,
    )
    return chan, store, surface, signals


async def _settle(store: FrameStore, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        frames = store.frames()
        if frames and all(f.settled for f in frames):
            return
        await asyncio.sleep(0.005)
    raise AssertionError("frame never settled")


@pytest.mark.asyncio
async def test_exec_is_async_by_default_and_signals_its_result():
    FakeEval.delay = 0.05
    chan, store, _surface, signals = _channel()
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command("exec", kwargs={"text__": "print(1)"})
        assert "running" in out and "signal" in out
        assert signals == [], "the receipt returns before the result"

        await _settle(store)
        frame = store.frames()[0]
        assert frame.state is FrameState.DONE
        assert frame.result == "result:print(1)"
        assert len(signals) == 1
        text = signals[0].messages[0].to_content_string()
        assert "done" in text and "result:print(1)" in text


@pytest.mark.asyncio
async def test_exec_wait_true_blocks_and_returns_the_result_without_a_signal():
    chan, store, _surface, signals = _channel()
    async with chan.bootstrap() as runtime:
        out = await runtime.execute_command(
            "exec", kwargs={"text__": "print(2)", "wait": True},
        )
        assert out == "result:print(2)"
        assert signals == []
        assert store.frames()[0].state is FrameState.DONE


@pytest.mark.asyncio
async def test_background_error_also_reaches_the_ghost_as_a_signal():
    FakeEval.fail = True
    chan, store, _surface, signals = _channel()
    async with chan.bootstrap() as runtime:
        await runtime.execute_command("exec", kwargs={"text__": "print(3)"})
        await _settle(store)
        assert store.frames()[0].state is FrameState.ERROR
        assert len(signals) == 1
        assert "error" in signals[0].messages[0].to_content_string()


@pytest.mark.asyncio
async def test_aexec_is_gone_and_exec_carries_the_wait_flag():
    chan, _store, _surface, _signals = _channel()
    async with chan.bootstrap() as runtime:
        assert runtime.get_command("exec") is not None
        assert runtime.get_command("aexec") is None
