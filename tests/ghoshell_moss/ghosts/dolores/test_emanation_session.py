"""Contract tests for ``EmanationSession`` — body order, transport, and the tool pump.

No dsh here: a fake connection/session pins the RPC sequence and the wire payloads, while the
shell is real — it is local, and the pump's blocking interpret must actually execute. The live
half is ``acceptance_emanation.py`` (needs a restart that loads the plugin).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from ghoshell_dsh.blueprint.models.session_events import Message as DshMessage
from ghoshell_dsh.blueprint.models.session_events import SessionEvent, SessionEventMeta
from ghoshell_dsh.v0_2_0.session import DshRunResult

from ghoshell_moss.deepseek_harness.v0_2_0 import (
    AssistantMessageEvent,
    DshSessionAnchor,
    TokenUsage,
    ToolCallEvent,
    TurnEnd,
    TurnEndReason,
    TurnStart,
    model_to_event,
)
from ghoshell_moss.ghosts.dolores.emanation.session import (
    EmanationInfo,
    EmanationSession,
)
from ghoshell_moss.message import Message


def _envelope(model_cls, **kwargs):
    model = model_cls(meta=SessionEventMeta(type=model_cls.event_type(), seq=1, time=1), **kwargs)
    return model_to_event(model)


def _tool_call(name: str, arguments: dict, *, turn: int = 1, call_id: str = "call-1"):
    return _envelope(
        ToolCallEvent,
        turn=turn,
        step=1,
        callId=call_id,
        name=name,
        arguments=json.dumps(arguments),
    )


class _FakeDshSession:
    def __init__(self) -> None:
        self.handlers: dict[str, list] = {}
        self.usage = TokenUsage(inputTokens=3, outputTokens=1)
        self.runs: list[str] = []
        self.archived = False
        self._turn = 0

    def on_session_event(self, name, handler):
        self.handlers.setdefault(name, []).append(handler)

        def _remove():
            self.handlers[name].remove(handler)

        return _remove

    @property
    def token_usage(self):
        return self.usage

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def emit(self, event) -> None:
        # Mirrors the real dispatcher: exact name first, then the wildcard listeners.
        for name in (event.meta.type, "*"):
            for handler in list(self.handlers.get(name, [])):
                await handler(event)

    async def when_idle(self):
        return None

    async def run(self, content, *, mode="queue", timeout=None):
        self.runs.append(content)
        self._turn += 1
        turn = self._turn
        # The prompt's own user/message rides the turn — steer verifies ownership with it.
        prompt_event = SessionEvent(
            meta=SessionEventMeta(type="user/message", seq=1, time=1),
            data={"content": [{"type": "text", "text": content}]},
        )
        await self.emit(_envelope(TurnStart, turn=turn))
        await self.emit(_envelope(
            AssistantMessageEvent,
            turn=turn,
            step=1,
            message=DshMessage(content=[{"type": "text", "text": "done"}]),
            usage=self.usage,
        ))
        await self.emit(_envelope(TurnEnd, turn=turn, reason=TurnEndReason(kind="completed")))
        return DshRunResult(
            session_id="s-1", turn=turn, final_response="done", finish_reason="completed",
            events=[prompt_event],
        )

    async def archive_session(self, *, stop=False):
        self.archived = True

    async def cancel(self):
        self.cancelled = getattr(self, "cancelled", 0) + 1
        return {"cancelled": True}


class _FakeConnection:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.session = _FakeDshSession()
        self.on_create = None

    def attach_session(self, session_id, logger=None, follow=True):
        self.session_id = session_id
        return self.session

    async def call(self, path, payload=None, timeout=None):
        if path.endswith("/create") and self.on_create is not None:
            self.on_create()
        self.calls.append((path, payload or {}))
        if path.endswith("/create"):
            return {"sessionId": "s-1", "thinkingToken": "t-1"}
        if path.endswith("/inject"):
            return {"received": True}
        if path.endswith("/emanation/compact"):
            return {"replaced": 2}
        if path.endswith("/close"):
            return {"closed": True}
        if path.endswith("/tool-result"):
            return {"ok": True}
        raise AssertionError(f"unexpected route {path}")

    def by_route(self, suffix: str) -> list[dict]:
        return [payload for path, payload in self.calls if path.endswith(suffix)]


def _session(conn: _FakeConnection, **kwargs) -> EmanationSession:
    return EmanationSession(
        conn,
        info=EmanationInfo(name="journal", kind="dreamer", description="test session"),
        instruction="you are a worker",
        workspace=Path("/tmp"),
        **kwargs,
    )


async def _until(predicate, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached in time")


@pytest.mark.asyncio
async def test_body_starts_before_session_and_one_turn_lands():
    conn = _FakeConnection()
    session = _session(conn)
    shell_running_at_create: list[bool] = []
    conn.on_create = lambda: shell_running_at_create.append(session.body.shell.is_running())
    async with session:
        index, epoch = session.epoch_payload()
        epoch_text = "\n".join(block.get("text", "") for block in epoch)
        assert '<channel path="__main__">' in epoch_text
        await session.inject_epoch(epoch=epoch, epoch_index=index)
        run = await session.steer([Message.new().with_content("work")])

    assert (run.turn, run.final_response, run.stop_reason) == (1, "done", "completed")
    names = [path.rsplit("/", 1)[-1] for path, _ in conn.calls]
    assert names == ["create", "inject", "close"], "body must exist before create; close last"
    assert shell_running_at_create == [True], "the shell must be up before the session is created"

    create = conn.by_route("/create")[0]
    assert create["instruction"].startswith("you are a worker")
    assert "MOSS (Model-Oriented Operating System Shell)" in create["instruction"]
    assert create["permission"] == "read-only"
    assert conn.by_route("/inject")[0]["epochIndex"] == 1
    assert conn.session.runs == ["work"]


@pytest.mark.asyncio
async def test_interpret_blocks_then_injects_the_moment_before_answering():
    conn = _FakeConnection()
    session = _session(conn)
    async with session:
        await conn.session.emit(_tool_call("moss_interpret", {"ctml": '<sleep duration="0.01"/>'}))
        await _until(lambda: bool(conn.by_route("/tool-result")))

    result = conn.by_route("/tool-result")[0]
    assert result["cancel"] is False
    assert result["sessionId"] == "s-1"
    assert result["result"]["moment_ref"] == "1-1"

    inject = conn.by_route("/inject")[0]
    context = json.dumps(inject["moment"]["context"], ensure_ascii=False)
    assert "<moss" in context, "the frame projection must ride the moment's context slot"
    assert inject["moment"]["moment_id"] == "1-1"

    # The observation is injected before the tool is answered, so the next step can read it.
    names = [path.rsplit("/", 1)[-1] for path, _ in conn.calls]
    assert names.index("inject") < names.index("tool-result")


@pytest.mark.asyncio
async def test_wait_next_closes_the_turn_without_a_record():
    conn = _FakeConnection()
    session = _session(conn)
    async with session:
        await conn.session.emit(_tool_call("moss_wait_next", {}))
        await _until(lambda: bool(conn.by_route("/tool-result")))

    result = conn.by_route("/tool-result")[0]
    assert result["cancel"] is True
    assert result["result"] == "yielded"
    assert conn.by_route("/inject") == [], "closing without a record carries no moment"


@pytest.mark.asyncio
async def test_archive_is_explicit_and_writable_grants_write():
    conn = _FakeConnection()
    session = _session(conn, writable=Path("/tmp"))
    async with session:
        await session.archive()

    assert conn.session.archived is True
    assert conn.by_route("/create")[0]["permission"] == "workspace-write"


@pytest.mark.asyncio
async def test_anchor_becomes_a_source_range():
    conn = _FakeConnection()
    session = _session(conn, anchor=DshSessionAnchor(session_id="01ABC", turn=7, seq=42))
    async with session:
        pass

    assert conn.by_route("/create")[0]["source"] == {
        "session_id": "01ABC",
        "start_turn": 0,
        "end_turn": 7,
        "end_seq": 42,
    }


@pytest.mark.asyncio
async def test_public_inject_queues_messages_without_the_moment_protocol():
    conn = _FakeConnection()
    session = _session(conn)
    async with session:
        await session.inject([Message.new(tag="inputs").with_content("hello")])

    inject = conn.by_route("/inject")[0]
    text = json.dumps(inject["moment"]["inputs"], ensure_ascii=False)
    assert "hello" in text
    assert inject["moment"]["moment_id"] == "1-1"


@pytest.mark.asyncio
async def test_compact_is_a_session_addressed_rpc():
    conn = _FakeConnection()
    session = _session(conn)
    async with session:
        result = await session.compact(cut_turn=3, notice="folded")

    assert result == {"replaced": 2}
    payload = conn.by_route("/emanation/compact")[0]
    assert payload["sessionId"] == "s-1"
    assert payload["cut_turn"] == 3
    assert payload["notice"] == "folded"


@pytest.mark.asyncio
async def test_cancel_cancels_the_current_turn():
    conn = _FakeConnection()
    session = _session(conn)
    async with session:
        await session.cancel()

    assert conn.session.cancelled == 1
