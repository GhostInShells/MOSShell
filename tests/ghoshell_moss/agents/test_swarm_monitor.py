"""SwarmMonitor — matrix-side discovery + event flow over a fake service operator."""

import json
from types import SimpleNamespace

import pytest

from ghoshell_moss.agents.blueprint.agent import AgentPhase, AgentSessionEvent
from ghoshell_moss.agents.blueprint.swarm import SWARM_EVENT_KEY, SwarmPublishedEvent
from ghoshell_moss.agents.blueprint.swarm_monitor import SwarmMonitor


class _FakeOperator:
    def __init__(self):
        self.meta = {
            "address": "node/dsh_hive/cell1",
            "kind": "rpc",
            "data": {"type": "agent_swarm", "name": "hive1"},
        }
        self.info = {"name": "hive1", "engine": "dsh", "version": "0.2.0"}
        self.roster = {"agents": [
            {"id": "s1", "name": "worker", "phase": "idle", "preset": "p", "cwd": "/tmp/ws"},
        ]}
        self.handlers = []

    async def get_all_services(self):
        return [self.meta]

    async def get(self, kind, key, params, *services):
        result = self.info if key == "info" else self.roster
        payload = json.dumps({"ok": True, "result": result}).encode()
        return [{"address": services[0]["address"], "key": key, "payload": payload, "timestamp": 0.0}]

    def sub(self, kind, key, handler):
        assert kind == "rpc"
        assert key == SWARM_EVENT_KEY
        self.handlers.append(handler)
        return SimpleNamespace(close=lambda: None)


async def _operator():
    return _op


@pytest.mark.asyncio
async def test_monitor_discovers_hive_and_roster():
    global _op
    _op = _FakeOperator()
    monitor = SwarmMonitor(lambda: _operator(), poll_interval=60.0)
    await monitor.start()
    try:
        snap = monitor.snapshot()
        assert [hive["name"] for hive in snap["hives"]] == ["hive1"]
        hive = snap["hives"][0]
        assert hive["engine"] == "dsh"
        assert hive["address"] == "node/dsh_hive/cell1"
        assert [agent["name"] for agent in hive["agents"]] == ["worker"]
        assert hive["agents"][0]["phase"] == "idle"
    finally:
        await monitor.stop()


@pytest.mark.asyncio
async def test_monitor_ingests_live_events_and_refreshes_roster():
    global _op
    _op = _FakeOperator()
    monitor = SwarmMonitor(lambda: _operator(), poll_interval=60.0)
    updates = []
    monitor.on_update(lambda: updates.append(True))
    await monitor.start()
    try:
        # A new agent appeared in the roster; a poll picks it up.
        _op.roster["agents"].append({"id": "s2", "name": "planner", "phase": "created"})
        await monitor.refresh()
        snap = monitor.snapshot()
        assert sorted(a["name"] for a in snap["hives"][0]["agents"]) == ["planner", "worker"]

        # An event published by the hive arrives through the sub handler.
        published = SwarmPublishedEvent(
            hive="hive1", seq=1,
            event=AgentSessionEvent(
                hive="hive1", engine="dsh@0.2.0", session_id="s2",
                session_name="planner", preset="p", event_name="turn_end",
                description="an answer", phase=AgentPhase.output, payload={"text": "an answer"},
            ),
        )
        assert _op.handlers, "monitor must subscribe on start"
        await _op.handlers[0]({"payload": published.model_dump_json().encode()})

        snap = monitor.snapshot()
        planner = next(a for a in snap["hives"][0]["agents"] if a["name"] == "planner")
        assert planner["phase"] == "output"
        assert planner["last_event"] == "an answer"
        assert planner["last_event_at"] is not None
        assert snap["events"][-1]["agent"] == "planner"
        assert snap["events"][-1]["description"] == "an answer"
        assert updates
    finally:
        await monitor.stop()


@pytest.mark.asyncio
async def test_monitor_drops_a_hive_that_went_away():
    global _op
    _op = _FakeOperator()
    monitor = SwarmMonitor(lambda: _operator(), poll_interval=60.0)
    await monitor.start()
    try:
        assert monitor.snapshot()["hives"]
        _op.meta = None
        # make get_all_services return nothing: replace the method via a wrapper operator
        class _Empty(_FakeOperator):
            async def get_all_services(self):
                return []

        _op = _Empty()
        await monitor.refresh()
        assert monitor.snapshot()["hives"] == []
    finally:
        await monitor.stop()
