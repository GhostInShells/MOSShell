"""SwarmMonitor — a matrix-side, read-only view of every live hive and its agents.

The monitor speaks only the **matrix** protocol (``ServiceOperator``): it never touches
the gateway. Two observations cover the landscape:

- **discovery / roster** — ``get_all_services()`` finds every ``agent_swarm`` service
  (rpc declarations whose ``type`` is ``agent_swarm``); an ``info`` and a ``list`` query
  to each give the hive's identity and its active agents. A slow reconcile loop repeats
  this so new hives / agents appear and gone ones disappear.
- **flow** — every hive publishes each ``AgentSessionEvent`` on the fixed
  ``SWARM_EVENT_KEY`` pub stream (see ``SwarmServer._record_event``); one wildcard
  ``sub`` on the ``rpc`` kind receives the control / return flow of every hive.

A monitor is a pure observer: it never opens, sends, cancels or retires anything.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from typing import Any, Callable

from pydantic import BaseModel, Field

from ghoshell_moss.agents.blueprint.agent import AgentSessionEvent, AgentState
from ghoshell_moss.agents.blueprint.swarm import (
    SWARM_EVENT_KEY,
    SWARM_SERVICE_TYPE,
    SwarmInfo,
    SwarmPublishedEvent,
    SwarmRoster,
)
from ghoshell_moss.core.blueprint.service import Sample, ServiceMeta, ServiceOperator
from ghoshell_moss.gateway.rpc import RPC_KIND, RpcDeclaration

__all__ = [
    "SwarmAgentView",
    "SwarmHiveView",
    "SwarmSnapshot",
    "SwarmMonitor",
]


class SwarmAgentView(BaseModel):
    """One agent as the monitor sees it."""

    name: str
    id: str = ""
    phase: str = "created"
    preset: str = ""
    cwd: str = ""
    last_event: str = ""
    last_event_at: float | None = None


class SwarmHiveView(BaseModel):
    """One hive: its identity, its agents, when it last spoke."""

    name: str
    engine: str = ""
    version: str = ""
    address: str = ""
    agents: list[SwarmAgentView] = Field(default_factory=list)
    last_event_at: float | None = None


class SwarmSnapshot(BaseModel):
    """What a human (or a page) sees at one moment."""

    hives: list[SwarmHiveView] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    updated_at: float = 0.0


class SwarmMonitor:
    """Observes every live swarm hive through the matrix service operator."""

    def __init__(
            self,
            operator_factory: Callable[[], Any],
            *,
            poll_interval: float = 3.0,
            event_buffer: int = 200,
            logger: logging.Logger | None = None,
    ):
        self._operator_factory = operator_factory
        self._poll_interval = poll_interval
        self._events: deque[dict[str, Any]] = deque(maxlen=event_buffer)
        self._hives: dict[str, SwarmHiveView] = {}
        self._listeners: list[Callable[[], None]] = []
        self._sub_handle = None
        self._task: asyncio.Task | None = None
        self._started = False
        self._closed = False
        self._logger = logger or logging.getLogger("moss.swarm.monitor")

    # -- lifecycle ---------------------------------------------------------

    async def __aenter__(self) -> "SwarmMonitor":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.stop()

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        operator = await self._operator_factory()
        self._sub_handle = operator.sub(RPC_KIND, SWARM_EVENT_KEY, self._on_sample)
        await self.refresh()
        self._task = asyncio.create_task(self._reconcile_loop(), name="swarm-monitor-reconcile")

    async def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._started = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._sub_handle is not None:
            try:
                self._sub_handle.close()
            except Exception:  # noqa: BLE001
                self._logger.warning("swarm monitor: close subscription failed", exc_info=True)
            self._sub_handle = None

    # -- observation -------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """The current landscape, JSON-ready."""
        model = SwarmSnapshot(
            hives=sorted(self._hives.values(), key=lambda hive: hive.name),
            events=list(self._events),
            updated_at=time.time(),
        )
        return model.model_dump(mode="json")

    def on_update(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Call ``callback`` whenever the snapshot changed; returns the disposer."""
        self._listeners.append(callback)

        def _dispose() -> None:
            if callback in self._listeners:
                self._listeners.remove(callback)

        return _dispose

    def _notify(self) -> None:
        for callback in list(self._listeners):
            try:
                callback()
            except Exception:  # noqa: BLE001 — one listener must not break the others
                self._logger.warning("swarm monitor: listener failed", exc_info=True)

    # -- reconcile loop ----------------------------------------------------

    async def _reconcile_loop(self) -> None:
        while not self._closed:
            try:
                await asyncio.sleep(self._poll_interval)
                if self._closed:
                    return
                await self.refresh()
            except asyncio.CancelledError:
                return
            except Exception:  # noqa: BLE001 — observation keeps going
                self._logger.warning("swarm monitor: reconcile failed", exc_info=True)

    async def refresh(self) -> None:
        """Re-discover the live hives and pull each one's current roster."""
        operator = await self._operator_factory()
        metas = await operator.get_all_services()
        swarm_metas: dict[str, ServiceMeta] = {}
        for meta in metas:
            if meta.get("kind") != RPC_KIND:
                continue
            try:
                declaration = RpcDeclaration.model_validate(meta.get("data") or {})
            except Exception:  # noqa: BLE001
                continue
            if declaration.type != SWARM_SERVICE_TYPE:
                continue
            swarm_metas[declaration.name] = meta

        for name in list(self._hives):
            if name not in swarm_metas:
                self._hives.pop(name, None)

        changed = False
        for name, meta in swarm_metas.items():
            hive = self._hives.get(name)
            if hive is None:
                hive = SwarmHiveView(name=name, address=meta.get("address", ""))
                self._hives[name] = hive
                changed = True
            snapshot = await self._query_hive(operator, meta, name)
            if snapshot is not None and self._apply_roster(hive, snapshot):
                changed = True
        if changed:
            self._notify()

    async def _query_hive(
            self, operator: ServiceOperator, meta: ServiceMeta, name: str,
    ) -> SwarmRoster | None:
        info = await self._call(operator, meta, "info")
        roster = await self._call(operator, meta, "list")
        if info is None or roster is None:
            return None
        hive = self._hives.get(name)
        if hive is not None:
            parsed = SwarmInfo.model_validate(info)
            hive.engine = parsed.engine
            hive.version = parsed.version
        try:
            return SwarmRoster.model_validate(roster)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    async def _call(
            operator: ServiceOperator, meta: ServiceMeta, method: str,
    ) -> Any | None:
        try:
            replies = await operator.get(RPC_KIND, method, b"{}", meta)
        except Exception:  # noqa: BLE001 — one dead hive must not stop the scan
            return None
        if not replies:
            return None
        try:
            envelope = json.loads(replies[0]["payload"])
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(envelope, dict) or not envelope.get("ok"):
            return None
        return envelope.get("result")

    @staticmethod
    def _apply_roster(hive: SwarmHiveView, roster: SwarmRoster) -> bool:
        """Merge a fresh roster into the hive view, preserving live-event stamps."""
        before = [(a.name, a.id, a.phase) for a in hive.agents]
        previous = {agent.name: agent for agent in hive.agents}
        agents: list[SwarmAgentView] = []
        for state in roster.agents:
            old = previous.get(state.name)
            agents.append(SwarmAgentView(
                name=state.name,
                id=state.id,
                phase=state.phase.value,
                preset=state.preset,
                cwd=state.cwd,
                last_event=old.last_event if old is not None else "",
                last_event_at=old.last_event_at if old is not None else None,
            ))
        hive.agents = agents
        after = [(a.name, a.id, a.phase) for a in hive.agents]
        return before != after

    # -- event flow --------------------------------------------------------

    async def _on_sample(self, sample: Sample) -> None:
        try:
            published = SwarmPublishedEvent.model_validate_json(sample["payload"])
        except Exception:  # noqa: BLE001 — an unreadable sample is skipped
            return
        self._ingest(published)

    def _ingest(self, published: SwarmPublishedEvent) -> None:
        event: AgentSessionEvent = published.event
        now = time.time()
        hive = self._hives.get(published.hive)
        if hive is None:
            hive = SwarmHiveView(name=published.hive)
            self._hives[published.hive] = hive
        hive.last_event_at = now
        agent = next((a for a in hive.agents if a.name == event.session_name), None)
        if agent is None:
            agent = SwarmAgentView(name=event.session_name)
            hive.agents.append(agent)
        if event.session_id:
            agent.id = event.session_id
        agent.phase = event.phase.value
        agent.last_event = event.description or event.event_name
        agent.last_event_at = now
        self._events.append({
            "hive": published.hive,
            "seq": published.seq,
            "agent": event.session_name,
            "phase": event.phase.value,
            "event_name": event.event_name,
            "description": event.description,
            "payload": event.payload,
            "at": now,
        })
        self._notify()
