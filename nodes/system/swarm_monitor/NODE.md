---
name: 'swarm_monitor'
description: 'Swarm monitor — a read-only web view of every live swarm hive and its agents: discovery and the event flow come through the matrix service operator, rendered in the star-field swarm view'
category: system
singleton: true
exec:
  command: python
  args: main.py
---

A read-only observation node for agent swarms. It hosts `SwarmMonitor` on its own matrix
cell and serves one page:

- **discovery / roster** — `SwarmMonitor` finds every live `agent_swarm` RPC service with
  the service operator (`get_all_services` + the `info` / `list` queries) and polls slowly.
- **flow** — every hive publishes each `AgentSessionEvent` on the fixed pub key `event`;
  the monitor subscribes once (`kind=rpc`, wildcard) and ingests the control / return flow
  of every hive.

The page is announced as a **webview**, so the screen adopts it like any other window. It
renders the 群星 (star-field) view: the swarm core → hives → agents, with each event as a
single travelling pulse along the edge; hover a hive or agent for its detail; the bottom
band is the recent-facts ticker.

`--port N` (or `MOSS_SWARM_MONITOR_PORT`) pins the HTTP port; the default is ephemeral.
Nothing here writes to the swarm: no open / send / cancel / retire.
