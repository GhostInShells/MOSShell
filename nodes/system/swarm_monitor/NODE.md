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

The page is announced as a **webview**, so the screen adopts it like any other window.

## The page (art direction)

Meant to be readable by someone who is not its author, within ten seconds: quiet when
nothing happens, and the eye follows the motion when something does.

- **Breathing is a function of state.** The hive glow breathes slowly; only an active agent
  gets a pulsing halo. An agent idle for 10s settles into a dim point until hovered.
  `prefers-reduced-motion` turns animation off.
- **Each visual variable encodes one thing.** Colour = phase (created / input / reasoning /
  running / tool_use / output / idle / closed; red is left for errors). Brightness = active.
  The thin arc on an agent's ring = how long it has been in its current phase (a full ring
  is 60s). Pulse direction = in (towards the hive) or out (away from it). Relative time
  appears in the status, feed and drawer.
- **Self-explanatory.** A one-line subtitle, an always-present but quiet legend (colour dot
  + word), human hover tooltips, and a drawer that explains what a hive / agent is. Empty
  state says what to do next.
- **Layout.** Orbital stage (hive = core, agents = satellites) on top of the same dark
  field; title + subtitle top-left; connection state and "last event" top-right; phase
  legend bottom-left; the 5 most recent events bottom-right (updates pause while hovered);
  a right-hand drawer.
- **Interaction.** Hover over a hive or agent for a tooltip. Click a hive → the drawer
  shows its identity, current counts, members, workspaces, presets, recent events and its
  GROUND.md. Click an agent (on the stage or in the hive's member list) → its detail. Esc
  or a click on the empty stage closes the drawer. The drawer is addressable:
  `#hive=<name>` / `#agent=<hive>/<agent>` opens it directly.
- **Event pulses.** A new event travels along the hive–agent edge (620ms ease-out), one
  at a time, at most 5 queued (older ones are dropped, never replayed).
- **Layout details.** Positions are computed in CSS pixels (the SVG viewBox follows the
  window), so labels stay 11–13px instead of scaling with the canvas.

## Data — snapshot + two on-demand reads

`GET /api/state` (and the `/ws` push) carries the same `SwarmSnapshot` as before: hives
with name/engine/version/address/agents/last_event_at, plus the event buffer. The drawer
additionally asks, lazily and read-only:

- `GET /api/hive?name=<hive>` — the hive's own `info` declaration as reported by the
  `agent_swarm` RPC service: `workspaces` (id / name / path / title) and `presets`
  (id / name / description / manual). Queried through the service operator; never through
  the gateway. `404` when the hive (or the endpoint) is not there.
- `GET /api/ground?path=<absolute path>` — the nearest `GROUND.md` at or above a directory
  inside the project home, rendered by `DefaultGroundSet`. This follows the same
  cognitive-field convention the terminal node uses: the drawer resolves a hive's first
  workspace path, else an agent's `cwd`, else the project home. There is no explicit
  `ground` field on `SwarmInfo` today — if one is added (e.g. on `Workspace` metadata),
  the hive drawer can prefer it over the workspace path.
  The response is `{path, root, found, text}`; `found: false` means no `GROUND.md` covers
  that position.

Both endpoints are best-effort: when unavailable (older node build, unknown hive) the
drawer simply omits that section.

`index.html` is read on each request, so editing the page takes effect on refresh without
restarting the node; `main.py` / `monitor_surface.py` changes need a restart.

`--port N` (or `MOSS_SWARM_MONITOR_PORT`) pins the HTTP port; the default is ephemeral.
Nothing here writes to the swarm: no open / send / cancel / retire.
