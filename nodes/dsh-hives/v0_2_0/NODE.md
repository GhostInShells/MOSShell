---
name: dsh_0_2_0_rc_2
description: dsh 0.2.0 hive — own a dsh process, hold its agent sessions, and expose them on the gateway as the agent_swarm RPC service
category: hive
singleton: true
exec:
  command: python
  args: main.py --port 23080
check:
  command: python
  args: check.py
---

A dsh hive. It runs its own dsh web process, shows that page as a window on the screen, and
holds **agents**: session carriers driven through the `Agents` / `AgentSession` blueprint.

## One directory = one hive

    .hive/.dsh/     the dsh home — profiles, sessions, storages

The whole `.hive/` is gitignored — sessions carry absolute paths, so none of it is portable.

## The channel

- `agents` — a **gated** child: the carrier collection, opened with `mount_child`
  (`open`, `watch`, `send`, `cancel`, `retire`, `state`).
- `ui` — a **gated** child: the page itself, driven through dsh's own client API.
- `status` / `web_url` / `workspaces` / `create_workspace` — the hive's own facts and places.

## The swarm RPC

When the node starts it registers its hive on the gateway as the fixed swarm service
`agent_swarm/<hive name>` (`info`, `list`, `get`, `events`, `open`, `watch`, `retire`,
`clear`, `send`, `cancel`, `configure`, `create_workspace`). A script can therefore drive
the hive without going through the channel — see `agents/blueprint/swarm.py` for the
protocol and `SwarmAgent` / `SwarmAgentClass` for the client-side handles.

## Running it

Started through the matrix node channel, on port 23080; pass `extra_args="--port N"` there to
move it. Launch arguments: `--home DIR`, `--profile NAME`, `--title NAME`. Install first —
see `INSTALL.md`.
