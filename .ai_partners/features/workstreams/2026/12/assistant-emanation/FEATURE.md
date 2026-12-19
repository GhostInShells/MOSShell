---
title: Assistant Emanation
status: in-progress
priority: P1
created: 2026-12-19
updated: 2026-12-19
depends: [mesh-proxy-groups]
milestone:
description: >-
  A resident emanation kind — the ego's assistant: it stays on dsh without running turns,
  holds a mesh proxy group's node channels as its children, and is the only place the
  proxy-group verbs live.
---

# Assistant Emanation

> Use `moss features set-status assistant-emanation <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

Nodes are becoming self-explaining, interactive assets that should be handed to a resident
assistant emanation instead of being driven by the ego turn by turn. An assistant is the ego's
assistant (not the human's) yet visible to the human: a long-lived emanation that stays parked
on dsh, holds some mesh node channels as children, and talks to the human through them.

It builds on the landed mesh-proxy-groups workstream (CellNetwork in-memory proxy groups +
`build_mesh_proxy_group_channel` + emanation meta refresh triggers). thirdgerb's direction is
that the proxy-group operations are NOT exposed on `matrix.mesh` and NOT a CAP — the whole
thing is hidden inside the assistant mechanism: you create an assistant, and the group it
owns is an internal detail.

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

- **Kind shape**: `AssistantEmanation(EmanationMeta)` + `AssistantModule(AbsEmanationModule)` +
  `AssistantLoop(EmanationLoop)` — a normal emanation kind so `instances` / `stop` / `send` /
  named notice come for free.
- **Resident**: no TTL — a parked assistant waits for messages without expiring; no
  auto-archive. `stop` or module close is the only ending (archive the session there).
- **Identity**: memento owner `assistant`, branch = instance name; the branch dir holds an
  `AGENTS.md` prompt (may be empty). `title` and `description` are required and human-readable;
  the dsh session title must be the given title (not the auto `Δ kind/name`).
- **Group binding hidden inside the kind**: the group name is derived from the assistant name
  (`assistant/<name>`). No new verbs on `matrix.mesh`; no CAP. The kind's own channel carries
  the verbs: `create(name, title, description, nodes="", prompt="", workspace="")` (creates
  the group, adds the named proxies), `attach(name, nodes="")` / `detach(name, nodes="")`
  (edit membership later).
- **Node names**: `channel_proxies(group)` currently matches `proxy.name()` (observed
  `node_file_editor_apuz7r`) while the mesh branch alias is the short name (`file_editor`)
  — that is what the ego knows from the mesh notice. The kind maps the alias to the proxy
  name (via the matrix's spawned-node alias map) so `nodes="file_editor"` works; note this
  mismatch as a follow-up for `CellNetwork.channel_proxies`.
- **The assistant's channel**: a body channel built by `build_mesh_proxy_group_channel(group)`
  so the group's node proxies are its virtual children; membership changes show up on the
  next meta refresh (already triggered before observe + per turn). On each wake, if membership
  changed, inject one message naming add/remove (no mesh push).
- **What the ego reads**: `facade(name)` (the loop's live shell facade) and
  `turns(name, offset, limit)` (session records in reverse turn order, if cheap); commit
  titles reported through a messagebox room.
- **Out of scope this round**: flipping `replace` default, restart re-hydration (kinds are
  process-scoped; re-create with the same name resumes the branch).

## Exploration paths

## Methods

- `new_mesh_proxy_group_channel(group, matrix)` — `src/ghoshell_moss/channels/matrix_channel.py`
- `CellNetwork.channel_proxies(group)` — `src/ghoshell_moss/core/blueprint/cell.py`
- `AbsEmanationModule` — `src/ghoshell_moss/ghosts/dolores/emanation/module.py`
- `WorkModule` / `WorkLoop` — the closest kind for the park / commit / room patterns
  (`src/ghoshell_moss/ghosts/dolores/emanation/kinds/work.py`)
- `EmanationLoop._park` and TTL — `src/ghoshell_moss/ghosts/dolores/emanation/blueprint.py`

## Implementation Notes
