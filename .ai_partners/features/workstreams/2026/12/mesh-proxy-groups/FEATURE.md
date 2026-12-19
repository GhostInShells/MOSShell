---
title: Mesh Proxy Groups
status: in-progress
# priority: importance within the current stage (iteration cycle) — not development urgency
priority: P1
created: 2026-12-19
updated: 2026-12-19
depends: []
milestone:
description: >-
  In-memory proxy groups on the matrix mesh — named groups of node channel proxies, a channel
  exposing one group as its virtual children, and emanation shell meta refresh per turn / before
  observe.
---

# Mesh Proxy Groups

> Use `moss features set-status mesh-proxy-groups <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

Nodes are becoming self-explaining, interactive assets (video, article writing, game boards) that
should be handed to a resident assistant emanation rather than driven by the ego turn by turn. For
that an emanation needs to hold a set of node channel proxies: a **mesh proxy group** gives those
proxies a name, and a channel bound to that group exposes them as its children.

The emanation session's shell must also pick up group-membership changes. Today its metas refresh
only once at body open (`DshEmanationSession._Body.__aenter__`), unlike the ego shell which
refreshes before signing a moment (`DoloresRun._observe_metas`) and after actions
(`mindflow_in_shell`). This stream carries that fix.

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

- **Proxy group is a plain in-memory map**: `dict[group_name, set[channel_name]]`. `channel_name` is
  the branch name under `matrix.mesh` (the same key `virtual_children` uses). No disk persistence,
  no lifecycle coupling.
- **Four operations at the mesh/code layer**: create group, add proxy channel name(s), drop group,
  read group → `dict[channel_name, ChannelProxy]`. Reading resolves names against the current
  `mesh.channel_proxies()` — a proxy offline or rejected simply drops out of the read and returns
  when it is back.
- **Convention over configuration**: reading a missing group yields no proxies (not an error);
  creating the group after the channel / assistant that refers to it is fine.
- **A mesh proxy group channel**: resolves `Matrix` from the IoC (the shell's child container
  falls through to the parent), reads the named group, and exposes the proxies as its
  `virtual_children`.
- **Emanation refresh triggers**: call `shell.refresh_metas(timeout=5.0)` before observe output
  and per turn — the session already listens to session events (`turn/start`, `turn/end`), so
  hook it there.
- **Out of scope this round**: shell tree pruning; the `assistant` emanation kind itself.

## Exploration paths

<!-- Dead ends hit, pivots made, lessons learned. -->

## Methods

- `Container(parent=...)` (ghoshell_container): reads fall through to the parent, `set` stays in
  the child. `CTMLShell.__init__` already creates `Container(name=name, parent=parent_container)`,
  so a channel factory can fetch `Matrix` from IoC without polluting the global container.
- Ego-side precedent for refreshing before a moment: `DoloresRun._observe_metas()`.

## Implementation Notes

- Channel factories in one shell receive that shell's child container (`BaseChannelTree`
  bootstraps children with `self._container`); binding collisions can only happen within one
  shell, never across shells.
