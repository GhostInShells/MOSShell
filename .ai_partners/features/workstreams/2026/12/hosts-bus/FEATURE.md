---
title: Hosts Bus
status: in-progress
# priority: importance within the current stage (iteration cycle) — not development urgency
priority: P2
created: 2026-12-24
updated: 2026-12-24
depends: []
milestone:
description: >-
  A scope-less host-to-host bus inside one network — hosts of different scopes can
  list, send and subscribe to each other by project_id|host_name.
---

# Hosts Bus

> Use `moss features set-status hosts-bus <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

同一个 network 里，`network_scope` 默认兜底到 project_id，不同 project / scope 的
host 彼此不可见，但共享同一条 zenoh session。`MatrixNamespace.hosts_ns
= "MOSS/matrix/hosts"` 是不带 scope 的空地——hosts 总线落在这里，让同一 network 内
不同 scope 的 host 可以对话。

## Design Index

- 来源：D24 14:32 与 thirdgerb 的讨论（hosts 总线一段）。

## Key Decisions

- 形状：`core/blueprint/host.py` 新增 `NetworkHosts`（不碰现有 `IHost` / Host）。
  `NetworkHosts.discover().subscribe(protocol="jsonl")` 可直接从 python -c 使用。
- 复用同一份 `NetworkMetadata` 开 zenoh session（`create_zenoh_session_from_metadata`），
  不走 Matrix 运行时。
- key 空间（无 scope）：`MOSS/hosts/{project_id}/{host_name}/…`
  - presence：liveness token `.../alive`；`list()` 从 liveliness 拿在线 host。
  - inbox：`.../inbox`；`send(project_id, host_name, text, protocol="jsonl")` 投递，
    `subscribe()` 接收。
- CLI：`moss hosts list | send | subscribe`，CLI 只开 zenoh session，不起 Matrix。
- 地址写法：`project_id|host_name`。
- 待定：subscribe 默认只收自己 inbox 还是全网；是否提供 `--all`。

## Exploration paths

## Methods

## Implementation Notes

- Implemented in worktree `.playground/wt-hosts-bus` (branch `hosts-bus`, off dev@fdefab55),
  by emanation `work/hosts-bus-impl`; not committed yet.
- `HostTarget` (`project_id|host_name`), `HostsKeyspace` (keys `MOSS/hosts/{project_id}/{host_name}/alive`
  and `.../inbox`), `HostMessage` (jsonl fields `from/to/text/ts/protocol`; `text` protocol = raw line),
  `HostSubscription` (async iterator), `NetworkHosts`. `discover()` reuses `resolve_network` +
  `create_zenoh_session_from_metadata(is_host=False)`; never starts Matrix.
- `subscribe(protocol="jsonl", all=False)` — own inbox by default; `all=True` = all inboxes.
- `moss hosts list | send <project_id|host_name> <text> | subscribe [--all] [--protocol]`
  (`cli/hosts_cli.py`).
- Tests: `tests/ghoshell_moss/core/blueprint/test_hosts_bus.py` 14 passed (fake-session verbs,
  wire round-trip, addressing).
- Open: a running Host/matrix host does not auto-declare a bus liveness token yet (only processes
  using NetworkHosts / the CLI appear online). `hosts list` includes self (marked `(self)`).
