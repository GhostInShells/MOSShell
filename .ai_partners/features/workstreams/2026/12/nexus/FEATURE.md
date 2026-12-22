---
title: Nexus
status: in-progress
priority: P1
created: 2026-12-22
updated: 2026-12-22
depends: []
milestone:
description: >-
  Nexus — a local, scope-isolated MOSS runtime served over HTTP: its own temp network scope,
  a CTML shell whose main channel is matrix (mesh + nodes), and a name in the workspace registry.
---

# Nexus

> Use `moss features set-status nexus <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

During the D22 marathon (30–50 app-level features in one day), many emanations need to spawn and
debug their own nodes in parallel. The ghost's own `matrix.mesh` / `matrix.nodes` is a single
control plane in the main network scope: everything everyone spawns lands in the same mesh.
A nexus is a **local MOSS runtime with its own temp scope** (never mixed into the main net)
that you drive from outside over a small HTTP API, addressed by name through the workspace
registry.

Motivation (thirdgerb, 2026-12-22):
- scope is about **not mixing** communication, not access control (native isolation needs
  rewriting the transport layer); a temp scope per nexus keeps its nodes/mesh completely apart
  from the main net;
- an agent in bash can `moss nexus send <name> '<ctml>'` and `moss nexus observe <name>` —
  cheap communication (loopback HTTP, not zenoh), and a nexus is a singleton by name;
- later: `moss nexus connect [name] --protocol=xxxx --` to build arbitrary networking on top.

## Design Index

- Key design documents: `design/` (none yet — decisions live here)
- Key discussion records: `discuss/` (none yet)

## Key Decisions

- **Nexus = a node-role cell, `category='nexus'`** (`Matrix.new(name, category='nexus', persist=True)`),
  NOT a host cell: the host is a per-workspace singleton (`build_host_cell`), so a host-role
  nexus would collide with the running host.
- **Scope is generated per nexus**: `<name>-<uid6>` from `short_uid()`; `moss nexus serve <name> --scope X`
  can pin one. It is never mixed into the main net; the nexus's `matrix.nodes:run` children inherit
  the nexus's `MOSS_NETWORK_SCOPE` (via `seal()`'s env dump) and stay in that scope.
- **HTTP over loopback (stdlib `asyncio.start_server`, no extra deps)** on `127.0.0.1:0`.
  Routes: `POST /ctml?until=compiled|stopped|observed` (body = one CTML unit; the HTTP request
  boundary IS the CTML delimiter), `POST /observe` (long-poll for the next observation frame;
  aborts when the client disconnects), `POST /interrupt`, `GET /facade?path=` (empty = channel
  path + description outline; a path = that channel and its dotted subtree's full facade),
  `POST /shutdown`.
- **Registry**: `<workspace>/runtime/cache/nexus/<name>.json` — `{name, url, pid, scope, cell,
  token_required}`; written after the server listens and removed on exit. A stale entry (dead
  pid) is ignored on read. `moss nexus list` lists them.
- **Single writer**: one in-flight `/ctml` at a time → 409 Conflict for a concurrent call;
  `/observe` allows only one waiter → 409; `/interrupt` is allowed at any time (it exists to
  stop a running call). Timeouts are the caller's (bash/curl); a disconnected `/observe`
  waiter goes away with its connection.
- **Token is optional and short**: `serve --token <tok>` requires `--token` / `X-Nexus-Token`
  on every request (403 otherwise); the token is printed as serve's first stdout line
  (convention). No token by default — the nexus is on loopback and temp-scoped anyway.
- **No mindflow inside**: there is no consumer for signals. The shell is a CTMLShell whose main
  channel is system primitives + `matrix` (nodes + mesh), bound to a `ShellTrajectory` for
  observation and facade rendering.
- **Three waits**: `compiled` = `interpreter.wait_compiled(throw=True)`; `stopped` =
  `wait_compiled` + `interpreter.wait_stopped()` (all managing tasks done); `observed` =
  `wait_compiled` + `wait_tasks(to_be_observed=True, clear_undone=False)` (every
  `always_observe` command done). `moss nexus send` defaults to `stopped`.
- **Metas refresh discipline**: `shell.refresh_metas(timeout=5.0)` before every CTML call and
  before every observe/facade read (same step the ghost takes), so the facade the CTML compiles
  against is the live world.
- **Node discovery roots**: `moss nexus serve <name> --nodes-path <dir>` (repeatable) or
  `MOSS_NEXUS_NODES_ROOTS` (pathsep-separated); empty = project defaults. Wired by passing
  `roots=` to `new_matrix_channel` → `new_nodes_channel`.
- **CLI**: `moss nexus serve | send | observe | interrupt | facade | exit | list`.

## Exploration paths

- Considered and deferred: nexus as a ghost channel with a streaming `nexus_send(name, ctml__)`
  — the gain is small because it occupies the main CTML path; bash/CLI jobs are enough for now.
- Considered and rejected: bearer token (too long); the nexus cell's 6-char uid is the natural
  short token, but an explicit `--token` is simpler.
- Considered and deferred: `--profile=tui|log|stdin|mcp`, `moss nexus mcp|node` (closing a node
  in a nexus scope), `moss nexus connect [name] --protocol=xxxx --`, and running the
  shell-bypass workstream (draft) via CLI jobs.
- Considered and rejected: streaming CTML/articulator machinery — without a mindflow, one HTTP
  request = one interpreter unit is enough.

## Methods

- `NexusServer` is an async context manager: `Matrix.new` → `new_shell_main_channel` +
  `inject_system_primitives` + `new_matrix_channel(roots=...)` → `new_ctml_shell(parent_container=
  matrix.container)` → enter matrix, shell, `MShellTrajectory` → `asyncio.start_server`.
  Order matters: matrix must be entered before the shell boots its channels (mesh needs
  `matrix.network()`); the shell must be running before `MShellTrajectory`.
- Message projection to plain text reuses `Text.from_content` over `message.as_contents(
  with_meta=True, join_text=True)` (same as `moss_as_mcp`'s adapter).
- `moss nexus serve` maps `SIGTERM` to KeyboardInterrupt (like `moss-shell mcp`) so the
  registry entry is removed by `finally`.

## Implementation Notes

- Files: `src/ghoshell_moss/nexus/{__init__,registry,server}.py`, `src/ghoshell_moss/cli/nexus_cli.py`,
  registered in `cli/main.py` under the matrix-dependent group; tests at
  `tests/ghoshell_moss/nexus/test_registry.py`.
- Live verified (2026-12-22): `moss nexus serve nxtest` → cell `node/nxtest/m1r6z6` in scope
  `nxtest-tpw1oe`; `send '<matrix.nodes:list/>'` returned the nodes list; `facade` returned the
  outline and the `matrix` subtree facade; `observe` waited for a 2s `sleep` task-done event;
  `--nodes-path nodes/system` restricted discovery to 2 nodes; `--token` 403→ok; `exit` removed
  the registry; zenoh liveliness showed the nexus cell only in its own scope.

## Design rework (2026-12-22 晚, thirdgerb)

**The HTTP+text bearing is fundamentally wrong.** A bash command returns a string: it cannot
carry real message bodies. Images and other rich content are lost — the ghost either sees
nothing or sees JSON. The whole "nexus over HTTP, CTML in / text out" shape is wrong from the
root, not a detail to patch.

Candidates discussed:

1. Return **jsonl of the moss message protocol**, plus a main-channel-level `read message`
   (file or bash) bridge — high comprehension cost.
2. `moss nexus serve` **is itself an MCP** (a lightweight moss-shell with simplified features);
   its CTML json schema is a *string*, not an object, still going through the MCP bridge:
   `moss mcp connect <name> -- moss nexus serve [name]` — ugly.
3. Preferred direction: nexus **is itself an MCP** (so other projects can call it), and at the
   same time starts a matrix and connects to the parent process's matrix. The actually-running
   nexus process is an internal subprocess started over a **stdin protocol** (its scope is
   changed); it accepts stdin jsonl ops, the CLI process is the bridge, giving a three-way
   connection: MCP ↔ the spawning matrix mesh ↔ its own matrix mesh.

**Mindflow cannot be dropped** in this shape: run a mindflow via the nexus matrix's
`matrix.create_task`; register nuclei from the mode; loop pulling attention, `await ready`;
when pulled, put the impulse into `dict[source, list[impulse]]`; then a `nuclei` channel in the
nexus itself: named notices show per-nucleus impulse counts, and `nuclei.read(source, limit)`
pulls the messages.

Also noted: `wait_node_channel` default timeout is 3s (not 30s).

### Settled shape (after the 2-32 / 2-33 discussion)

Corrections to the first draft above:

- **`moss nexus serve` is the MCP server AND the nexus runtime — no child process.** The process
  holding `Matrix` + `MOSShell` + `Mindflow` is the nexus; its MCP stdio is the external face.
- **The ghost env is inherited**: `moss nexus ...` run inside a ghost/emanation process inherits
  the key env vars — ghost name = parent's ghost name (`--ghost` to override); the messagebox is
  bound to the ghost name, so the nexus shares the same box (same sqlite file, same account space).
- **`moss nexus send|observe` return path**: `--room` explicit → results land in the messagebox
  room; without `--room` → results come back as jsonl on the CLI stream.
- **How do send|observe reach the MCP-served nexus?** A **UDS** (e.g. under
  `.moss/runtime/cache/nexus/<name>.sock`): the MCP connection and the UDS connection share one
  action lock — only one action at a time; busy → fast-fail "busy". `ctml` still blocks until
  observed.
- **`moss nexus` is a CLI mosshell** (like `moss-shell mcp`): both loops exist — mindflow and
  MOSShell. The "no shell / no trajectory" remark from the earlier channel-proxy draft applied to
  that shape (where the top shell owns the trajectory); here the nexus owns its own shell.
- **NexusRuntime** inherits `MindflowInShell`, turning attention consumption into a
  **wait-next-moment** action. Its runtime (like `MossAsMcp`) exposes **three functions**:
  `ctml`, `observe`, `wait_next_moment` — called both by the MCP protocol and by the UDS protocol;
  a lock inside the three functions does the fast-fail on concurrent calls.
- nuclei / attention channel: still likely needed (per-nucleus counts as a named notice +
  pull read); a command may set an attention auto-close time `k` (natural timeout of an
  attention), helpful for tests.
- Rich message bodies (if a result does go through the messagebox): use `message_type` as the
  serialization convention (`body: TEXT`, empty `message_type` = text) — no schema break, no
  wiping history; and the messagebox channel's `read` must be able to return `Observe` messages
  for rich content to actually reach the ghost.

### Implemented (2026-12-22 night) — the simplified shape

Further simplification agreed in the 2-35..2-39 messages and landed in code:

- **No MCP, no observe/facade, no wait_next_moment.** CLI surface:
  `moss nexus serve <name> <room>` · `moss nexus interpret <name> [ctml]` (CTML from stdin when
  omitted or `-`, `--interrupt`) · `exit` · `list` · `mcp` · `node`.
- **Two processes**: the `serve` CLI process is `NexusBridge` — parent-scope matrix (for that
  scope's `TopicService`) + child supervision + registry entry + **topic relay**: the runtime's
  messages are announced on stdout as jsonl events and the bridge republishes the
  `MessageTopic` on the parent scope's `messagebox/{namespace}` topic (the runtime's own topic
  bus is in its own scope and cannot wake the parent's messagebox). The runtime is
  `ghoshell_moss.nexus.child` (subprocess), scope derived `<parent_scope>--<name>`.
- **Control port**: loopback TCP (`127.0.0.1:<ephemeral>`, port in the registry), one json line
  per request (`interpret` → accepted/rejected). Not UDS: one portable transport (Windows too),
  no 104-byte path limit; token optional.
- **`interpret` is async**: accepted immediately; units queue and run serially in
  `NexusRuntime`; each result is posted as a `moss/message-jsonl` message (jsonl of moss
  `Message`s — rich content preserved) tagged `ctml`; errors are text tagged `ctml,error`.
- **Mindflow**: `NexusRuntime` builds a default mindflow, registers the project-manifest nuclei
  (mode-level nuclei not yet wired), consumes `mindflow.thinking_loop()`; each attention is
  posted as a `moss/message-jsonl` message tagged `moment` (inputs + percepts).
- **Room is required** at serve; bare account address resolves to its inbox (`ghost/moss` →
  `ghost/moss:inbox`); the nexus posts as account `nexus/<name>`.
- `messagebox.wait(room="", timeout=10)` landed on the ABC + SqliteMessageBox + channel
  (callback = ThreadSafeEvent; does not advance the cursor; empty room = own inbox).
- Known open: messagebox channel `read` still renders body as text (does not decode
  `moss/message-jsonl` into rich content); `--room` per-call override not implemented (room
  fixed at serve); mode-level nuclei not registered; `serve` currently takes no `--account`.
