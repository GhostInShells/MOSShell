---
title: MessageBox — address-addressed rooms with per-account views
status: in-progress
priority: P1
created: 2026-12-10
updated: 2026-12-12
depends: []
milestone:
description: >-
  A message plane for the ghost's world: an address is the identity, a room is
  `owner:name`, every account holds a view (roles, cursor, unread) per room,
  messages are stored once and broadcast with an optional audience tag, and the
  owner sees all.
---

# MessageBox — address-addressed rooms with per-account views

This workstream replaces `mindflow-inbox`. The old inbox was one ghost's pull
nucleus; the new shape is a message plane below every consumer — the ghost, an
agent-class session, a node, an emanation — with one store, one address space,
and one read model per account.

The design went through several rounds on 2026-12-12:

1. a contract-level mailbox (the D10 shape, now superseded);
2. uid + thread + role, with per-view projections;
3. a full room-chat architecture with workspace and policy;
4. the minimal shape below: address = identity, room = `owner:name`,
   view = read model, message = broadcast + audience tag.

The earlier rounds are kept in git history and in the scratch notes under
`.playground/messagebox-design/` (not committed). The decisions below are the
durable record.

## Motivation

Various parts of the system need to hand something to another part: an
emanation finishing, a node reporting, an agent receiving a task, a human
leaving a note. Today each of those either invents its own nucleus or lands in
a moment's input and dies with it.

The missing capability, stated as a shape:

- **an address** — a receiver identity that survives being away;
- **a store** — arrival is a write; the message exists before anyone reads it;
- **a broadcast** — whoever is listening perceives the arrival without polling;
- **a pull** — whoever was away catches up by cursor.

The plane is shared so that a message posted by a node is readable by the ego;
a task posted by the ego is readable by an emanation; a werewolf event posted by
the stage is readable by any view in its room.

## Design Index

- [design/messagebox-contract.md](design/messagebox-contract.md) — the D10
  contract draft; superseded by D12–D21 below, kept for history.
- `.playground/messagebox-design/` — working notes P0–P16 (scratch, not
  committed): industry survey, uid/thread/role round, room-chat round, and the
  minimal round.

## Key Decisions

### D10 (superseded)

D1–D11 recorded the first contract: `kind/namespace/name` addresses, a group
message plane, a receiver cursor, a push hint + pull body, sqlite storage, and
a project provider. D12–D21 replace that surface; the sqlite disciplines (WAL,
multi-writer, idempotent append) are kept.

### v5 (current)

| # | Decision | By | What it rules out |
|---|---|---|---|
| D12 | **Address is identity.** A non-empty, `/`-separated string; unique per store; immutable after creation; archived addresses are reserved. `:` is reserved for the room separator and is not allowed inside an address. Conventions (`ghost/moss`, `emanation/kind/name`, `agent/kind/session_id`) are recommended, not enforced. | 他 + 我 | a separate uid registry; rename; derived-from-path names |
| D13 | **Room is `owner_address:room_name`.** The owner is the prefix; the room name is a slug and immutable. A DM is a two-view room whose owner is the initiator. | 他 | workspace objects; rooms without an owner; per-room policies |
| D14 | **A view is the membership and the read model.** `(account, room) → roles, can_send, cursor, total, unread, notice_level`; `notice_level` is the old tier 1/2/3 as `state` / `hint` / `silent`. Having a view is what "being in the room" means. | 他 + 我 | a separate membership table on the read path; per-room fan-out copies |
| D15 | **Messages are stored once per room, broadcast with a global seq.** Envelope: `seq / room / sender / audience / body / tags / message_type / created_at`. No `to`; a directed message is a DM room. | 他 | per-receiver message rows; a mandatory `to` field |
| D16 | **Visibility is role tags.** Empty `audience` = every view in the room; non-empty = views whose `roles` intersect `audience`; the room owner always sees all. | 他 | policy tables; ACL evaluation on every read |
| D17 | **Broadcast + per-account filter.** Every message is published on the store's topic; each account filters by its own view list. This is a soft boundary, not encryption. | 他 | hard multi-tenant isolation in v1 |
| D18 | **Cursor / total / unread are incremental view fields.** No joins and no `COUNT(*)` on the read path. On startup, views are loaded from the views table and replayed from their cursors. | 我 | counting by scanning the message log per render |
| D19 | **Roles are just tags; owner assigns them.** No role definitions, permission bits, or policy inheritance. `can_send` is the only write permission; `invite` / `manage` belong to the owner. | 他 | a full RBAC layer in v1 |
| D20 | **One store per ghost.** `<ghost_home>/runtime/messagebox.db` when a ghost exists; `<workspace>/runtime/messagebox.db` otherwise. sqlite WAL, `busy_timeout`, `synchronous=NORMAL`. | 他 | a store per room; a store per project |
| D21 | **The D10 contract surface is replaced, not extended.** The new surface lives in the blueprint layer; the sqlite implementation stays in the project layer. Old tests are rewritten to the view/room semantics. | 我 | keeping two message planes |

## Methods

### Schema

```sql
CREATE TABLE accounts (
  address TEXT PRIMARY KEY,
  description TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  archived_at REAL
);

CREATE TABLE rooms (
  address TEXT PRIMARY KEY,          -- owner:name
  owner TEXT NOT NULL,               -- owner address
  created_at REAL NOT NULL,
  archived_at REAL
);

CREATE TABLE views (
  account TEXT NOT NULL,
  room TEXT NOT NULL,
  roles TEXT NOT NULL DEFAULT '[]',
  can_send INTEGER NOT NULL DEFAULT 1,
  cursor INTEGER NOT NULL DEFAULT 0,
  total INTEGER NOT NULL DEFAULT 0,
  unread INTEGER NOT NULL DEFAULT 0,
  notice_level TEXT NOT NULL DEFAULT 'hint',
  PRIMARY KEY (account, room)
);

CREATE TABLE messages (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  room TEXT NOT NULL,
  sender TEXT NOT NULL,
  audience TEXT NOT NULL DEFAULT '[]',
  body TEXT NOT NULL DEFAULT '',
  tags TEXT NOT NULL DEFAULT '[]',
  message_type TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL
);
CREATE INDEX idx_messages_room_seq ON messages(room, seq);
```

### Read path

- On delivery: look up `views[account]`; if `view.room == message.room` and
  (`audience` is empty or `view.roles ∩ audience` is non-empty, or the account
  is the room owner), the message is visible; `total++`, `unread++` if
  `seq > cursor`.
- On read: `SELECT * FROM messages WHERE room = ? AND seq > view.cursor ORDER BY
  seq LIMIT ?`; then `view.cursor = last_seq`, `view.unread = 0`.
- On startup: load views for the account; replay each room from its cursor and
  rebuild `total` / `unread`.

### Accounts and rooms

- `bus.account(address)` resolves an account; `bus.account()` returns the default
  ghost account from the environment. Creation is explicit or get-or-create,
  depending on the final call shape.
- `account.room(name)` resolves/creates `account:name`.
- `room.add(account, roles=[...])` writes a view and emits `member_added`; the
  account's runtime installs the view.
- `room.remove(account)` archives the view; the message log stays.
- `room.send(body, audience=[...])` requires `can_send`; owner bypasses the
  audience filter for reads.

## Acceptance

1. Address parsing rejects empty segments, `:` and malformed values; the store
   enforces uniqueness and immutability.
2. Room addresses parse as `owner:name`; the owner is the prefix; the name is a
   slug; a DM is a two-view room with the initiator as owner.
3. `account()` resolves the default ghost; an explicit address resolves or
   creates an account with a unique address.
4. `room.add` writes one view; `room.remove` archives it; roles are stored as
   tags; `can_send` defaults to true.
5. A message with empty `audience` is visible to every view; a message with
   `audience=["seat-3"]` is visible only to views holding `seat-3` and to the
   owner.
6. The broadcast reaches every account runtime; an offline account catches up by
   cursor without reading messages it cannot see.
7. `total` / `unread` are updated incrementally on delivery; a restart rebuilds
   them by replay; no `COUNT(*)` or join is needed on the read path.
8. Two `room.add` calls for the same `(account, room)` are idempotent.
9. The soft-boundary property is documented: filtering is a view, not
   encryption.

## Exploration paths

- The D10 contract was a mailbox with `kind/namespace/name` and per-receiver
  cursors. It was superseded because it made the address carry identity, type,
  scope and locator at once, and because it required a separate membership
  concept for visibility.
- The uid + thread + role round added per-view projections and role slots, but
  over-abstracted: the model had to learn a second identity layer.
- The room-chat round added workspace and policy; it was closer to Slack/Discord
  but too heavy for the ghost's small world.
- The minimal round (this file) keeps what survived: opaque identity (now the
  address itself), room as the history unit, view as the read model, role tags
  for visibility, and a single broadcast log.

## Implementation Notes

### v5 landed (D12, 2026-12-12)

- `ghoshell_moss.core.blueprint.message_bus` — the surface: address/room
  validation, `Message` / `View` / `AccountInfo` / `RoomInfo`, `MessageStore` ABC,
  `MessageBus` / `MessageBox` / `Room` ABCs. No topic type appears on this
  surface; transport is a concrete implementation detail.
- `ghoshell_moss.project.messagebox.sqlite_store.SqliteMessageStore` — schema v2
  (`accounts` / `rooms` / `views` / `messages`), WAL, multi-writer append,
  idempotent `msg_id`, incremental view counters, audience-filtered `fetch`,
  `advance` / `mark_read`. The v1 `groups` / `cursors` tables are dropped on
  migration (the v1 surface was never released).
- `ghoshell_moss.project.messagebox.bus.LocalMessageBus` — concrete bus with
  `SqliteMessageBox` / `SqliteRoom` handles; owner-only management; member
  posting with `can_send`.
- `ProjectMessageBoxProvider` now provides `MessageBus`; the path is per ghost
  (`<ghost_home>/runtime/messagebox.db`) or per workspace when no ghost, and the
  default account is `ghost/<ghost_name>` when a ghost exists.
- `Matrix.message_box(identity=None)` returns the default or explicit account
  handle.
- The D10 `contracts/messagebox.py` and its tests were deleted; the old tests
  were rewritten to the v5 semantics.
- Callback entry: `MessageBox.on_update` + `LocalMessageBus.dispatch` —
  visibility is checked against the room owner and the account view, the sender
  is never woken by its own message, and a bounded per-account seen set makes
  the local-send and topic-echo paths idempotent. Callbacks may run on the
  sender's thread or the bridge's consume task; the declared thread-safety rule
  is the project's `ThreadSafeEvent.set()` (never an asyncio primitive directly).
- Topic transport: private `_MessageTopic` + `TopicBridge` in the project layer.
  The bridge is a Matrix lifecycle object: `async __aenter__` subscribes and
  starts one consume task; `_consume` awaits `poll_model`, appends off-loop with
  `asyncio.to_thread`, and dispatches on the loop; `publish` is the synchronous
  `TopicService.pub`. No `TopicWindow`: once the async lifecycle exists, the
  window's thread-pool callback is redundant.
- Lifecycle: `ProjectMessageBoxProvider` attaches the bridge and calls
  `matrix.register_lifecycle_object(bridge)` — the synchronous registration path
  (append before the run, schedule an enter if already running). No `bus.start()`
  and no `MatrixImpl` change.
- Three-tier notice: `View.notice_level` carries the old tier 1/2/3 as
  `state` / `hint` / `silent`. The channel renders `state` as a persistent named
  fragment, `hint` as an unnamed notice line only while the room has unread
  messages, and `silent` only in the aggregate unread count. `add(notice=...)`
  sets a member's level; `set_notice` changes the account's own level without
  moving the cursor.
- Loopback test `test_topic_loopback.py`: two bridges on one queue-based topic
  service; an idle `await wake.wait()` is woken by the callback (no polling),
  then the body is read through the cursor.
- Focused tests: 60 messagebox tests (blueprint grammar, store, bus, provider,
  callbacks, loopback); 72 blueprint/project, 238 matrix/host and 614 dolores
  pass alongside. Dolores worker integration is deliberately deferred.
- The legacy `mindflow.inbox` is gone (commit `b6e903e6`): the nucleus package,
  its openbox declaration, and its tests were deleted, and the old workstream
  docs were dropped with the code.

### Proof (D13)

- `.playground/messagebox-werewolf/werewolf.py` — a 9-seat Werewolf harness over
  the message box, no node and no channel. The host owns `ghost/moss:werewolf`;
  each seat is an `emanation/seat-N` account with role tags; the harness reads
  each seat's view and prints the host's full trajectory beside the seat
  slices. Deterministic seed 2026: werewolves win (survivors 2, 3, 5); role
  cards, werewolf chat, seer check and witch prompt appear only in the intended
  views; public messages appear in every view.

### Pending

- Dolores worker/ego integration is deferred by thirdgerb: the callback entry
  and topic bridge are ready, but no dolores code may change yet.
- Ego side: the ego channel must create a room, add the emanation account, and
  send. The ego's own perception goes through the nucleus / mindflow signal,
  not a private loop.
- Channel adapter + ghost mounting: the named notice is the view list; commands
  are `send` / `read` / `mark_read` / `room` / `add` / `remove` / `members`.
  Needs a decision on where the channel sits (root vs `ghost`) and the ego vs
  read-only channel split.
- DM idempotency: a DM is a two-view room; the `direct(pair)` lookup that makes
  repeated `send_to` return one room is not implemented yet.
- `room_at` / management: the handle exists; cross-account member listing is
  guarded, but richer audit/archival semantics are open.

## Open questions

1. Are bare addresses (`worker-1`) allowed, or must every address carry a kind
   prefix? Current leaning: allowed; prefixes are recommended conventions.
2. Can any account create rooms under its own address, or only the ghost? Current
   leaning: any account.
3. Are roles assigned only by the room owner, or can an account self-declare?
   Current leaning: owner only.
4. Is `can_send` true by default for new views? Current leaning: true; audience
   views are explicitly read-only.
5. Public room discovery without a workspace: v1 relies on conventions and
   invites; no directory.
6. Cross-store federation: addresses are portable, views are not; deferred.
