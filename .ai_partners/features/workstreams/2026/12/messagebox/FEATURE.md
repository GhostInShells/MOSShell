---
title: MessageBox — account-level rooms with an information face
status: in-progress
priority: P1
created: 2026-12-10
updated: 2026-12-17
depends: []
milestone:
description: >-
  A per-ghost message plane: an address is the identity, each account has a
  default inbox room, rooms hold views and messages, visibility is an optional
  role filter, and the account-level channel is a small read/send information
  face built from hot named notices and cold reads. The room-as-channel and
  object-channel management are the next levers, not part of the first cut.
---

# MessageBox — account-level rooms with an information face

Earlier rounds — the D10 mailbox, the v4 room-chat round, the v5 implementation,
the werewolf proof, the first channel with manager commands, and the
`MessageBoxScript` CAP — are in **git log**. They are not restated here. This
file is the current design.

## Motivation

The message plane decouples information flow: an address is a receiver identity
that survives being away; a store is a write; a broadcast reaches whoever is
listening; a pull catches up by cursor. The goal is a **no-harness programmable
message box** — a small protocol the model can use directly, not a harness of
tool wrappers.

The first cut's failure was **information architecture**: it exposed the whole
object graph (account / room / view / role / level / manager) and the model had
to compose the workflow. The current design keeps the object model but gives it
a default path, a hot/cold information face, and a code escape hatch.

## The model

- **Account → default inbox room + named rooms.** An account is an address; its
  default room is its inbox. Creating an account creates the inbox; the inbox
  is not deletable and is read-only for its owner (`can_send=False`). Other
  accounts write into it; the owner reads; a reply goes to the sender's inbox.
  `send(room=account)` is the direct message — there is no `send_to`.
- **A room is `owner:name`; the owner manages it; non-owners do not.** The owner
  adds/removes views, sets roles/aliases, writes the description and the
  announcement. A named room is a shared conversation; the default inbox is the
  account's personal one.
- **A view is membership and read model.** `(account, room) → roles, alias,
  can_send, cursor, total, unread, mentioned, notice_level, perceive, priority`.
  Having a view is what "being in the room" means. Two orthogonal axes (D34):
  `perceive`: `all` (default) or `mention` (only messages whose `mentions`
  include this view's alias raise unread; `read` and `total` are unaffected).
  `notice_level`: `hint` (named index + unread list + reminder), `silent`
  (unread list + aggregate only, never knocks, still reports mentions), or
  `archive` (hidden from both; renamed from the old `silent` in D28, while the
  D17 `silent` is a deliberately different list-only tier). `mentioned` counts
  the unread messages that mention this view, independent of `perceive`.
- **Roles are a visibility filter, not a default surface.** Empty audience =
  every view; a non-empty audience = views whose roles intersect it; the owner
  always sees all. The sender chooses the audience (roles) but does not manage
  membership; the owner does. The default `send` carries no roles; the filtered
  send is a special path (object channel / explicit API). Roles never appear in
  the notices; `members` is the cold read that lists them.
- **Aliases.** A view may carry an alias — the display name in the room. A
  non-owner sees aliases, not account addresses; the owner sees both. `at`
  mentions use aliases.
- **Announcement.** A room has `description` (short) and `announcement` (the
  evolving common prompt / 置顶 text). Updating the announcement posts an
  **announcement system message** (`system/announcement`) into the log; system
  messages (`system/*`) never raise unread or update `last_at` (D35). The room
  detail and the room channel's instruction carry the current text.
- **Archive is an action.** `archive`/`unarchive` folds a room into the archive
  tier; it has no per-room notice and no wake. The `rooms` named notice counts
  the archived group.
- **State deleted.** Three levels was one too many: `hint` is the stable index
  plus the unread notice; `archive` is the action/aggregate.

## The information face

The account-level channel presents its info face with **named notices**; hot
data is bounded, stable data is stable, and commands return cold detail rather
than repeating a notice.

- **`rooms`** (hot): total rooms, unread rooms (hint + silent), archived group
  count, silent count when >0: `N rooms · H unread · A archived · S silent`.
- **`unread`** (hot): newest 3 unread rows among `hint` + `silent`:
  `[room] · N unread · mentions M · silent · 12s` (mentions shown when >0,
  `silent` marked when that tier). Mentions are always tracked per view, so a
  silent room still says how many mentions wait (D35).
- **hint index** (stable): one named notice per *unread* hint room; the tag is
  a short key/hash, not the full room name; the value is the full room
  address; no unread. Read hint rooms do not keep a named key.
- Archived rooms contribute only to the `rooms` count. The `unread` notice
  never lists archived rooms. Each room's unread is still available in the
  cold `rooms()` read.
- The room-as-channel (future) adds a per-room notice with the room's unread;
  the parent notices above remain the account-level face.

## The command surface

**Flat read face** (account-level; cold/script; the emanation and scripts use
this):

```python
rooms(unread: bool = False, limit: int | None = None)
read(room, offset: int | None = None, limit: int | None = None, room_detail: bool = False)
send(room, roles: str = "", at: str = "", text__: str = "")
mark_read(room)
notice(room, level) / archive(room) / unarchive(room)
perceive(room, mode) / priority(room, level)
members(room)
```

- `rooms()` is the cold full list; the named `rooms`/`unread` are the hot
  summary. `unread=True` filters; `limit` caps.
- `read(..., room_detail=True)` returns the room detail: `room`, `owner`,
  `description`, `announcement`, own `roles`, visible `members` (aliases +
  roles; the viewer's roles scope; non-owner no account; owner sees accounts),
  `unread`; otherwise it returns messages after the cursor (`offset=None`),
  advances the cursor, and `offset` explicitly backfills. `limit=None` is the
  default page.
- `send(room, roles, at, text__)` posts a message; `roles` is the
  comma-separated audience role tags (empty = every view); `at` mentions member
  aliases; `text__` is the body.
- `notice(room, level)` sets one view's notice level (`hint | silent | archive`);
  `archive`/`unarchive` are the hide/bring-back shortcuts; `priority(room, level)`
  sets that view's mindflow impulse tier (default `background`).
- `perceive(room, mode)` sets what counts as unread (`all | mention`); the view
  must carry an alias for `mention`.
- `members(room)` is the cold membership/roles read. Roles are not in the
  notices.
- The management (create rooms, add/remove views, assign roles/aliases,
  announcement updates, the filtered send) is the **object channel** (admin
  only), not manager commands on the read face.

**Room-as-channel** (future; the long-term common path):

- The parent `messagebox` channel only `enter(room)` / `close(room)`.
- The room channel: its instruction is the generated room detail (the parent's
  instruction carries the common syntax); its notice is the room's unread/at/
  announcement; its only command is `__content__`; `@alias`, `#role`, `/help`
  are text commands in the content; `/help` is progressive disclosure.
- The pinned/announcement is the instruction; the unread is the notice; the
  conversation is the content. The room feels like a real room.
- This depends on the CLI channel lever (click-like text commands). It is not
  part of the first cut; the flat read face is.

## The levers and the domain

The messagebox is a **domain** (L2), not a lever. The levers (L1) are separate
generic control surfaces, each with a tiny operation + source/interface +
notice + lifecycle; timeout comes from the channel syntax; no jobs:

- `object channel` — an object's API via `call` / `console(self)` with
  `inspect`;
- `module channel` — a module's functions;
- `module_eval channel` — a persistent Python runtime;
- `pexpect channel` — an interactive process;
- `runtime channel` / ioc — host services;
- `CLI channel` — a text-command surface over `__content__` (the room channel's
  substrate).

The messagebox uses the object channel for management/roles/filtered send and
the CLI channel for the room-as-channel. The ioc channel is host-level and does
not belong in the account-level messagebox; the CAP was a wrong-shaped manual
and is deleted.

## Decisions (current)

| # | Decision | What it rules out |
|---|---|---|
| D12 | Address is identity: non-empty `/`-separated, unique, immutable; `:` is the room separator. | uid registry; rename |
| D13 | Room is `owner:name`; the owner manages; non-owner does not. A DM is two inboxes. | workspace objects; room policies |
| D14 | View is membership and read model; `notice_level` is `hint` or `silent`; `state` deleted. | three-tier state; per-room hot lines |
| D15 | Messages are stored once per room, broadcast with a global seq; no `to`. | per-receiver rows |
| D16 | Visibility is role tags: empty = all; non-empty = intersection; owner all. | ACL/policy tables |
| D17 | Broadcast + per-account filter is a soft boundary. | encryption in the plane |
| D18 | Cursor/total/unread are incremental view fields. | per-render COUNT |
| D19 | Roles are tags, assigned by the owner; the sender chooses the audience; `can_send` is the only write permission. | full RBAC; sender-managed membership |
| D20 | One store per ghost; `<ghost_home>/runtime/messagebox.db` or workspace fallback. | per-room/per-project stores |
| D21 | The D10 contract is replaced, not extended. | two message planes |
| D22 | Default inbox per account: owner view read-only; senders write; reply to the sender's inbox; `send(room=account)` is the direct message. | `send_to`; self-only rooms |
| D23 | The channel is the account-level read/send face; management/roles are the object channel (admin); no manager commands; CAP deleted; not mounted on ego until the rewrite. | manager sub-channel; CAP; ego mount |
| D24 | Named notices: `rooms` (totals), `unread` (newest 3), hint index (one per room, short tag, no unread); silent is an action + count; state deleted. | per-room hot unread lines; state |
| D25 | Room detail carries room/owner/description/announcement/own roles/visible members/aliases; non-owner no account; owner all; announcement updates post a system message. | account leakage; silent announcement edits |
| D26 | Flat read face is cold/script; room-as-channel is the future interactive form on the CLI lever; the room detail is the generated instruction. | blocking the first cut on CLI infra |
| D27 | The messagebox is an L2 domain; the L1 levers are object/module/module_eval/pexpect/runtime/CLI; ioc does not enter the account-level channel. | treating messagebox as a lever |
| D28 | The second notice tier is `archive` (renamed from `silent`): hidden from the index and the unread reminder, messages kept; `archive`/`unarchive` channel commands. | `silent` naming; deleting rooms to hide them |
| D29 | Each view carries a `priority` (mindflow tier name, default `background`); the nucleus takes the max among its unread hint rooms. No per-impulse priority raise in the nucleus. | nucleus-invented escalation; per-message priority |
| D30 | The nucleus's `numb` is account-global: `attended` starts a `numb_seconds` (60s) window; unread changes inside it do not knock; a scan that sees hint unread cleared ends it early. | per-room cooldown; knock-per-message |
| D31 | The message box alone carries the game: a plain script (a `MessageBoxScript` identity) is the table — it deals roles into one room's views (`player`, `seat:N`, `<role>`), knows no game rule, and drives each `DoloresAgent` seat from its view's cursor delta (`read` → `inject` → `steer` → the seat account's `send`); the ghost is the host through its own `ghost.messagebox` channel (`read` / `send`; audience role tags are the protocol — `ask` = turn request, `end` = close, reply scope = the ask's audience minus `ask`/`seat:*`). A six-seat Werewolf ran this way: 51 messages, 19 model turns, 0 fallbacks; seat views held 20–28 messages each, differing only by role. | a node/channel per game; a harness workflow; game rules in the table |
| D32 | `dead` is a negative trigger role: a view whose roles include `dead` is never triggered to run, while its view still sees messages (a post-game broadcast reaches everyone). Not landed yet. | deleting a dead view; host using seat-targeted workarounds to dodge dead seats |
| D33 | `at` (mentions; member aliases) is the call-to-speak hook: a message's mentions name who is addressed, and an account should be able to read which room mentioned it. The data exists (`Message.mentions`); the trigger/notice layer is not landed. | `at` as a separate delivery channel; address-based mentions |
| D34 | Two orthogonal per-view axes: `perceive` (`all` / `mention`) × `notice_level` (`hint` / `silent` / `archive`). `silent` (reintroduced, list-only tier) has no named index entry and never knocks; it appears in the `unread` list/aggregate and reports its mention count. `hint` keeps a named key only while unread>0. | one collapsed `hint` tier; naming the list-only tier `listed`; keeping `archive` as the only quiet state |
| D35 | Mentions are always tracked (`View.mentioned`) regardless of `perceive`; `perceive=mention` filters only unread (requires an alias; `read` and `total` unchanged). System messages (`system/*`) never raise unread or bump `last_at`; the unread list/silent entries carry the mention count so a mention is always surfaced. | mentions governed by perceive; system/announcement waking rooms; mention-only hiding all visible traffic |
| D36 | Counters are recomputed from the cursor on `advance`/`read`/`perceive` changes (no subtraction), so mention filtering and system messages stay exact; nucleus and wake fingerprints use `(room, unread)` rather than `total`. | unread -= read drift; total-triggered re-knocks |
| D37 | Channel commands `notice(room, level)` and `perceive(room, mode)`; admin `Room.add(..., perceive=...)`; schema v5 adds `views.perceive` and `views.mentioned` (default `all` / 0); `rooms`/room detail render both axes and mentions. | inferring perceive from alias; reseparating management from the read face |

## Current state

- **Landed**: the v5 blueprint + sqlite store (schema v5; D17 adds `perceive` +
  `mentioned`) + LocalMessageBus +
  ProjectMessageBoxProvider + topic bridge + callback; the default inbox (owner
  view read-only, bare address resolves to it, sender view created on send);
  view alias, room description/announcement (announcement posts a system
  message), message mentions, view `last_at`, view `priority`; two-axis view
  (`perceive` all/mention, `mentioned`) and three-tier notice (`hint` /
  `silent` / `archive`); the account-level `new_messagebox_channel` — `uid` is
  the account address, flat read face
  (`rooms/read/send/mark_read/notice/archive/unarchive/perceive/priority/members`),
  named notices (`rooms` / `unread` / hint index), and the gated `admin` object
  channel over the account's `MessageBox`; the messagebox channel is mounted on
  the `ghost` channel as the ego's organ (address `ghost/<ghost_name>`);
  `MessageBoxNucleus` (knock impulse, view priority, account-global numb); the
  `MessageBoxScript` CAP (one script = one account identity; run via
  `moss codex run`; shares the ghost's store).
- **Proof (D15, hold-out)**: a `MessageBoxScript` table dealt a room with six
  seat accounts and drove six `DoloresAgent` seats from their view cursor
  deltas; the ghost hosted through `ghost.messagebox:read/send`; role-filtered
  messages alone carried a six-seat Werewolf (51 messages, 19 model turns, 0
  fallbacks; each seat's view held only what its roles allowed — 20–28
  messages). The playground case was deleted; a fewshot lives at
  `DOLORES/message_box_scripts/fewshots/werewolf_table.py`.
- **Not yet**: the room-as-channel (CLI lever); the `dead`-role non-trigger
  rule; the `at`-mention trigger (`mentioned` awareness is now counted, but no
  separate mention-driven wake beyond `hint`).
- **D17 note (ongoing)**: the two-axis/mention model is a first cut — if real
  use shows friction (notice shape, perceive defaults, silent behaviour, room
  defaults), continue optimizing it; do not treat this state as final.

## Acceptance (first cut)

1. An account's default inbox exists at creation; the owner view is read-only;
   a sender view is created on send; the owner reads; the reply goes to the
   sender's inbox; `send(room=account)` resolves the inbox.
2. Roles filter visibility; empty = all; non-empty = intersection; owner all;
   the channel `send` takes `roles` (audience) and `at` mentions; roles do not
   appear in notices.
3. `rooms` / `unread` / hint index named notices: totals, newest 3, one per
   hint room with a short tag and no unread; archived only in `rooms`; state
   gone.
4. The cold `rooms(unread, limit)`, `read(room, offset, limit, room_detail)`,
   `members(room)` do not repeat the named notices; `read` advances the cursor
   only on unread reads; `offset` backfills.
5. The room detail includes room/owner/description/announcement/own roles/
   visible members/aliases; non-owner sees no accounts; owner sees all; an
   announcement update posts a system message and appears in unread/detail.
6. `archive`/`unarchive` fold/unfold the archive tier; `priority` sets the
   view's impulse tier; no per-room notice; no idle wake.
7. The messagebox channel is mounted on the `ghost` channel as the ego's organ
   (`ghost/<name>`); the explorer is back in openbox with its body messagebox
   face direct; `MessageBoxScript` exists for scripts; the ioc channel is
   separate.
8. The object channel management (admin only) creates rooms, adds/removes
   views, assigns roles/aliases, sends with roles; `call`/`console(self)` with
   inspect; no jobs; timeout from the channel syntax.
9. The room-as-channel is deferred to the CLI lever; the flat surface is the
   first cut.

## Open questions

1. Default inbox: sender auto-view policy (any account may write, or owner
   approval); alias assignment/ownership; the inbox's notice level default.
2. The room detail's `owner`/`members` aliases: who assigns aliases; the
   non-owner's view of the owner; the visible-member scope (own roles vs
   owner's all).
3. The announcement system message: its type/sender/visibility; whether the
   update carries the full text or a pointer; the announcement version.
4. The named-notice tags: the short-key scheme; the hint index count when a
   room moves between hint/silent; the `rooms`/`unread` keys.
5. The flat read face vs the room-as-channel: whether the parent keeps
   `rooms/read/send` after the room channel lands, or the room channel is the
   only interactive form; the emanation's flat use.
6. The CLI channel lever (click-like commands, `/help`, `@`/`#` parsing) and
   the object channel lever (`call` vs `console(self)`, the admin guard).
7. The store schema migration: views `alias`; rooms `description`/`announcement`;
   messages `at`/mentions; the default inbox row; the existing data.
8. The idle notification: the emanation hint and the ego's `info` level knock;
   the silent/notice filter; the session hint's one-line form.
9. `dead` role: who sets it (the host through the owner's `room.add`?), what
   clears it, and whether the non-trigger rule lives in the driver or in the
   message box.
10. `at`: mention → turn trigger; per-account mention awareness (a notice field
    or a read helper); alias uniqueness inside a room.
11. Self-explanation: a fewshot set under
    `DOLORES/message_box_scripts/fewshots/`; CAP docstring / channel
    instruction cross-links to the message model.
