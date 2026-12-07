---
created: 2026-12-04
depends: []
description: 'One generic inbox nucleus — senders post a signal into a named group,
  the nucleus stores it on arrival, governs its visibility per group, and the ghost
  pulls by group through the nucleus''s own channel. Groups are data: a new one needs
  no new nucleus and no restart.'
milestone: null
priority: P1
status: in-progress
status_note: First cut implemented in the worktree by a worker; blueprint-level sustain
  channel, store contract, async consumer; ego acceptance suite 35 green. Not committed,
  not live yet.
title: Mindflow Inbox — a ghost-extensible pull nucleus
updated: '2026-12-04'
---

# Mindflow Inbox

## Motivation

Various things outside the ego's turn want to hand it a message: an emanation finishing,
a node reporting, an async call coming back, a human leaving a note for a line. Today each
one needs its own nucleus — Python, restart, a new signal name — or it lands in the moment's
input and is gone once the context moves.

An inbox fixes exactly that: **a message with an address that survives being away.** The
sender needs no knowledge of the receiver's state; the receiver pulls when it is ready.

The missing capability, stated as a shape:

- **an address** — a group name with a description, so a sender can be told where to post;
- **a store** — arrival is a write; the message exists before anyone reads it;
- **governance** — how loud an arrival may be is the ghost's policy, not the sender's;
- **one pull surface** — list, read, peek, mark-read, all through one channel.

Two design remarks carried over from `dolores-concurrent-mind/inbox.md` (that doc's D16), which is this
workstream's ancestor:

- **memento externalizes the past; inbox externalizes the future.** "Next time you are on this
  line, do X" is a sentence that lives in a context and dies with it; a mailbox keeps it.
- **the mechanism is only real if it is used.** If a week passes with no message posted to any
  group, this is an ornament and should be deleted, not kept.

## Design Index

- **[design/inbox-contract.md](design/inbox-contract.md)** — the contract: data shapes, signal
  meta, tier semantics, storage layout, channel commands, read semantics, acceptance.

## Key Decisions

| # | Decision | By | What it rules out |
|---|---|---|---|
| D1 | One delivery primitive: an `inbox` **signal** addressed to a group; **arrival is the write** — store first, govern after. | 他 | sender-side tier checks; "only notify, store later" |
| D2 | The three levels are **ghost-side governance of visibility**, not priorities and not sender knowledge. | 他 | tier inside the message; tier chosen by the sender |
| D3 | A sender declares only its own `priority`; the impulse's priority derives from it and is bounded by per-group `min_priority` / `max_priority` bars (**default none**). | 他 | the nucleus inventing urgency |
| D4 | **T1 = state face; T2 = hint only; T3 = silent count.** T1 does *not* raise the signal and does *not* auto-enter `NOTICE`. | 他 (corrected my reading, D04) | "tier 1 = interrupt" |
| D5 | The aggregate state-face line is **`m unread of n groups`**; per-message unread counts never appear in a notice. | 他 | "N unread in M groups" — counting messages makes the face hot |
| D6 | A hint carries **group + title only, never body**; reading stays a pull. | 他 | pushing content through impulses |
| D7 | `read` advances the cursor and saves it in the background; `peek` never moves it; reading *is* reading — no ack round. | 他 + 我推 | a two-beat ack protocol |
| D8 | Storage is **per ghost**, under the workspace runtime tree, one directory per group: `group.json` + `messages.jsonl` + `state.json`. | 他 (scheduler precedent) + 我推 | one global jsonl for all groups |
| D9 | A delivery to an unknown group **creates it lazily** with defaults (`tier=2`, `weight=0`, no bars). | 他 | "unknown group ⇒ error" as the first path |
| D10 | The nucleus owns its control channel via `as_channel()`, so **groups are runtime data** — adding one never needs a restart. | 他 | one nucleus per business feature |
| D11 | v1 scope: `groups` list, `read` / `peek`, `mark_read` (group + all), group `create` / `update` / `remove` (empty only). Recall, history, clear-to-archive deferred. | 我推 | building recall before the pull loop has been used |
| D12 | The store is a **contract** (`InboxStore`), injected through IoC; `LocalInboxStorage` is only the default. | 他 (D04 review) | the nucleus depending on a concrete class |
| D13 | The control surface is a **sustain channel** via `Nucleus.as_sustain_channel()`; imported at channel build, never folded by the gate. | 他 (added the blueprint method) | a nucleus-side `STANDING_CHANNEL` flag, or a build-time snapshot in `_channel.py` |
| D14 | **No store call runs on the loop**: `add_signal` enqueues, one consumer offloads writes to a thread, and the hint fires only after the write returns. | 他 (D04 review) | per-signal tasks doing disk I/O |
| D15 | The impulse cache follows the nucleus protocol: suppressed stays peekable with a bounded retry backoff, attended/ignored clear, reading a group retires its hint. | 他 + 我推 | dropping a hint on a lost arbitration |
| D16 | The store is **global**: one inbox per workspace, shared by the ghost and every emanation (supersedes D8). | 他 | one mailbox per ghost |
| D17 | A **group is an address**; its member list is the routing. Each member has its own cursor. | 他 | per-group single cursor |
| D18 | Messages follow email semantics: sender + role + recipients; a listener excludes itself. | 他 | self-delivery |
| D19 | A node aligns to a group address; the inbox is constructed with its recipients. The node read face is deferred — it needs a signal + memory store first. | 他 | a node-specific mailbox |

The through-line of D1–D7, in his words:

> 我说的 三级, 实际上是从 ghost 的治理角度看. 而 signal 的发送者则不考虑, 只定义自己的优先级.
> 这一点类似 mindflow 上的 set priority bar 之类的, 是一种管理过滤机制.
>
> 发件人投递的 signal 到达就入库. 如果允许发 impulse 时, 才会用到优先级. 但大概率 mode 都是
> 入队, 也就是失败后进入 mindflow 的 buffer. T1 不修改优先级, 不自动进入 NOTICE 级别. 我说的是
> 进入状态面.

And the reason the aggregate is a group count:

> 不能是 n in m, 这样会让数据变热. 应该是 m unread of n groups 在整体的 notice 面. 发的 impulse
> 应该是 group + title, 不带 body, 不改变拉逻辑.

## Open questions

1. **Removal semantics** — v1 deletes only empty groups; whether a non-empty group can be
   archived or cleared is deferred with `clear()`.
2. **The aggregate line's exact placement** — settled for now as the inbox channel's unnamed
   notice, with T1 groups as named fragments (`inbox_<group>`). The channel is a sustain child,
   so both are visible without a mount; revisit if the ghost notice turns out to be the better
   home for the aggregate.

## Acceptance

The mechanism proves itself by being used, not by unit tests alone. The first acceptance is an
end-to-end one:

1. **A non-ego sender posts.** An emanation callback (or a node) writes one message into a group.
   The ego receives a hint (group + title), `groups()` lists the group, `read()` returns the
   body, the cursor advances, unread returns to zero, and the aggregate line follows.
2. **Tiers differ only in visibility.** The same delivery under T1 / T2 / T3 produces state-face
   / hint / silent-count respectively, and the pull path is identical in all three.
3. **Lazy create** works with the documented defaults.
4. **`peek` does not move the cursor; `read` does** — and both survive a process restart.
5. **Bars** filter (min) and cap (max); default none passes the sender's priority through.
6. **No restart** is needed to create a group and use it.

## Exploration paths

- **The D16 branch-inbox doc is not the plan.** `dolores-concurrent-mind/inbox.md` assumed a
  branch-local mailbox with a message-level tier. Both assumptions are superseded: the address
  is a group in a per-ghost store (D8, D10), and the tier is ghost-side governance (D2). Its
  durable parts — group addressing, one cursor per member, read-is-read — were kept.
- **"Tier = NOTICE" was a misreading.** D04: the three levels were read as impulse priorities;
  he corrected it to visibility lanes. Recorded here because the correction is the whole point
  of D4.
- **`workspace + n` is a contract without an enforcement.** See below; it changes how the first
  cut is handed to a worker.

## Adjacent mechanism debt (not this cut)

thirdgerb's long-standing worker scope is **workspace + n extra editable directories**. It has
no enforcement behind it today:

- the emanation contract still accepts `writable: Path | Sequence[Path]`
  (`emanation/blueprint.py:464`, `session.py:69 _writable_roots`);
- the worker passes one root, with the comment "`writable` stays future-facing"
  (`emanation/kinds/worker.py:483`);
- the plugin honours only `writable[0]` and merely warns when it differs from `project_home`
  (`dsh_plugin/index.ts:1865-1875`);
- dsh `0.2.0-rc.2` has one `workspaceRoot` per execution policy and derives writable roots as
  workspace root + temp areas (`dsh-sandbox/lib/types/roots.d.ts`).

Options: (a) wait for dsh multi-root; (b) use a common ancestor as the single root (no fence);
(c) run the worker in a git worktree (real fence, heavier review); (d) worker writes the module
only, the ego relocates tests afterwards. The first cut of this workstream uses **(d)**; (a)/(c)
stay as debt because every formal worker task will hit the same wall.

## Methods

<!-- Fill in during implementation: store write discipline, Storage-backed mockability, named notices. -->

## Implementation Notes

- The per-ghost store root follows `scheduler_root()`: `<workspace>/runtime/<kind>/ghost-{name}`.
- `contracts.workspace.Storage` + `LocalStorage` is the mockable bottom layer the store can be
  built on; tests point it at a tmp directory.
- The signal is carried **entirely in `metadata`**; `Signal.messages` stays empty, so the inbox
  never rides the message protocol.
5. The global store's path and migration from the per-ghost store.
6. Per-reader cursors: where they live, and how they are rebuilt.
7. Node read face: signal + memory store vs inbox pull.
