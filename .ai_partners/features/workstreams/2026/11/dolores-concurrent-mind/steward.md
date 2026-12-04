---
name: steward
description: The steward emanation — one ego delegate per ground field, opened by the ego, remembered by its line
---

# steward

> **Status:** shape settled 2026-12-04 (D04) and **first slice built the same night**:
> `emanation/kinds/steward.py` (kind + module + loop), the shared scope arithmetic moved to
> `emanation/scope.py`, the reminder frame moved into the session, and the worker's branch ground
> removed. Not built: `automation.py`, the field registry's automation registration, and the
> notice's automation columns. This document is the record the implementation argues with; the
> workstream's `FEATURE.md` stays the index. Raw conversation: `discuss/2026-12-04-steward.md`.

## What it is

**The subject is a field — a directory that carries a `GROUND.md` and is worth long-term care.**

- **field** — the domain: its directory, its ground, its files. Identity = the directory relative
  to its home (`ghost:<rel>` inside a ghost home, project-relative otherwise) — the same key
  scheme a worker scope uses.
- **steward** — one delegate of the ego that maintains that field: reads it, answers about it,
  edits its ground and its files when the ego asks.
- **session** — one dsh session. Opened by an ask, destroyed by the ttl.
- **line** — the field's memento branch (owner `steward`): who changed what, and when.

**Authorization is liveness.** No permission table, no lease, no `take`/`release` transaction. A
field is delegated exactly while a steward for it exists; it returns to the ego the moment the
steward is retired. What the ego reads on the named notice *is* the current delegation map.

**Against the worker, one line:** a worker's subject is a task in a directory and its line ends
with the task; a steward's subject is the directory's knowledge and its line outlives every
session. `他`: "steward 严格来说是读维护者, 也可以承接内部的任务. 但写逻辑的上下文通常来自 ego
自身的上下文, 举个例子, 写日记. 这种事情不能搞任务交接."

### Three clocks

| object | born | dies | decided by |
|---|---|---|---|
| line (`steward` branch) | the first `create` | `retire` — archives the branch | the ego (judgment) |
| session (dsh) | the first `ask` | ttl expiry | mechanism (automatic) |
| automation (`automation.py`) | the branch scan finds it | `retire`, or the file is removed | the ego (as code) |

These three are deliberately separate. Archiving the line does not depend on a session being
alive; expiring a session does not retire the field. Conflating them was the mistake this
document was written to avoid.

## The commands

| command | does | refuses |
|---|---|---|
| `establish(field, ttl=…)` | mints the line, writes `ttl` into branch metadata, registers the field | the field already has a steward; a whole home |
| `retire(field)` | stops the live session, archives the line, unregisters the field and its automation | `field` has no steward |
| `ask(field, text)` | routes one message to the field's session | `field` has no steward |

`establish` is a declaration: it opens **no** dsh session. The first session appears on the first
`ask`. This is what keeps "the notice lists stewards" from meaning "the process holds N warm
sessions".

**A missing `GROUND.md` is a debt, not a refusal.** A new field's face is often still owed, and
the first `ask` is where it gets written; the receipt and the notice both say `no ground yet`.
There is deliberately **no construct mode**: building the field is ordinary work, said in natural
language, and the run needs no brief to know why — `他`: "走 fork 的话, 当你 establish 的一瞬间,
emanation 的上下文和你一模一样. 实际上那个 '你' 的第一句话永远是 now i'm the emanation."

`ask` does not implicitly create. Delegation is the ego's explicit act; a question must not
perform it by accident. The same rule makes `create` refuse a duplicate instead of merging
silently: "there is already someone here" must be visible.

**Retire archives the line.** The name is released, so a later `create` starts a **new** line —
continuity lives in the field's ground and in the old coordinates, not in the name. Retiring is
therefore a heavy act, and it is not what ttl expiry does.

## Session lifecycle

```
create(field)              line minted · field registered · no session
ask(field, text) #1        session opened (forked at the ego turn that asked) · text injected
ask(field, text) #2..      warm → inject;  cold → a fresh session forked at this ask
session turn end           one act (see below)
idle > ttl                 session closed + identity revoked; line and automation untouched
retire(field)              session stopped · line archived · field and automation unregistered
```

- **Every wake is a fresh read.** A new session's seed is the epoch — the field's ground plus the
  line's commits — not a resumed conversation. `他`: "steward 每次唤醒都从 epoch 里重新读 ground
  + memento 理解."
- **ttl is configuration, read from the line.** `create` writes it into branch metadata and the
  module reads it back; changing it takes effect at the next `create`. There is no live
  reconfiguration (not needed yet).
- **An ask resets the clock**, and so does a turn in flight — the expiry asks the session whether
  it is busy, never whether its input queue is empty (the worker's park lesson, `worker.md`).
- **Expiry is cheap by design.** The cold path is one fresh session; a domain nobody touches costs
  nothing all day. Keeping a session warm to save cache is explicitly *not* the default: a warm
  session holds a stale understanding, and freshness is what "re-read from the epoch" is for.

## What a turn ends with

Two acts, both explicit, never parsed out of the last thing said:

- **`answer(text)`** — delivered to the ego. **No anchor.** This is a read answer, and a question
  that changed nothing in the field must not leave a commit behind.
- **`commit(title, body)`** — writes the line **and** delivers. Allowed only when the steward
  edited files inside the field: `他`: "steward 只在编辑过整个 ground 所在目录时才要 commit".

Proactive speech is the second act, not a third: a steward that needs the ego's attention calls
`answer` out of turn (the worker's `reply` analogue, without opening a task).

## The reminder is assembled by the session

`他`: "emanation reminder 本身应该在 emanation session 里自动拼装, 保留 exclude tools 的预设位置,
还有 writable 等提示信息. 而我记得 worker 里好像自己拼了 emanation reminder 容器. 而且还加了
task= 等一些参数."

That memory is right: `worker.py:_reminder()` hand-writes
`<emanation-reminder task="worker" scope="…" line="…" owner="…" fork="…">` and the prose around
it. It must not.

The rule that replaces it:

- `DshEmanationSession` owns the `<emanation-reminder>` container: one shape, rendered from data it
  already holds — `kind`, `unique_name`, `workspace`, `writable`, `exclude_tools` (at its reserved
  slot), the fork lineage, and the shared opening lines that say "this is one of us, not a
  misdelivery".
- A kind contributes **only ordered key→value extras** — `{scope, line, owner, …}` — never an XML
  container, never free prose that redraws the frame.
- The transport slot does not move: memory → reminder → epoch.

A kind-specific reminder is therefore a data problem, and two kinds cannot drift into two shapes.

## Instruction identity across emanations

Every emanation's instruction is `ctx.instruction()` plus the CTML grammar from
`get_moss_ctml_meta_instruction()` — a module-level constant, identical for every shell. So the
instruction is already **同型** across kinds, and `他`: "所有 emanation 这样都能理解 ego 是怎么
运行的."

Two consequences, both accepted on D04:

1. **The tool menu is not switched.** `emanationTools` stays; the ego's names with the semantics
   the emanation session gives them. `exclude_tools` is only (a) a line in the reminder and (b) a
   refusal in the session's python-side tool pump. `他`: "工具菜单不换 是我要求过好几次的."
2. **The shared prefix is among emanations, not with the ego.** A kind's own text therefore belongs
   after the memory frame — in the reminder or the epoch — never inside the instruction, where it
   would break the shape for every future kind.

## Ground: the field's own face, never a branch copy

`他`: "worker 的 ground channel 是默认读 branch 里的一个 ground, 我意识到这违背了我 ground 的设计
初衷, 如果是和目录相关的事实应该在目录内维护. 它的 ground 渲染应该默认用 workspace 才对. 然后
去掉对 branch 内的 ground 关注."

Decided:

- **No `branches/<id>/GROUND.md`.** A branch does not carry a ground; its standing memory is its
  commits.
- **An emanation's ground render defaults to its workspace** — the field, or the worker's target
  directory — and walks up that chain. That is the one true place for facts about a directory.
- `他`: "可能 branch 里不放东西, 不要盲目扩大这个机制为好." A field that later needs standing
  memory gets it from (a) its own directory's ground, (b) its commits, and only then (c) a
  cross-line confluence — never a shadow copy beside the trajectory.

Done in the same slice: `_branch_ground_messages` and the `branch_ground` epoch bucket are gone
from `worker.py`, and the worker's instruction no longer promises a face beside the line. The
branch metadata (`workspace` / `scope_root` / `scope_key`) stays: that is where the line is, not
what it knows. `MementoControl.branch_path()` stays too — not for a ground, but because a
steward's `automation.py` will live in that directory.

## Automation

`他`: "这个 automation 仅仅针对 steward emanation, 要精确定义形状, 主要是给 stward 发消息,
消息的容器不能和 ego 发的 ask 一样."

A steward may be driven by a piece of code the ego wrote, living beside the line:

- **Location and name.** `branches/<id>/automation.py`, fixed name. Not a node: `他`: "它不是
  node. 因为 node 是跨进程的, 必须做一整套跨进程通讯." It must live and die with the ghost process.
- **Registration.** The branch scan compiles it when it finds it, and registers the lifecycle object
  it returns. `retire`, or deleting the file, unregisters it.
- **Power.** Only the steward protocol: `ask` / `create` / `retire`, a logger, read-only paths, and
  a clock. **No** `matrix`, **no** `ghost`, **no** shell, **no** file writes. It may cause work; it
  may not do it. (A second writer in the field would recreate exactly the problem this design
  removed.)
- **Isolation.** An import error is logged and skipped — a model-authored file must never be able to
  stop the ghost from booting.
- **Visibility.** The named notice shows that a steward has automation, when it last fired, and its
  last error. Autonomous behavior that cannot be seen from the state face violates the project's
  own rule — signals get lost, state does not.
- **A distinct container.** What automation sends into the session rides its own tag
  (`<steward-automation name="…" at="…">`), never the ego's ask container. The steward must be able
  to tell a scheduled nudge from its owner speaking, without reading prose.

The interface is deliberately "sends commands only", so that a future move into a node process is a
swap of the `ctx` implementation, not a rewrite of the automation.

Not built, and deliberately so: routing an external node's signal into an emanation. That path is
an *authority* question (who may address a steward on the ego's behalf) before it is a transport
question — see "Open questions".

## Interaction with the worker

A field governed by a steward refuses a worker: `develop` answers `field governed by steward
<name>` when the target overlaps a governed field. This is a hard check at the boundary, not a
concurrency guard: a directory is either curating its knowledge or finishing a task, and a reader
must not have to guess which line holds the current truth.

The reverse is not symmetric: `retire` does not hand the field to a worker. It only returns it to
the ego.

## What this design forces on existing code

1. `emanation/session.py` — `<emanation-reminder>` auto-assembly; kinds supply extras only.
2. `kinds/worker.py` — delete `_reminder()`'s container and `_branch_ground_messages` / the
   `branch_ground` bucket; contribute extras instead.
3. `emanation/manager.py` — scan also covers `metatype=steward`; compile and register
   `automation.py`; hold the field registry and the ttl timers.
4. `emanation/nucleus.py` — a `steward` kind channel: `create` / `retire` / `ask`, plus a named
   notice listing governed fields, their last touch, and their automation state.
5. `kinds/worker.py` — the scope check gains "a governed field is not a valid target".
6. Nothing in `dsh_plugin/index.ts` for the tool menu; the reminder change is python-side.

## Open questions

1. **Eligibility.** A field must already have a `GROUND.md`? *(Proposed: yes — the whole point is a
   face that can be maintained. A directory without one is a worker scope.)*
2. **Nesting.** Two fields where one contains the other — refused, like worker scopes? *(Proposed:
   refused; one governor per subtree.)*
3. **What `ask` may carry.** Text only, or attachments (an image the ego just saw)? *(Open.)*
4. **Re-create after retire.** A retired line is archived but `automation.py` stays on disk. Should
   a new `create` re-register it? *(Proposed: yes — the automation is part of the field's design,
   not of the session.)*
5. **Where the ego's direct writes are marked.** D04 discussed an earlier proposal (`take` /
   `release(note)` writing an `op=ego` commit on the field's line) and dropped it in favour of
   "authorization is liveness" plus a line in the ego's instruction. The open part: if the ego ever
   edits a governed field by hand, **nothing marks it today**. *(Proposed: keep it a convention
   until it is observed going wrong; then add the marker, not a lock.)*
6. **`answer` and the memento.** An answer carries no anchor. What reaches the ego's memory when a
   field question mattered? *(Proposed: nothing — the ego's own span already records the question;
   the field's line records what changed.)*

## Verification (once built)

1. `create` a field → the named notice lists it; no dsh session exists.
2. `ask` → a session opens forked at the ask; a read answer comes back with **no** new commit.
3. Let the ttl expire → the session is closed and revoked; the field stays governed; the next `ask`
   opens a fresh session that re-reads the ground.
4. `ask` that edits the field → `commit` writes the line and the note reaches the ego.
5. `develop` a worker on a governed field → refused.
6. Drop an `automation.py` that asks once a minute → it registers, fires, and its fires are visible
   on the notice; break its import → the ghost still boots, the notice carries the error.
7. `retire` → session stopped, line archived, field gone from the notice, automation unregistered.
8. A worker target that *was* refused becomes developable after `retire`.

## Not built

Everything above. Also: multi-root fields, cross-line recall (route / search — discussed D04, not
designed), and any cross-process addressing of emanations.
