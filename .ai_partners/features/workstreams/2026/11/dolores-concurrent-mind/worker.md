---
name: worker
description: The worker emanation — the ego's work items, one line per scope, one session per run
---

# worker

> **Status:** prototype built 2026-12-03 (D03), lifecycle rewritten the same evening after the
> live run exposed the resume path as a design error. Still **unratified**: this is the record
> the next review argues with. Code is
> `src/ghoshell_moss/ghosts/dolores/emanation/kinds/worker.py` plus `emanation/session.py`,
> `emanation/blueprint.py` and `dsh_plugin/index.ts`; the workstream's `FEATURE.md` remains the
> index.

## What it is

**The subject is the work, not the worker.**

- **work** — a directory the ego has handed something to. Identity = the directory's path relative
  to the project home. Durable: its memento line.
- **run** — one executor: a loop plus one dsh session. Born on `develop`, dead when nothing comes.
- **ask / answer** — one handoff, two commits on the line.

The worker is the current executor of a work item; it is not an entity the ego keeps track of. The
channel's face lists **works** (`running` / `idle`), never "workers that still exist".

Three clocks, deliberately separate:

| object | born | dies | decided by |
|---|---|---|---|
| run / dsh session | `develop` | the park expires | mechanism (automatic) |
| work | the first `develop` | explicit `archive(target)` | the ego (judgment) |
| ask / answer | `develop` | closed by the answer | the worker |

Binding the work's life to the run's would make continuity depend on process uptime — the same
error as resuming a session. Binding it to nothing means the work never ends; so the ego closes it
when it means to, and nothing nags.

## The lifecycle (rewritten D03 evening)

```
loop __aenter__   create (fork at the ask) · identity on
loop, running     inject / steer / commit
loop __aexit__    close: revoke the identity — the gate closes, nothing is destroyed
loop, before it   if nobody is talking in it: archive the session
                  if someone is: leave it — it continues as a bypass session
next develop      a fresh create, forked at that ask; the same line
```

The two layers do two different jobs:

- **plugin = mechanism.** `emanation/create` registers an identity; `close` revokes it (and is
  idempotent); `archive` hides the session and releases its live handle; `inject` / `compact` do
  what they say. The plugin does not know what a run is, or when a run has ended.
- **loop = business.** Whether to archive is the loop's call. That is why `__aexit__` does not
  archive, and why the plugin has no "run ended" concept.

### Why resume was deleted

`resume_session_id` (added D03 16:04) let the next run re-enter the previous dsh session. It is
gone, for three reasons found in the live run:

1. **It raced with the fork design that already existed.** `create_payload` always sends
   `source = {session_id: ego, start_turn: 0, end_turn: ask.turn}` — every `develop` forks the
   ego's *current* state. The plugin's resume branch returned before the seed was read, so round N
   ran on round 1's fork. The worker and the ego drifted apart from the first day, and no note was
   ever on that path to re-sync them.
2. **It separated ownership from the capability.** The token is the run's claim; the disposer is a
   capability that only the creating consumer holds (dsh's own contract). A resumed run borrowed
   the previous run's token while the handle stayed with a run that had ended.
3. **It kept a driverless session alive.** While the record lived, the session kept its emanation
   identity — tools mounted, CTML bridge attached — with no loop behind it. A reply written there
   went into a closed module.

Continuity lives in the line: the last commit's note plus the branch ground. A new run is a relay
leg, not a thaw.

### Why the identity, not disposal

The plugin already had the convention: a session is an ego, an emanation, or **bypass** — and
bypass is a stamp, not an absence. No record and not the ego id means: read-only sandbox, approvals
never, CTML tools refused, and one injected user message telling the model it is a sidecar.

That stamp is a runtime message rather than a prompt section *because the identity can change while
a session lives*. So `close` only drops the record; the next step of that session takes the bypass
branch and is told so. Nothing is torn down — "关闸之后不是没有下一次", it just is not an emanation
any more.

### Park: "quiet", not "queue empty"

The park clock asks the session, not the queue: `is_busy()` reads `running` / `hasPending` from the
kernel every few seconds, and any turn in flight restarts the window. The inbox read stays pending
across probes, so a task landing on a probe boundary is not lost. Expiring mid-conversation used to
cut a human off — that was the fault behind the lost `reply` at 17:11.

## What landed (D03 evening)

- Plugins: `create` lost the resume branch; `close` is identity-only and idempotent; `archive`
  stays the mechanical put-away (`archiveSession` + `dispose` + drop the record).
- `DshEmanationSession`: `resume_session_id` / `_resumed` / the resume failure path removed;
  `__aexit__` = close only; new verbs `archive()` and `is_busy()`; `archive` stops the tool pump
  before tearing the agent down.
- `EmanationSession` contract: `archive` / `is_busy` are part of it; `__aexit__`'s docstring now
  says "revoke the identity", not "archive".
- `WorkerModule`: `_sessions` and its three accessors deleted; `archive_scope` stops the run and
  archives the **line** (`no work at <path>` when there is none); the notice is `describe_works` —
  `running` / `idle`, live first, the rest by branch index.
- `WorkerLoop`: `_park` watches session activity; `_settle` archives a quiet conversation and
  leaves a talked-in one alone.
- Tests: 529 passed in `tests/ghoshell_moss/ghosts/dolores` (5 new: quiet archive, talked-in
  session left alive, task during park, quiet park expiry, busy park restarting the clock).

## Decisions made alone (我推 — attack them)

1. **Owner `worker`, one branch per scope.** The branch list is the work registry — `#index` is
   the work's ordinal, the description carries the relative scope key, so the list is invertible
   back to a target without a second store.
2. **Branch name** `worker-<basename>-<sha1(relative scope key)[:8]>`; description
   `worker improvements: <relative scope key>`. A copied project keeps its keys; an absolute path
   would mint a new line per host.
3. **Instance name** `<basename>-<hash4>`, address `worker/<name>`; the ego normally needs no name.
4. **Target rules**: existing directory; never `/`, the project root, or the ghost-home root; two
   live scopes may not overlap. Outside `project_home` is allowed — a worktree is the normal case,
   and a ghost-home field (e.g. `journal/`) is a normal scope now too.
5. **One run = one session.** `review` is not built; the loop shape leaves room for a second
   session, but a second session is a second run, not a resume.
6. **Two commits per round, both anchored**: the ask (`op task`) at the ego turn that proposed it,
   the answer (`op dev`) at the worker's own span. `read` / `chat` on the ask reach the framing
   conversation. The line's branch metadata carries `workspace` / `scope_root` / `scope_key`,
   keyed relative to its home — a moved ghost home or a copied project keeps the same line.
7. **The motive is an epoch bucket**, so a compaction never drops why the run exists.
8. **Parking** is bounded by silence, not by the queue (see above).
9. **Session defaults**: effort `high`, turn timeout `None`, compaction fallback 40 turns.
10. **The memento child is read-broad, write-narrow**: it reads any owner and branch (the ego's
    trajectory included), and offers no commit; the loop's `commit` act is the line's only writer.
    Chat is not mounted yet — the ego's own memento channel can chat with this line.
11. **A turn ends with exactly one explicit act, never the final message**: `commit(title, body)`
    is the deliverable — it writes the line and its note reaches the ego at the turn's end;
    `reply(title, body)` is a pending question — the task stays open and the loop waits. Neither
    is parsed from the last thing said. If neither is called, the loop nudges; the closures
    capture the run's output, so an act between tasks still speaks.
12. **The marker is an event, not a scan** — there is no periodic sweep over idle works. Runs push
    at the moment they conclude (`worker_pending` / `worker_committed` / `worker_incomplete`), and
    an idle work is simply history. A periodic "you have N idle works" aside was considered and
    rejected: it changes nothing in the world, and it turns `archive` from a judgment into
    clearing a reminder.

## Open questions

1. **Owner granularity** — one `worker` owner with path branches, or one owner per scope?
2. **One line per directory, or one per task?** Chosen: one stable line per directory.
3. **Review** — a second session forked from the creation anchor, readonly, op `review`. The
   lifecycle now supports it without a resume map; the policy is not built.
4. **Scope outside the project home** — allowed for worktrees; does the review path assume the
   main tree?
5. **Live-agent accumulation** — after `close`, a session that someone talks in stays registered
   in dsh until its provider unloads. No cap and no reaper; acceptable while runs are short and
   sessions few.
6. **Token-based compaction fallback** — the contract exposes turns, not tokens.
7. **The ego's own long-lived session** — this document does not change it; the fork-at-ask rule
   is for emanations.

## Verification (restart, then run this order)

1. `develop` a small task on a scratch dir → ask commit, `commit` (the deliverable output), then
   `idled`; a `reply` instead → `worker_pending` with `waiting="ego"` and a park.
2. Let the park expire with nobody talking → the run ends; the session is **archived**, the line
   stays; `ghost.emanations.worker` lists the work as `idle`.
3. `develop` the same target again → a **new** session (not the old one), forked at the new ask;
   the reminder says the earlier rounds are on the line, not in the conversation.
4. Talk to a run in the delta session while it is parked → the park clock keeps restarting; when
   the run ends it is closed but **not** archived, and the conversation continues as a bypass
   session (read-only, stamped).
5. `worker.archive(target)` → the run stops, the line is archived, the work disappears from the
   notice; `develop` the same directory again mints the same branch name.

## Not built

`review`; feature/skill/ground kinds; the deep/step loop; token-based compaction; a cap or reaper
for bypass-lingering sessions.
