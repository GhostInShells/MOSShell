---
name: worker
description: The worker emanation — a parallel developer bound to one directory, with one improvement line per scope
---

# worker

> **Status:** prototype built 2026-12-03 (D03 night), **unratified**. This is the basis for the
> morning review, not a decision record. The code is
> `src/ghoshell_moss/ghosts/dolores/emanation/kinds/worker.py`; the workstream's `FEATURE.md`
> remains the index.

## What it is

**A worker is a forked ego session bound to one directory, whose rounds are committed as one
improvement line per directory.**

The four things stay distinct (the D03 clarification):

- the **emanation** — the fork from the ego at a step edge, with the source coordinate named in
  its reminder;
- the **loop** — one run, which may open more than one dsh session over its life (review is the
  planned second one);
- the **dsh session** — one transport: created on enter, archived on exit;
- the **memento branch** — the *improvement trajectory of the scope*, keyed by the absolute
  path, outliving every loop that touches it.

So one loop can own several sessions, and one branch outlives every loop.

## What landed

- `emanation/kinds/worker.py` — `WorkerEmanation` (declaration), `WorkerModule` (custody +
  `develop`), `WorkerLoop` (multi-round, park, commit), `WorkerConfig`.
- The loop's body is a gated main channel: `journal` / `ground` / `memento` are virtual children,
  closed until mounted; the memento child's description carries the line, owner and commit count
  generated at session creation.
- `DshEmanationSession` now accepts `channels` and `epoch_context`; `_Body` registers epoch
  providers *before* its first `new_epoch`, so the first frame already carries the motive.
- `MementoControl.commit` accepts caller metadata and an **explicit anchor**; the control's
  `ref` / `prev_turn` always win, but the caller may supply the span for one commit.
- `MementoControl.ensure_branch` checks the **active** pointer only: an archived line is
  readable by name but is not the line being ensured, so a new task revives the name.
- The journal child is the ego's own channel, unchanged: one journal, one instruction.
- `new_shell_main_channel` accepts `gate`.
- Shipped aggregate: `kinds/openbox.py` now exports `worker`, so every ghost home that
  star-imports it discovers the kind at boot with no ghost-side change.
- Tests: 24 in `emanations/test_worker.py` (scope rules, relative branch identity and
  cross-host stability, ego-anchored ask, line create/archive/revive, ask/answer notes, answer
  parsing, create-or-feed routing, state notice, gated body assembly, shipped declaration), plus
  an explicit-anchor test in memento-control. The dolores suite is 520 passed.

## Decisions made alone (我推 — attack them)

1. **Owner `worker`, one branch per scope** — not one owner per directory. The branch list stays
   the registry of directories whose history has not been archived; the owner count stays small.
2. **Branch name** `worker-<basename>-<sha1(relative scope key)[:8]>`, where the key is the
   directory's path **relative to the project home** (POSIX form; a worktree keeps `../foo`).
   The branch **description** is `worker improvements: <absolute path>` for the local eye.
   A copied project on another OS keeps the same relative layout, so the same directory keeps its
   line; an absolute path would mint a new line per host.
3. **Instance name** `<basename>-<hash4>` from the same relative key, address `worker/<name>`.
   The ego normally does not need it: `develop` addresses work by target.
4. **Target rules**: must be an existing directory; never `/`, the project root, or the ghost
   home; two live scopes may not overlap (parent/child conflict). A target **outside**
   `project_home` is allowed — a worktree is the normal case, and dsh bounds the session by its
   cwd.
5. **One round = one turn in the same dsh session.** `review` is not built; the loop shape
   (a method that can open another session) is left open for it.
6. **Every round writes two commits, both anchored**: the **ask** (`op task`) at the round's
   start, anchored to **the ego turn that proposed it** (`(turn-1, turn]` in the ego session);
   then the **answer** (`op dev`), anchored to the worker's own span. `read` / `chat` on the ask
   therefore reach the conversation that framed the task — a long directory history still answers
   "how was this asked". The line alternates ego refs and worker refs by design.
7. **The motive is an epoch bucket**, not only a reminder: task, scope, round and line are
   re-delivered after every compaction.
8. **Parking**: after a round, if no task is queued, emit `idled` and wait up to 300 s. A
   `develop` on the same target feeds the parked loop; a timeout ends the loop. The next
   `develop` forks a fresh session from the ego's current edge; the branch continues.
9. **Session defaults**: effort `high`, turn timeout `None`, compaction fallback 40 turns
   (turn-based; the current contract has no token-budget knob).
10. **The memento child is read-only** (`commit`/`chat`/`branch_admin` off); the loop is the only
    writer. `read` is bound through the plugin's session-span read route.
11. **Non-final assistant messages are relayed as progress** (`worker_step`); the final answer
    must be one `<worker_answer><title/><body/></worker_answer>` container. Prose falls back to
    first-line title + rest; an empty answer is named after the round.
12. **`state_notice()` is the loop's self-description** in the worker channel's warm face:
    `progress · round N @ coord — scope; line ...`, or `idled · parked up to Ns — ...`.
13. **The line exists at definition**: `develop` ensures the branch before starting the loop, and
    the worker channel's notice lists every active line (owner, name, absolute scope). Archiving
    is manual; the next `develop` creates the name again.
14. **The message protocol carries the memento address**: `<worker_task>` and `<worker_round>`
    carry `owner` / `line` / `coord` (plus `ask` on the round), so the conversation itself says
    where the ask and the answer live.

## Open questions

1. **Owner granularity** — one `worker` owner with path branches, or one owner per scope? I chose
   the former; per-scope owners would isolate histories but make cross-owner reads heavier.
2. **Directory history: one line, or one line per task?** I chose one stable line per directory,
   with named forks available from a point. The archive/revive semantics are cleanest this way.
3. **Review** — same loop, a new session forked from the *creation anchor*, context = task +
   final answers, readonly, op `review`. On by default for feature-shaped work, off for ordinary
   workers? Not built.
4. **Scope outside the project home** — allowed tonight for worktrees. Does the ego's review
   path assume the main tree?
5. **Concurrency cap** — parked workers hold live dsh sessions. No cap exists.
6. **Token-based compaction fallback** — the session contract exposes turns, not tokens. A real
   token trigger needs a usage read plus a session config field.
7. **Feature as a preset** — `feature="name"` should inject the FEATURE.md into the motive and
   turn on auto-review; not built.

## Morning check

1. **Restart the ghost** → `ghost.emanations.worker` should appear; if not, check the discovery
   log for `emanation kind 'worker' failed to build` (the factory resolves
   `DshConnection` / `DoloresContext` / `DoloresJournal` / `DoloresMementoManager` /
   `DoloresConfigStore` / `EgoState` — all published before the manager is entered).
2. `worker.develop(target=<a worktree or scratch dir>, task=<a small real task>)` → the line is
   created at definition (the notice should show it), the ask commits (`1-1`, `op task`) with the
   **ego's** ref, assistant messages stream as `worker_step`, then the answer commits (`1-2`,
   `op dev`) with the worker's ref after `<worker_answer>`.
3. `ghost.memento.read("1-1", owner="worker")` → the ego turn that proposed the task;
   `chat("1-1", ...)` should work too. `read("1-2")` → the worker's round.
4. Feed a second task while it is parked → same session, a second ask/answer pair, no new fork.
5. Let the park expire → the next `develop` forks a fresh session; the branch continues.
6. Archive the line, then `develop` the same directory again → the same branch name returns.

## Not built

`review`; feature/skill/ground kinds; the deep/step loop; token-based compaction; a cap on parked
sessions.
