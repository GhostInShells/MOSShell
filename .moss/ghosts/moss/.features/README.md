# Features — the Ghost's Development System

This directory is the ghost's own features tree: a development-documentation system for
**the ghost itself** — its home fields, its mechanisms, its stage roadmap. It is *not* the
MOSShell code project's tree (that one lives at `.ai_partners/features`); the two are
siblings under the same convention, with different subjects.

Unlike the project tree, a ghost's growth is not pure code and is rarely verifiable at the
moment of writing: a hanging feature here is a **long-term IR-SI self-reflection** — a
narrow, living contract that keeps asking whether the ghost still is what it said, rather
than a ticket that closes when the patch lands.

The ghost home's files are the truth; this tree is context and decisions; git is the
witness. Use the CLI with an explicit dir — discovery from the repository root finds the
project tree first:

    moss features --dir .moss/ghosts/moss/.features list
    moss features --dir .moss/ghosts/moss/.features create <name>

## What is recorded where

- **workstreams/** — L1: one ghost-home capability iteration (days–weeks): home
  governance, nodes, cap, emanations, agents. Same schema and lifecycle as the general
  convention: `workstreams/YYYY/MM/<name>/FEATURE.md`; `moss features create` writes it.
  A ghost workstream is warranted only when all hold: fact-based; verifiable over time;
  decision motivation matters; lives in git; acceptance cycle longer than one turn.
  Purely ghost-led work (a work, a reading, a knowledge field) follows its own directory's
  law instead — not a workstream.
- **stages/** — L2: the ghost's own development stages (months). Current stage = assist
  MOSShell stage3 (`stages/ROADMAP.md`). The next stage is set by thirdgerb. A stage
  names goals and acceptance, and lists associated workstreams/regressions **by name**.
- **SURFACE.md** — L3: the ghost home's outward face, pointers only. What a first-contact
  zero-context reader (model or human) must find; checked at stage close.
- **regressions/** — orthogonal verification: question-set baselines for a ghost cognitive
  field, run by a fresh zero-context emanation. See `regressions/README.md`.
- **issues/** — the outside world knocking. The ghost has no external tracker:
  `issues/SKILL.md` states the message-box issue convention, read by
  `moss features issues --dir .moss/ghosts/moss/.features`.
- No `review/` directory: the zero-context check for a ghost is the regression run itself.

## Delivery is not acceptance — the long-term acceptance cycle

Writing the change and running a test once is **delivery**, not acceptance. A ghost's
change touches faces, habits and memory, so it is accepted only when it has held under a
long-term acceptance cycle:

- **Status**: `in-progress` (building) → **`accepting`** (delivered; under observation) →
  `completed` (accepted; attention released). A failure during the cycle sends it back to
  `in-progress`.
- **The Acceptance section says**: the delivery; the acceptance strategy (point check,
  zero-context regression, real-usage window — mechanism work needs at least one
  regression set); the regression set(s); the cadence and window; the exit condition (an
  observable fact: e.g. two consecutive passing runs a week apart and one real restart
  with no counter-evidence); and the failure path.
- **An acceptance cycle always ends.** Exits are explicit and recorded with evidence
  (baseline/run file + date). The default upper bound is the associated stage's close: the
  stage's surface regression is the checkpoint; any still-accepting workstream is either
  closed there or explicitly carried into the next stage with a dated note. There is no
  open-ended `accepting` — that would be unaccounted attention debt.
- **Regressions outlive the cycle.** A regression set is scoped by the field it verifies,
  not by the workstream or the stage; after the workstream completes, the set stays
  `active` as the standing invariant of that field. It turns `expired` only when the
  target surface has changed enough that its cases no longer apply — and even then it stays
  on disk as history.
- **Periodic runs are a Routine, not a memory** (D52: discipline belongs to a Routine):
  the default `FeaturesRoutine` mounts with the ego, hangs the features stats as a warm
  notice (workstreams by status, active stage, regression due/next), and sends one notify
  when a set's `next_due` arrives. The default cadence is weekly, plus after any
  governance round and before a stage close. Re-runs leave no files — the record is a
  memento anchor and the two fields `last_run` / `next_due` on the set; only a change in
  case structure bumps the version and creates a new baseline.

## Rules that carry from the general convention

- Write for the next incarnation: a different, zero-context model instance should be able to
  take over by reading `FEATURE.md` and exploring the facts.
- Record motivation, the decisions chosen and the alternatives rejected, exploration dead
  ends, and non-obvious methods. Not a restatement of facts, not a task log.
- Reverse-lookup before changing a file that carries design weight: `git log -- <file>`,
  then read the `FEATURE.md` it names.
- Update after meaningful work; status changes are frontmatter-only; the closing commit
  carries `status: completed` (`moss features set-status --dir ...`).
- `completed` asserts the motivation is satisfied and attention can be released; cut scope is
  recorded scope.

## Lifecycle

    draft → in-progress → accepting → completed
      ↓         ↓  ↑ resume     ↑ reopen on failure
      └──── parked / dropped

    stage: planning → active → completed
    regression: draft → active → expired
