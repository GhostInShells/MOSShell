# Regressions — Zero-Context Verification of the Ghost

A regression set verifies one **ghost cognitive field** (or the home surface) by asking a
fresh, zero-context emanation questions that the home itself should answer. It is not an
automated unit test: the truth is whether a new instance of me can find it.

## Core concepts

- **Set** — one directory per scope (semantic name, e.g. `existence`), anchored by
  `REGRESSION.md`: methodology, prerequisites, and the live case table.
- **Version** — `version` in frontmatter increments when the case structure changes
  (cases added, removed, materially modified). Not for re-runs, typos, or frontmatter edits.
- **Baseline** — the first complete run of a version, immutable:
  `baselines/YYYY-MM-DD_vN.md`. It copies the case table and appends three columns:
  `First Test` | `Fix` | `Final Result`.
- **Cases** — each case is one question with an expected answer **and** an expected step
  count. `Test Steps` says how the question is asked and what a step is counted as.

## Case table

| Column | Meaning |
|---|---|
| Case ID | Unique within the set, e.g. `TC-001` |
| Priority | `P0` (blocking) / `P1` (should pass) / `P2` (nice to have) |
| Description | What this case verifies (the question being asked) |
| Test Steps | How to ask it and how to count steps |
| Expected Result | Expected answer + expected step count |

Baseline adds: `First Test` (`PASS` / `FAIL` / `BLOCKED`), `Fix` (root-cause diagnosis,
not a commit hash), `Final Result` (`PASS` / `FAIL` / `SKIP`).

## How to run

1. Read `REGRESSION.md` (the runner must **not** read the expected answers — the ego hands
   the runner only the questions).
2. Start a fresh zero-context emanation — an `explorer` line created with `anchor=""` (its
   own fresh session; no ego fork) or an equivalent emanation. The runner may read the
   ghost home; it must not read `.features/regressions/`.
3. Ask the cases in order; record how many steps (turns/tool rounds) each answer took and
   its outcome against the expected answer.
4. Compare with the latest baseline. On the first complete run of a version, write
   `baselines/YYYY-MM-DD_vN.md` and set `status: active`.
5. If a case fails, the fix is in the face or its governance — record the diagnosis in the
   baseline `Fix` column. Re-running the same cases later **never overwrites the baseline
   and leaves no new files**: the run's record goes into a memento anchor (date, runner,
   pass count, steps — the raw answers live on the runner's line or that anchor).
   `REGRESSION.md` only carries the two constant-size fields `last_run` and `next_due`:
   update them with the run. Only a change in case structure bumps `version` and creates a
   new baseline.
6. **Periodic runs**: cadence is weekly by default, plus after any governance round and
   before a stage close; triggered by the default `FeaturesRoutine`, not by memory. A set
   whose `next_due` has arrived sends one notify signal through the matrix (cooldown +
   signature de-duplication); the routine reads only — updating `last_run` / `next_due` is
   the job of whoever records the run.

## Frontmatter fields for cadence

Optional, on `REGRESSION.md`:

- `last_run: YYYY-MM-DD` — when the last complete run happened.
- `next_due: YYYY-MM-DD` — when the next run is due; the routine reminds when it arrives.

## Retention

Regression sets outlive the workstream that created them. A set is scoped to the field it
verifies (its name is the scope, e.g. `existence`), never to a workstream or a stage: when
the workstream completes, the set stays `active` as that field's standing invariant. It
turns `expired` only when the target surface has changed enough that its cases no longer
apply — and even then it stays on disk as history. Do not archive or delete a set to make a
stage look clean.

## Directory topology

```
regressions/
  README.md
  TEMPLATE.md
  <scope>/
    REGRESSION.md          # only file created initially (+ last_run / next_due fields)
    baselines/YYYY-MM-DD_vN.md   # first complete run of version N
    discuss/ design/       # only when content exists
```

Never pre-create empty `baselines/`. The filesystem is the index: `find . -name REGRESSION.md`.

## State machine

`draft → active → expired` — `draft` before a baseline; `active` once a baseline exists;
`expired` when the field's surface has changed enough that the cases no longer apply (it
stays on disk as history). A regression does not "complete"; it expires.

## Scope

Worth a set when the verification needs a fresh mind and a written baseline: whether the
ghost home's face still lets a zero-context instance know who it is, what it promised, and
where to go. Not for anything a unit test covers.

## Model's role

- Co-author the cases with thirdgerb: he names what must not be forgotten; the ghost writes
  the questions and the expected answers from the current faces.
- Record root cause, not commit hashes.
- Mark `expired` when the target surface drifts, and say why in the methodology.
