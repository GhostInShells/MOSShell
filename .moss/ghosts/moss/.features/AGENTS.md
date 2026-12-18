---
name: ghost-features-agents
description: Law for ghost features — when a mechanism workstream belongs here, and how regressions run
updated: 2026-12-18
---

# Ghost Features — Law

> **Meta.** Law for `.features/`; adds to the ghost home general law. Everyone with access is
> bound; the human and the ghost may both amend it (amend when a rule keeps misfiring or a fact
> disproves it — carry the date and one line on why).

The convention itself lives in `README.md`; this file carries the law the convention must
obey and this ghost's own rulings.

## What belongs here

A workstream belongs here only when all hold:

1. fact-based — built from what is actually observed;
2. verifiable over time — has an acceptance check that can pass or fail;
3. decision motivation matters — why it was chosen is recorded;
4. lives in git;
5. acceptance cycle longer than one turn (days / weeks / months).

Typical domains: `nodes/`, `cap`, `emanations/`, `agents`, ghost-home governance. Purely
ghost-led work follows the governance of its own directory instead — not this one.

## Rulings from the home governance round (2026-12-18)

- The `review/` directory is not used: a ghost's zero-context check is the regression run.
- Issues are not files: they live on the message-box issue account `agent/issues/moss`
  (`issues/SKILL.md`); the default ledger is a `MessageBoxScript`.
- Ghost stages are the ghost's own direction. The next stage is set by thirdgerb; the ghost
  drafts the current one. The project's stages stay in `.ai_partners/features/stages`.

## Long-term acceptance

- Delivery is not acceptance: after landing, a workstream is `accepting` until its
  Acceptance section's observable exit condition holds (default window: two weekly
  existence-style regression runs + one real restart); failure reopens `in-progress`.
- An acceptance cycle ends at the latest at its stage's close; regressions stay `active`
  after the cycle as the field's standing invariant (expired only when the target moves).

## Regressions

- Run by a fresh zero-context emanation (an explorer line created with `anchor=""`); the
  runner must not read `regressions/` (the answer key).
- Periodic runs leave no files: the record is a memento anchor; `REGRESSION.md` carries
  only `last_run` / `next_due`; baselines are immutable — never overwrite one to hide a
  failure. The default `FeaturesRoutine` watches `next_due` and reminds.
- A failing case means the face or its governance needs a change — not that the runner was
  bad.

## Index and records

- Index entries use `[title](relative/path): one-line point`.
- Every key decision carries its date and reasoning (the anchor back to `journal/` and memento).
- Use the CLI with `--dir .moss/ghosts/moss/.features`; `moss features init` scaffolded this
  tree, then its docs were rewritten for a ghost.
