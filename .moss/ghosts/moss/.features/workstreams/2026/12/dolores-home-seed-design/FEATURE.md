---
title: Dolores Home Seed Design
status: accepting
status_note: >-
  Delivered 2026-12-18; existence regression v1 baseline PASS 6/6 (5 rounds). Acceptance
  window: two weekly runs + one real restart, and thirdgerb's inception review.
priority: P1
created: 2026-12-18
updated: 2026-12-18
depends: []
milestone:
description: >-
  Govern the ghost home's fields (GROUND/AGENTS, existence, nodes, .features) and seed them
  for every Dolores ghost; measure the result with a zero-context existence regression.
---

# Dolores Home Seed Design

## Motivation

The ghost home had been patched organically: GROUND bodies still carried governance prose,
`existence` used `@`-includes and file pins instead of a single face, `nodes/` and
`.features/` had no governance, and AGENTS.md was written in mixed Chinese prose. On
2026-12-18 thirdgerb listed eight problems and a three-level goals proposal
(`.features`); this workstream carries that round, records the decisions, and lands them in
the ghost home and in the Dolores seed.

Working notes live in `discuss/2026-12-18-home-governance-round.md`.

## Acceptance

- **Delivery** — the home governance round is landed: root GROUND is navigation only;
  every AGENTS.md is English with a meta declaration and an "Amending a law" clause;
  `existence` is one face with linked subdocs; `nodes/` and `.features/` have GROUND +
  AGENTS; the seed carries only `.features/GROUND.md` (which points at `moss features
  init`); the earlier desk template fix is commit `ee9157c2`.
- **Acceptance strategy** — zero-context regression (primary) + real-usage window over the
  next week of use and a restart.
- **Regression set(s)** — `existence` v1; baseline
  `regressions/existence/baselines/2026-12-18_v1.md` (2026-12-18: PASS 6/6, 5 tool
  rounds total).
- **Cadence & window** — weekly re-runs (record in memento, update `last_run` / `next_due`
  on the set; the default `FeaturesRoutine` reminds when `next_due` arrives), plus after any
  governance round and before the stage close; window = the next two weekly runs (≥ 7 days
  apart) and one real restart.
- **Exit condition** — two consecutive passing runs of `existence` v1 a week apart, one
  real restart showing the current faces, and no counter-evidence in thirdgerb's usage;
  then set `status: completed`.
- **Failure path** — reopen `in-progress`; fix the face or its governance (not the
  question), record the diagnosis in the run file; bump the set's version only if the case
  structure changes.
- **Review** — thirdgerb's review and the inception alignment are recorded in the closing
  commit.

## Design Index

- discussion record: `discuss/2026-12-18-home-governance-round.md`
- convention: `.features/README.md`, `TOPOLOGY.md`, `SURFACE.md`, `AGENTS.md`

## Key Decisions

1. **Law vs face.** `GROUND.md` is the reading face (navigation, pins, imports, body) and
   carries no governance; `AGENTS.md` is the law. Every AGENTS.md is in English, opens with
   a meta declaration (who is bound, hierarchy vs child AGENTS), and ends with "Amending a
   law" — the human and the ghost may both edit; every amendment carries a date and why.
2. **Root GROUND is navigation only.** The old "记录纪律" moved out to the fields that own
   it. General law kept only: key records carry reasoning; dates anchor to journal/memento;
   index entries use `[title](relative/path): one-line point`.
3. **One field declares its own update channel.** The previous cross-coupling bans ("skills
   / works don't use engram", the engram whitelist in root AGENTS) were removed. Each
   GROUND says how it is updated: `people` and `world` are engram fields; `skills`, `works`
   and `nodes` are direct edits with git as the trail; `existence` is direct with dated
   anchors.
4. **existence is one document + linked subdirs.** The face expands identity / purpose /
   values / style(core) / commitments(active) / conditions inline; long versions live in
   `identity/timeline.md`, `style/{commit-consensus,interaction-rhythm,body}.md`,
   `commitments/D01.md`. `@`-includes and file pins were dropped (one `ls` pin lists the
   linked docs). Body/shell understanding merged into style (`style/body.md`).
5. **nodes/** is the ghost's own interaction-node space: GROUND (frontmatter pin over
   `*/NODE.md`) + AGENTS (one node per dir, NODE.md required, runtime data ignored, when
   to add node-level GROUND/AGENTS).
6. **.features is the real `moss features` convention, rewritten for a ghost.** Scaffolded
   with `moss features init --dir .moss/ghosts/moss/.features`; `README.md`, `TOPOLOGY.md`,
   `SURFACE.md`, `TEMPLATE.md`, stages and regressions docs were then rewritten for the
   ghost (the project texts describe a code product). `review/` was dropped — the
   zero-context check is the regression run. Seed: only `stubs/.features/GROUND.md`, telling
   the ghost to run `moss features init` and pointing at moss's home as the live example.
7. **Three levels.** `stages/` = the ghost's own direction (current:
   `2026-12-stage3-assist`); workstreams only for criteria-holding ghost-home mechanism
   work; regressions = question sets run by a fresh zero-context emanation
   (`explorer` created with `anchor=""`), baseline per version.
8. **Issues are not files.** The ghost has no external tracker: issues route to a
   message-box issue account `agent/issues/moss`, kept by a default `MessageBoxScript`
   ledger (chosen shape; not yet built — tracked here as an open item). Convention:
   `.features/issues/SKILL.md`.
9. **Language boundary.** AGENTS.md in English; GROUND bodies keep Chinese (the ghost's own
   voice) except the new `.features` convention docs which are English like features
   elsewhere.
10. **Desk seed fix (same day, commit ee9157c2).** The explorer no longer seeds a
    `GROUND.md` into a fresh desk; the desk wakes in the `explorer-desk` template, and a
    template face at a position without its own ground targets the position itself
    (`name="template render"`).
11. **Delivery is not acceptance.** Ghost growth is not pure code and rarely verifiable at
    once, so a hanging feature is a long-term IR-SI self-reflection. After landing a
    workstream enters `accepting`: its Acceptance section names delivery, strategy,
    regression set(s), cadence and window, an observable exit condition (default: two
    weekly regression runs a week apart + one real restart), and the failure path. The
    cycle ends at latest at the stage close; regression sets stay `active` after the cycle
    as the field's standing invariant, and periodic runs are triggered by a Routine (D52)
    and recorded under `runs/` without overwriting the baseline.

## Exploration paths

- `findings.md` on an explorer desk was never a mechanism requirement — it was the ego's own
  direction wording. The template now states the rule: nothing to record → just answer;
  something to keep → write the desk's `GROUND.md`.
- The ground "render table" vocabulary (`table=` attribute, `_resolve_table`, SPEC §6.7)
  was a leftover from an earlier design; it was renamed to template everywhere.
- Template discovery reads only `<home>/.grounds/`; stubs are a seed source, never a
  render-time fallback. The missing `.grounds/` in the live home was why the desk template
  never rendered; fixed by bumping the stub VERSION (0.1.0-dev6).

## Methods

- Validate budgets with `moss ground validate .moss/ghosts/moss --budget`; measure fields
  with `render_and_measure`.
- Run `moss features ... --dir .moss/ghosts/moss/.features` explicitly — from the repo root,
  discovery finds the project tree (`.ai_partners/features`) first.
- The regression runner is blind: the ego gives it only the questions; it must not read
  `.features/regressions/`.

## Implementation Notes

- `existence` face renders 2290 content chars under a 7000 budget; root renders 3643 / 16000
  with no truncation.
- `journal/AGENTS.md` is generated from `journal.spec`; not hand-edited.
- Open item: implement the default `agent/issues/moss` `MessageBoxScript` ledger.
