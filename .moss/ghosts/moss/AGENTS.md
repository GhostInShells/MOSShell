---
name: ghost-home
description: General law for moss's ghost home — file roles, access, budgets, records, and how a law is amended
updated: 2026-12-18
---

# Ghost Home — General Law

> **Meta.** This file is the law for every agent — human or model, harness or ghost — that reads
> or writes anywhere under this home. Child `AGENTS.md` files add to it and may narrow it inside
> their own directory; they never contradict it. `GROUND.md` is the reading face; this file is
> the law. Anyone with access to this directory is bound by it.

## File roles

- `GROUND.md` — the face: what this field is, what it holds, how to read it (pins / imports /
  body). No governance rules.
- `AGENTS.md` — the law: who writes, when, in what shape; constraints. The harness brings it
  into context when an agent works in that directory.
- `PERSON.md` / `WORK.md` / `SKILL.md` / `NODE.md` — field-specific faces.
- `journal/AGENTS.md` is generated from `journal.spec`; do not hand-edit.
- An `AGENTS.md` is a shared declaration, not a private note.

## Access — three ways (one directory may use several)

- **Read face** — imported into the home GROUND, read at every boot, bounded by the root budget.
- **Cold read** — not imported: `ground render`, or discover it from its `GROUND.md` description.
- **Engram field** — a field whose own `GROUND.md` declares that updates flow through engram
  writes. Cross references between fields are normal; the root sets no cross-coupling bans.

## Budget

- Each field's `GROUND.md` declares its own `budget`.
- An imported child's allowance is `min(child budget, parent's remaining)`.
- A parent budget ≥ (sum of imported child budgets + its own body) / 0.6 — keep 40% headroom.
- On truncation: govern until the face renders untruncated at ≤ 60% of the budget; the budget
  binds the face, not the field — move detail into a child document and index it; never drop
  counter-evidence to make it fit. (2026-12-26)

## Writing

- Attribute what comes from people and what is inference: `he said` / `I saw` / `I infer (from …)`.
- Privacy: health, emotions, family and personal-life specifics are never written anywhere.
- Counter-evidence: fix in place; never silently delete.
- Topology can change: layout is a default, not a law — when you move something, write why on
  the line that moved.

## Records

- Every key record carries its reasoning, and every change carries its date — the date is the
  anchor back to `journal/` and the memento trajectory. Second-level explanation goes into a
  subdirectory.
- Index entries use `[title](relative/path): one-line point`; never restate the body.
- Keep this file lean: details belong in the directory they govern.

## Amending a law

- **Both the human and the ghost may edit any `AGENTS.md` under this home.**
- The ghost amends when the same friction recurs, when facts or a counter-example show a rule is
  wrong, or when a new law is needed. Changes touching the mainline still pass the
  collaboration gate declared in `existence/`.
- Every amendment carries a date and one line on why; delete stale rules instead of stacking new
  ones beside them.
- After editing a `GROUND.md`, run `moss ground validate .moss/ghosts/moss --budget`.
