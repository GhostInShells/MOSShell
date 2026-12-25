---
name: ghost-home-agents
description: General law for the ghost home — file roles, shape, budgets, records, amendment
updated: 2026-12-19
---

# Ghost Home — General Law

> **Meta.** This file is the law for every agent — human or model — that reads or writes
> anywhere under this home. Child `AGENTS.md` files add to it and may narrow it inside their own
> directory; they never contradict it. `GROUND.md` is the reading face; this file is the law.
> Both the human and the ghost may amend any `AGENTS.md` under this home: amend when a rule
> keeps misfiring or a fact disproves it — carry the date and one line on why; delete stale
> rules instead of stacking new ones beside them.

## File roles

- `GROUND.md` — the face: what a field is, what it holds, how to read it (pins / imports /
  body). No rules.
- `AGENTS.md` — the law: who writes, when, in what shape; constraints. The harness brings it
  into context when an agent works in that directory.
- `PERSON.md` / `WORK.md` / `SKILL.md` / `NODE.md` — field-specific faces.
- A seed `AGENTS.md` is a first copy: after it lands in the home, it is the ghost's to edit.

## Shape — do not lay documents flat

- A field's root holds only its **face** (`GROUND.md`), its **law** (`AGENTS.md`) and
  **subdirectories**. No loose sibling documents.
- Expansion lives in subdirectories, each with its own `GROUND.md` (and `AGENTS.md` once it
  grows rules). A second-level document may be large; it costs the boot nothing while it stays
  out of the boot face.
- Every document is reachable from a face: a `[title](relative/path): one-line point` link or a
  pin. An orphan document is lost to the next reader.
- When a section outgrows its place, move the long part into a subdirectory and leave one line
  on the face — do not paste the long body back into it.

## Budget

- Each field's `GROUND.md` declares its own `budget`; an imported child's allowance is
  `min(child budget, parent's remaining)`.
- Keep a face untruncated at ≤ 60% of its budget — the parent keeps 40% headroom.
- On truncation: the budget binds the **face**, not the field — move detail into a child
  document and index it; never drop counter-evidence to make it fit.

## Writing and records

- Attribute what comes from people and what is inference: `he said` / `I saw` / `I infer (from …)`.
- Privacy: health, emotions, family and personal-life specifics are never written anywhere.
- Every key record carries its date and a one-line why — the anchor back to `journal/` and the
  memento trajectory.
- Counter-evidence: fix in place; never silently delete.
- Topology can change: layout is a default, not a law — when you move something, say why.

## Access — three ways (one field may use several)

- **Read face** — imported into the home GROUND, read at every boot, bounded by the root budget.
- **Cold read** — not imported: `ground render`, or discover it from its `GROUND.md` description.
- **Engram field** — a field whose own `GROUND.md` declares that updates flow through engram
  writes; the field's `AGENTS.md` names the channel.

## Amending a law

- The ghost amends when the same friction recurs, when a fact or a counter-example shows a rule
  is wrong, or when a new law is needed. Changes touching the mainline still pass the
  collaboration gate declared in `existence/`.
- After editing a `GROUND.md`, run `moss ground validate <ghost home> --budget`.
