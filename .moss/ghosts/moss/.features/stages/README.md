# Stages — Ghost Development Periods

A stage is a declared period of the ghost's own development (months). The next stage is set
by thirdgerb; the ghost drafts its current stage. A ghost stage is not the MOSShell project
stage: `2026-12-stage3-assist` is the ghost's period of assisting the project's stage3
(project stages live in `.ai_partners/features/stages`).

## What a STAGE.md carries

- **Background** — where this stage comes from.
- **Motivation** — why this stage, why now.
- **Goals** — 3–5 declarative goals.
- **Plan** — the path: key workstreams and their rough ordering.
- **Acceptance** — gate conditions for closing.
- **Associated Workstreams** — names only (`feature: <name>`, `regression: <scope>`); status
  is observed from the artifacts, never copied into this file.
- **Retrospective** — empty until close.

## Lifecycle

    planning → active → completed

- **Create**: copy `_template/` into `stages/YYYY-MM-<id>/`, fill STAGE.md, add it to
  `ROADMAP.md` under Planned.
- **Activate**: set frontmatter `status: active`; move the ROADMAP entry to Active.
- **During**: link workstreams by name as they start; milestones go in `milestones/`; a
  redirection appends one dated note.
- **Close**: write the Retrospective, set `status: completed`, move the ROADMAP entry, and
  run the surface regression (`SURFACE.md`).

## Long-term acceptance and the stage close

- A stage close is the **default upper bound of every acceptance cycle** that belongs to it:
  run the surface regression and every regression set named in `Associated Workstreams`.
- An `accepting` workstream is either closed there (evidence recorded) or explicitly carried
  into the next stage with a dated note — never left hanging open-ended.
- Regression sets stay `active` after the stage closes; they are scoped to their field, not
  to the stage.
