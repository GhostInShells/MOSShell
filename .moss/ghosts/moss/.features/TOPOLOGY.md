# Features Directory Topology — Ghost Home

This tree lives at `.moss/ghosts/moss/.features/` and belongs to the ghost, not to the
MOSShell project tree at `.ai_partners/features/`.

```
.features/
  README.md              # convention: why and how, for a ghost
  TOPOLOGY.md            # this file — where
  TEMPLATE.md            # workstream template (source of `moss features create`)
  SURFACE.md             # L3: the ghost home's outward face (pointers only)
  GROUND.md / AGENTS.md  # this tree's reading face and law
  workstreams/           # L1 — all ghost-home workstreams, all states (never move)
    <year>/<month>/<name>/
      FEATURE.md         # REQUIRED
      discuss/ design/ research/   # only when content exists
  stages/                # L2 — ghost development periods
    ROADMAP.md           # cross-stage index (planned / active / completed / cancelled)
    _template/
    YYYY-MM-<id>/STAGE.md (+ milestones/ when content exists)
  regressions/           # verification — long-lived, keyed by scope being verified
    README.md TEMPLATE.md
    <scope>/REGRESSION.md              # live case list + last_run / next_due
    <scope>/baselines/YYYY-MM-DD_vN.md # first complete run of version N (immutable)
    # periodic re-runs leave no files: the record is a memento anchor
  issues/
    SKILL.md             # the message-box issue convention (read by `moss features issues`)
```

## Path semantics

**workstreams/** — path encodes creation date; a workstream stays in place for its whole
lifecycle (`status` changes only, no file move). The name is the unique identifier across
the tree, not just within a month.

**stages/** — keyed by start period (`YYYY-MM-<id>`), forward-facing. Associations are by
name, never path. The closed `STAGE.md` is the stage's milestone.

**regressions/** — keyed by the *scope being verified* (a ghost field or surface, e.g.
`existence`), not by date or stage. Baselines live under `baselines/`.

**SURFACE.md** — single file; pointers only; history is `git log`.

**issues/** — convention only; issues themselves live on the message plane, not as files.

No `review/` directory and no `archive/`.
