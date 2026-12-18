# 2026-12-18 — Ghost home governance round

Scribe record of the discussion between thirdgerb and moss before the home rewrite.
Conclusions live in `../FEATURE.md`; this file keeps the arguments.

## thirdgerb's eight points

1. **AGENTS.md is a public declaration.** Any agent with access to the directory should find
   its meta declaration (what the file is, whom it binds, hierarchy, amendment).
2. **AGENTS.md in English.** Mixed English-flavoured Chinese reads awkward as a prompt; the
   law goes in English.
3. **The ghost may edit AGENTS.md.** Root AGENTS must say so; every field's AGENTS needs a
   short statement of when it may be amended.
4. **"Engram fields don't count" is a cross-coupling defence.** Cross-dependencies are
   legitimate (a ground may declare it is updated via engram); the defence is weird because
   the reading face may not even see it. Remove the bans; let each field declare.
5. **existence's linked-pin style is not the best governance.** GROUND.md's own body should
   expand the first-level sections inline (identity, purpose, …), with subdirectories
   holding linked documents; folded pins are never read, `@`-includes cost budget and are
   no better than one document.
6. **`nodes/` needs declarations and second-level governance.** At least an AGENTS.md —
   ghost-specific nodes used for human-machine interaction; future introspection GUI will
   start from there.
7. **Root GROUND's discipline should be field-specific**, not on the home surface. Keep one
   general law: key records carry reasoning, dates are the anchor back to journal/memento,
   second-level detail goes in subdirs (index style from `.ai_partners/CLAUDE.md`).
8. **Body/shell understanding can merge into style** rather than being a separate file.

## Three-level goals proposal

- Seed `.features/` in the ghost home: ghost stage roadmap, mechanism workstreams, and
  regression baselines. Current stage: assist MOSShell stage3 (concurrent-mind, agent
  swarm, runtime self-iteration IR-SI, closing stage3 with it). Next stage: thirdgerb holds
  it (out-of-box capabilities, world cognition, creativity, body control, industry/era
  observation).
- Workstream admission: only ghost-home mechanism capability work that is fact-based,
  verifiable over time, motivation-bearing, in git, with an acceptance cycle longer than a
  single turn (days/weeks/months). Ghost-led project work follows its own directory's law.
- Regressions exist and the first one (existence) must be run in this round, recorded, and
  only then is the round committed.

## Corrections during execution

- **features scaffold must come from the CLI.** The first pass hand-wrote `.features/`
  files; thirdgerb caught it: `moss features init` gives README, TOPOLOGY, SURFACE,
  ROADMAP, templates, regressions, review, etc. And the copied project docs must be
  *rewritten for a ghost* — not copied as seed; the seed carries only
  `.features/GROUND.md` telling the ghost to run `moss features init`.
- **`review/` can be dropped**; a ghost's zero-context check is the regression run.
- **Issues via message box.** Proposed: an issue account on the message box, default
  implementation as a `MessageBoxScript`.

## Process agreed

Discussion → this governance round → thirdgerb writes the inception draft → one review
pass together → dedupe and align terminology → commit.
