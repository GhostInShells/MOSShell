---
name: nodes-agents
description: Law for the ghost's own nodes — human-machine interaction surfaces
updated: 2026-12-18
---

# Nodes — Law

> **Meta.** Law for `nodes/`; adds to the ghost home general law. Everyone with access is bound;
> the human and the ghost may both amend it (amend when a rule keeps misfiring or a fact
> disproves it — carry the date and one line on why).

**What this is.** Ghost-specific nodes: interaction surfaces where the human (and the ghost)
can see and feel how the ghost behaves. Not the project's general node packages — those live
under the repository's `nodes/`.

## Structure (second level)

- One node per directory: `<name>/`, with its manifest `NODE.md` and its code/assets beside it.
- **Every node starts with its own `NODE.md`** (name / description / category / exec / how to
  run). Add a `GROUND.md` when the node has a surface worth rendering (what it shows, its views,
  controls); add an `AGENTS.md` when a node grows its own rules (data, privacy, ownership).
- Node-local data (`runtime/`, logs, sessions) stays local — each node ignores its own runtime
  data via `.gitignore`. Do not commit runtime artifacts.
- How a node is launched is declared in its `NODE.md` (`matrix.nodes:run` target + arguments);
  an alias is only a promise of the running process, never a path.

## Ownership and change

- The ghost owns these nodes; they travel with the ghost home in git.
- Update channel: direct edits; the trail is git history (with dated, reasoned commits per the
  ghost home general law).
- A node that becomes generally useful to other ghosts is a candidate to move to the project's
  `nodes/` and be documented there; keep this directory for ghost-specific/interaction surfaces.
