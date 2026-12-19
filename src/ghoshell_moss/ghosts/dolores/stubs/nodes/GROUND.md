---
name: nodes
description: the ghost's own nodes — human–machine interaction surfaces, where the ghost's behaviour becomes visible
budget: 500
pins:
- label: nodes
  verb: frontmatter
  arguments:
    path: "*/NODE.md"
    keys: [name, description]
    limit: 30
  description: The nodes this home holds (each NODE.md's name and one line)
---

# Nodes

This directory holds the ghost's **own nodes**: interaction surfaces where the human can see
and feel how the ghost behaves. One directory per node `<name>/`, with `NODE.md` as its manifest
(name / description / category / exec / how to run); code, pages and tests live beside it.

Nothing here yet. Governance and how to run: `AGENTS.md`.
