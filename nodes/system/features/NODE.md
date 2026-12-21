---
name: 'features'
description: 'a features directory as a channel + a Dyson-shell view — each workstream is a shell panel coloured by status; the channel drives the same directory the CLI does'
category: system
singleton: false
exec:
  command: python
  args: main.py
---

The features node turns one features directory (default: the project's
`.ai_partners/features`) into two faces over the same surface:

- **channel** — the model's control surface. Verbs mirror `moss features`
  (`list`, `status`-style `get`, `stages`, `regressions`, `check`, `surface`,
  `create`, `set_status`) and call `ghoshell_moss.core.codex.features` directly —
  the CLI is only a shell around the core module.
- **web surface** — the human's view: a Dyson shell where each workstream is a
  shell panel (colour = status), the star is the workspace, the shell's bright arc
  is the completed fraction. Click a panel and the detail pane shows its
  FEATURE.md and directory files.

Pick the directory with `--dir <path>` (relative to the project home), or set
`MOSS_FEATURES_DIR`. The surface binds an ephemeral port by default — read its
`url` from the channel notice; `--port N` pins it.

Human moves on the page (select / confirm / set_status / create) reach the model
as signals; the page never writes — the model calls the verb.
