---
name: 'features'
description: 'a features directory as a channel + a content-first web view — workstream list, detail with rendered FEATURE.md, filters, and a Dyson shell as auxiliary overview; the channel drives the same directory the CLI does'
category: system
singleton: false
exec:
  command: python
  args: main.py
---

The features node turns one features directory (default: the project's
`.ai_partners/features`) into two faces over the same surface:

- **channel** — the model's control surface. Verbs mirror `moss features`
  (`list`, `status`-style `get`, `read`, `stages`, `regressions`, `check`,
  `surface`, `create`, `set_status`) and call
  `ghoshell_moss.core.codex.features` directly — the CLI is only a shell around
  the core module. `show(name, file="FEATURE.md")` points the web page at one
  workstream (selects it and renders that file).
- **web surface** — the human's view: a workstream list (status / priority /
  month filters, search, sort) beside a detail pane that renders the selected
  FEATURE.md (or any file in its directory) as markdown; the overview carries a
  small Dyson shell as an auxiliary map, plus stages and regressions.

Pick the directory with `--dir <path>` (relative to the project home), or set
`MOSS_FEATURES_DIR`. The surface binds an ephemeral port by default — read its
`url` from the channel notice; `--port N` pins it.

Human moves on the page (select / confirm / set_status / create) reach the model
as signals; the page never writes — the model calls the verb.
