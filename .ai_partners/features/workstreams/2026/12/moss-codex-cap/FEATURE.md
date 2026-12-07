---
title: Moss Codex Cap — the ghost's code space
status: in-progress
priority: P1
created: 2026-12-08
updated: 2026-12-08
depends: [dolores-rsi-protocol]
milestone:
description: >-
  Give the ghost a stable read/run surface over its own code space — ghost_home/python/src —
  through `moss codex cap` and `moss codex eval`, so an emanation never solves sys.path itself.
---

# Moss Codex Cap

> Use `moss features set-status moss-codex-cap <status> -m "note"` to update state.

## Motivation

The ghost's own code lives outside the project: `ghost_home/python/src`. A subprocess does not
inherit the parent's `sys.path`, so every emanation that needs to read or run that code would
otherwise have to be taught paths and injection in the prompt — which becomes prompts
everywhere. The missing piece is one environment-level outlet, not a new mechanism.

## Key Decisions

| # | Decision | By | What it rules out |
|---|---|---|---|
| D1 | The cap root is `ghost_home/python/src`, discovered from the environment; `--root` is the only escape. | 他 | per-caller sys.path injection |
| D2 | `$root/code_as_prompt.py` is the required protocol file; its import name is `code_as_prompt`. | 他 | a per-package map, or the framework copy being rendered |
| D3 | `moss codex cap` renders the root (exists / not), the protocol file's location, and the CAP stubs; `cap [base]` returns the modules containing subclasses. | 他 | dumping the whole source tree |
| D4 | `moss codex eval "<code>"` is path-aware `python -c`: load the root, run in a sandbox. | 他 | teaching path setup in the prompt |
| D5 | The `CAP` class stays as an optional marker; knowledge caps can be modules read by AST. | 他 | a mandatory class hierarchy |
| D6 | A graph artifact (`plan.py`) instantiates `Plan`/`Task` from `ghoshell_moss.caps.plan`, exposes `plan.cli()`; `moss codex eval plan.py` returns tasks and status without reading source. | 他 | markdown-only plans for long-horizon, high-node work |
| D7 | The graph and the ideas node are isomorphic views of the same source. | 他 | two representations of one plan |

## Open questions

1. Hash check between the ghost's `code_as_prompt.py` and `ghoshell_moss.code_as_prompt`.
2. `--root` semantics beyond the ghost (project roots, other packages).
3. The sandbox boundary for `eval` — what is isolated, what is allowed.
4. The graph's data layer: source-only, `plan_{name}.jsonl`, or `.moss/runtime/tasks/`.
5. `cap` output when the root is missing: error, or a stub with the expected path.

## Methods

- Render in the `codex architecture` style: section headers, a python block for the protocol
  source, compact stubs for the caps.
- The protocol file is the seed; the prompt says one line (`moss codex cap/eval`), not the
  mechanism.

## Implementation Notes

- `sys.path` is not inherited by subprocesses; the CLI sets it.
- `code_as_prompt.py` is canonical in the ghost home; the framework copy is not displayed.
