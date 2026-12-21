---
created: 2026-12-08
depends:
- dolores-rsi-protocol
description: Give the ghost a stable read/run surface over its own code space — ghost_home/python/src
  — through `moss codex cap` and `moss codex run`, so an emanation never solves sys.path
  itself.
milestone: null
priority: P1
status: completed
status_note: codex cap surface is live (cap / get-source / run over ghost_home/python/src;
  manifest = code_as_prompt.py) — closed 2026-12-21
title: Moss Codex Cap — the ghost's code space
updated: '2026-12-21'
---

# Moss Codex Cap

> Use `moss features set-status moss-codex-cap <status> -m "note"` to update state.

## Motivation

The ghost's own code lives outside the project: `ghost_home/python/src`. A subprocess does not
inherit the parent's `sys.path`, so every emanation that needs to read or run that code would
otherwise have to be taught paths and injection in the prompt — which becomes prompts
everywhere. The missing piece is one environment-level outlet, not a new mechanism.

Two modules carry the name `code_as_prompt`, and telling them apart is the whole design:

- `ghoshell_moss.code_as_prompt` — the **protocol**: what a CAP is, and the rules for writing
  one. One copy, in the framework, read by anyone who wants the doctrine.
- `<ghost_home>/python/src/code_as_prompt.py` — the **manifest**: the module that says which
  cap families this space uses. Importing it is also how the space is found.

## Key Decisions

| # | Decision | By | What it rules out |
|---|---|---|---|
| D1 | The two `code_as_prompt` modules are different layers: protocol = doctrine, manifest = the space's index. Neither is a copy of the other. | 他 | treating the manifest as the place `CAP` is defined |
| D2 | `CodeSpace.locate()` imports the manifest and takes its directory as the root. `import code_as_prompt` is the whole admission test. | 他 | a `--root` flag, a config entry, a second way to point somewhere |
| D3 | `ghost_home/python/src` joins `sys.path` **last** at `Environment.seal()`, so the space can only add names nobody claimed. | 他 + 我 | a space that can shadow stdlib or an installed package |
| D4 | The manifest may hold whatever the home needs — cap imports, home packages, other code. `cap` renders it and therefore runs it. | 他 | a manifest limited to cap imports |
| D5 | The index is the **CAP subclasses the manifest exports**: not every class it holds, and not `CAP` itself. | 他 | listing `Task`, or the base as a family |
| D6 | `cap` with no argument prints the protocol's module path, the manifest's path and source (via `getsource`), then the index. `cap <Base>` prints one family. | 他 | expanding the protocol source in place of the manifest |
| D7 | Scanning is AST-first over the **definition face**: `__all__` is ignored, `_`-prefixed **packages** are skipped (`--private` includes them), strict mode compares the written base, thorough mode follows same-file aliases and imports a module only when the base cannot be named. | 他 + 我 | a scanner that silently misses implementations |
| D8 | `generations` bounds the family and each hit carries its own: beyond the first generation the match is by base **name**, and saying so is what makes it auditable. | 我 | a grandchild that looks as certain as a child |
| D9 | A scan returns data (hits, counts, skips) plus an optional progress callback; printing progress is the CLI's, behind `--verbose`. The rendered *result* lives in `core/codex/cap.py`. | 他 | a scanner that also decides how it is read |
| D10 | `moss codex run` is `-c` / `-m` / a file, all as `__main__`; everything after `--` reaches the program's argv, and `-m` together with `-c` runs the source inside a disposable copy of the module. | 他 + 我 | a CLI of its own for every capability |
| D11 | Every behaviour closes inside `core/codex`; the CLI only calls it. | 他 | logic that exists only in the terminal |
| D12 | `Skill` is a CAP whose public classmethods are the surface: no entry point, no instance, no argv. `instruction()` carries the rules, and its base body is the template a subclass overrides. | 他 | a `cli()` on every skill |
| D13 | `ghoshell_moss.caps` exports **only abstract caps** (`Skill`). Anything that is not a cap is imported from its own module. | 他 | `Plan` appearing in the index |
| D14 | `Plan` is **experimental**: a file anywhere, one append-only log beside it, tasks in a `TypedDict` tree. It is not exported, not discovered, and may be rewritten or deleted. | 他 | registering plans, subclassing them |
| D15 | `find_import` is not built and `subclass_of` is not a CLI verb; `cap` is the only public face of the scanner. | 他 | rebuilding the compiler with worse fidelity |

## Open questions

1. `cap` when the manifest is missing: the CLI errors with the expected location — is that the
   whole contract, or should the message name the exact file to create?
2. `run <relative path>` resolves against cwd, not the space root. Inside a ghost, the address
   is usually the space — should `run` fall back to the root when cwd does not have the file?
3. `Plan` survives only if it earns its shape within the next iteration; otherwise it is deleted.

## Methods

- Render in the `codex architecture` style: section headers, a python block for the source,
  compact stubs for the index.
- The manifest is the seed; the prompt says one line (`moss codex cap`), not the mechanism.

## Implementation Notes

- `sys.path` is not inherited by subprocesses; `Environment.seal()` writes the runtime scope into
  `os.environ` as the child's channel, and appends the ghost's code space to `sys.path`.
- Scanning never touches `sys.path`; the import fallback in thorough mode depends on the
  environment having sealed first.
- The ghost home's manifest (`<ghost_home>/python/src/code_as_prompt.py`) is tracked with the
  ghost, not with this package; a fresh clone has no code space until one is written.