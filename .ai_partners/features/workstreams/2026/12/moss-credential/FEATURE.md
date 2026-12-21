---
created: 2026-12-09
depends: []
description: A machine-level credential file that MOSS loads into the process, keeps
  out of inherited child environments, and manages through `moss project set_credential`.
milestone: null
priority: P1
status: completed
status_note: machine-level ~/.moss_env credential file + moss project set_credential
  landed (core/blueprint/credentials.py) — closed 2026-12-21
title: Moss Credential
updated: '2026-12-21'
---

# Moss Credential

> Use `moss features set-status moss-credential <status> -m "note"` to update state.

## Motivation

MOSS has no credential mechanism. API keys live in environment variables; dsh strips
them from the environment it hands down, so every ghost-side model call — `ModelFunc`,
a listener judge, a memento summarizer — fails at `env var DEEPSEEK_API_KEY is not set`.
The same environment is copied wholesale into every spawned cell, so a key that *is*
present leaks into child processes and into anything that dumps the environment.

The goal is not secrecy — without a sandbox any process the model runs can read a file
anyway. The goal is: the key is **not in the context**, not in logs or dumps, lives in
**one revocable place**, and every moss process on the machine can reach it without the
shell having exported it.

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

### The file is `~/.moss_env`

Not `~/.moss/credentials.env`: an environment discovery walk from an empty path lands
on `~/.moss`, which is the ghost-home home — a credential file inside it would be
ambiguous with the ghost's own tree. `~/.moss_env` is a sibling dotfile, like
`~/.netrc` or `~/.aws/credentials`: one file, one owner, nothing discovers it as a
workspace.

Format is `KEY=VALUE`, one per line, human-editable in a pinch. Directory and file are
created `0700` / `0600` by the command.

### Loaded at Environment discovery, fill-only

`Environment.__init__` reads the file before any provider reads config, and sets each
key into `os.environ` **only when it is not already set** — an explicit `export` in the
shell still wins, so a one-off run can override the file without editing it.

### Stripped where the child environment is built

Not in `dump_runtime_scope()` (that is `MOSS_*` scope, a different concern). The strip
belongs to `dump_cell_env(with_os_env=True)`: the copied `os.environ` drops every key
the credential file declares. A child that needs a key does its own
`Environment.discover()` and reads the same file, so hiding it from the inherited
environment costs the child nothing.

### `moss project set_credential NAME` / `moss project credentials`

- `set_credential NAME` reads the value from stdin (no echo, never argv, never shell
  history) and writes or updates the entry.
- `credentials` lists names and a `sha256` prefix only — never the value. There is no
  `get`: being able to print it is the same as not storing it.

### dsh is out of scope

dsh evolves too fast to share this file's lifecycle. From dsh 0.2.0 the key is
registered by hand on the dsh side; MOSS only owns what MOSS processes need.

## Exploration paths

- First proposal was `~/.moss/credentials.env` — rejected on the discovery collision
  above.
- First implementation put the strip in `dump_runtime_scope()` — rejected: it answers a
  different question (what MOSS scope a child inherits), and would have hidden the keys
  from places that legitimately read the scope.

## Methods

<!-- Non-obvious implementation patterns. -->

## Implementation Notes

- Read is unenforced by design: no sandbox, so the defensible properties are
  "not in context", "not in logs", "one revoke point".
- Per-profile isolation (several ghosts on one machine sharing one file) is deferred;
  the file is machine-and-user scoped until it hurts.