---
name: ghost-issues
description: How issues reach the ghost — through the message-box issue account
---

# Issues — Ghost

An **issue** is the outside world knocking: a problem report, a request, a correction from a
human or another agent about the ghost, its home, or its mechanisms. This is the per-ghost
issue convention — read by `moss features issues --dir .moss/ghosts/moss/.features`.

## Firm agreement — issues route through the message plane

There is no external tracker for a ghost. Issues live on the message box: messages to the
dedicated issue account **`agent/issues/moss`** (its inbox). Anyone may send to that bare
account address; the ghost reads them through the messagebox (`read(room="agent/issues/moss")`).
Issues are **not** mirrored into `.features/` — they are not part of the features data model.

## Default implementation — a `MessageBoxScript`

The chosen shape for the issue account is a default `MessageBoxScript` (a CAP; identity
`agent/issues/moss`, sibling to the other ghost-home message-box scripts):

- receives messages sent to `agent/issues/moss`;
- keeps the issue ledger (open / acknowledged / closed) and the matching receipts;
- the ghost answers on the same room, so a reporter sees the resolution where they wrote.

The ledger keeper is `DOLORES/message_box_scripts/issue_ledger.py` (built 2026-12-23):
it reads the inbox room, opens issues and moves them (`ack #N` / `close #N` / `reopen #N`
in a message to `agent/issues/moss`), and posts receipts to the ledger room
`agent/issues/moss:ledger`; the ledger state sits in `<ghost_home>/runtime/issue_ledger.json`.
Run it as its own process with `.venv/bin/moss codex run <that file>` (kept alive by the
ghost). The ghost is added as a member of both rooms, so `read(room="agent/issues/moss")`
sees the reports and `read(room="agent/issues/moss:ledger")` the receipts.

## Language and states

- Issues are written in whatever language the reporter uses.
- States are carried by the ledger receipts: open → acknowledged → closed. A human's decision
  on a ticket is the convention for that ticket.
- A closed issue is closed by an answer in the same room, never by deleting the message.
