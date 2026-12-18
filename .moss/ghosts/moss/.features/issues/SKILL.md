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

This default is **not built yet** — it is recorded as an open item in the
`dolores-home-seed-design` workstream; do not assume the ledger process is running until it
is.

## Language and states

- Issues are written in whatever language the reporter uses.
- States are carried by the ledger receipts: open → acknowledged → closed. A human's decision
  on a ticket is the convention for that ticket.
- A closed issue is closed by an answer in the same room, never by deleting the message.
