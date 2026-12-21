---
name: 'messagebox_viewer'
description: 'a read-only picture of the message plane — accounts, rooms, membership and live message flow; built for a human to see what the ghost and its emanations are saying to each other'
category: system
singleton: true
exec:
  command: python
  args: main.py
---

The messagebox viewer turns this ghost's `messagebox.db` and its live
`messagebox/<namespace>` topic into one page a human can read: a graph of accounts
and rooms (ownership, membership), a room view with the chat history, and an
animated view of messages flowing between them.

It is an **observer only**. It opens no MessageBus, never sends, never writes
`messagebox.db`: history and the static graph come from a `mode=ro` sqlite
connection, and the live stream subscribes to the topic (falling back to DB
polling when no TopicService is reachable). Use the `messagebox` channel for
sending/reading messages.

The channel's two verbs are observation moves — `show(room='', account='')` points
the page, and `animation(on=True)` toggles the message-flow animation (default on,
also a toggle on the page). Human selections on the page are passive: the
`selected` named notice says what they are looking at, no signal per click.

The surface binds an ephemeral port by default — read its `url` from the channel
notice; `--port N` pins it.
