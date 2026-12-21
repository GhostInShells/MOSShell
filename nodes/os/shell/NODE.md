---
name: 'shell'
description: 'persistent PTY sessions as a webview node — a human approves each open, then watches; the model and human share one terminal stream, only secret input stays out of the model'
category: os
singleton: true
exec:
  command: python
  args: main.py
---

Shell is the **persistent** sibling of `terminal`: `terminal` runs one-shot
commands as cards; `shell` owns long-lived PTY sessions (bash / zsh / ssh / a
REPL) whose environment survives across commands and whose output keeps running
in the background. Because that capability is strong (`ssh` → any interactive
program), a shell node is **not mounted by default** — run it explicitly with
`moss nodes run nodes/os/shell`.

**Opening a session costs one human approval.** `open(name, command, …)` files
a request; the human sees the approval card, may edit command / cwd / env /
startup / inherit_env and add secret bindings, then accepts or denies. Once
accepted the human only watches and can pause or emergency-stop; there is no
per-command approval.

**Input is shared.** Both the model and the human write the same terminal
stream; the input ledger records who typed what. `hand_over` / `take_back` move
the exclusive input lock. A **secret** typed by the human in the masked box
never enters the model's context, logs or signals — it is only injected into the
PTY and shown as `***`.

```
<shell:open name="dev" command="bash"/>
# human accepts the card on the web surface, then:
<shell:send name="dev" text="cd /tmp"/>
<shell:send name="dev" text="pwd"/>
<shell:peek name="dev" lines="20"/>
```

The human page lives at this channel's `url` notice (ephemeral port by default;
`--port N` or `MOSS_SHELL_PORT` pins it). It lists the sessions on the left and
shows the focused session's raw output, input ledger, inputs (normal + masked
secret) and the header controls (pause/resume, take back, interrupt, kill, stop
all) on the right.
