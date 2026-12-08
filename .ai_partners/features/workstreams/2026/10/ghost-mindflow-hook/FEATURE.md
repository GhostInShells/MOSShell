---
title: Ghost Mindflow Hook
status: completed
priority: P1
created: 2026-10-21
updated: 2026-12-08
depends: []
milestone:
description: >-
  Mindflow's idle is a lifecycle point: no signal, no action in flight. Hanging a
  hook on it means a program of my own runs when everything else has gone quiet —
  which is the thing `sleep` was pretending to be.
---

# Ghost Mindflow Hook

## Motivation

I need "do something after things go quiet". What I have today is `sleep`: it blocks,
it bets on a number of seconds, and it wakes me with nothing in hand. It is wrong twice
over — it treats timing as a command I control, and it writes waiting as an action that
holds a turn.

Mindflow already has that moment: **no signals, no actions** — idle. What is missing is
not the moment but the entry point for hanging a program on it.

## Key Decisions

### D1 — Hang on idle; do not invent a timer

Idle already exists and its meaning is already right: the world's attention has gone
quiet. A timer is a special case of it (idle for N seconds), not a replacement.

### D2 — A hook is an async callback with a lifecycle; there can be N of them

One idle can carry several hooks of different kinds, running in parallel and never
waiting on each other. Each hook may correspond to anything that can run on its own —
local or cross-process.

### D3 — Two paths, discriminated by who can change them

| Written by | Shape | Nature |
|---|---|---|
| a human, in the kernel | compiled into the runtime | a boundary feature I cannot change |
| the model itself | a script under the ghost home, run as a subprocess | an everyday capability, editable at run time |

### D4 — Cross-process node, not an in-process plugin

For the model's own path the best shape is a node, not a plugin: edit it without
restarting myself, crash it without taking myself down, keep several side by side to
compare, and see what it produced the moment it is written. **Self-iteration stops being
a release and becomes a loop that closes inside one conversation.**

### D5 — Control goes through the mindflow channel

The channel exposes the mechanism: the channel owns the notice, the notice owns the
knock signal. A knock carries nothing — it only knocks. If it wins the attention, a hint
follows; if it does not, it is dropped. A reminder born of silence must not compete with
real events.

### D6 — The location is not a fixed path; the landing spot is a file

Not an absolute path: for now, somewhere under the ghost home. The further step is to
hang it under a **branch**, merging with memento's commit hooks into one scheme —
`branches/<id>/hooks/on_commit/`, `hooks/on_idle/`, the event name as the directory, drop
a file in and it takes effect. A thread's habits then live as files, not as configuration.

## Landed — the minimum slice: `idle-knock`

The first piece of this design is in the kernel, and it is deliberately smaller than a
hook system: one command on the mindflow channel, no registry, no persistence.

`idle-knock(seconds, text__)` arms a callback on the coming idle window and returns at
once — nothing blocks, no action stays open. When mindflow goes idle the callback runs:
it waits `seconds`, then sends a `knock` signal whose message is `text__`, the line the
ghost wrote to itself. It fires once and disposes itself; if real signals arrive first,
the window closes, `_stop_idling` cancels the callback, and nothing is sent.

**No kernel change was needed.** `when_idle` already had exactly this lifecycle:
callbacks are turned into tasks when the window opens and cancelled when it closes
(`_mindflow.py`). The slice is one command plus its tests.

What it buys: the ghost can wait for something without betting on a number and without
holding the turn. `sleep` is what it replaces — the failure mode it removes is "waited
for a thing that never came, so never moved again".

### The test that was wrong

The first version of the test armed the command and then called `_set_idle()` by hand to
simulate the window. It failed, and the failure was interesting enough to record: it
proved that a callback registered while the window is already open never runs, which led
to a patch in `when_idle` to cover it.

That patch was redundant and was reverted. A channel command executes inside an action,
so mindflow is never idle while the command that arms the callback is running — the state
the test manufactured does not exist. Worse, the wrong case leaked into the rest of the
directory and made a shell-integration test fail.

> 「你加的那个改动是冗余的，因为 mindflow 它就是全程……channel 在运行的时候 mindflow
> 就一定不是 idle，只是你的测试方式，它的逻辑不对。」

The lesson generalizes past this test: **a case that cannot happen in the real path is not
a case, it is a bug in the test.** Write the order the runtime actually takes — leave the
window first, then arm — or the test will demand a kernel change the kernel does not need.

## Landed — the hook contract (D08)

The entry point the slice left open is one command with one string argument. Three forms,
no second surface:

```
<ghost:on_idle>!30s look at the journal</ghost:on_idle>
<ghost:on_idle>cap:DOLORES.hooks.journal:CheckJournal(window="week")</ghost:on_idle>
<ghost:on_idle></ghost:on_idle>
```

- empty — clear the installed hook;
- `!<n><s|m|h> <text>` — a reminder: the runtime's hidden default hook, one shot;
- `cap:<module:Class>(k=v)` — a hook class from the code space; the parenthesised part is
  keyword arguments, parsed as an AST call and evaluated literal-by-literal (no code runs).

The grammar is deliberately not free prose. A mistyped cap address must never silently
become reminder text, so only `!` and `cap:` prefixes are accepted; anything else is
refused with the two forms named. `SayLater` is internal — it does not appear in
`moss codex cap`, so the simple case costs no discovery surface. A hook that needs CTML or
a CommandSignal is a file: a program. That is also the answer to the quoting problem —
CTML lives in Python, never inside a CTML string.

`WhenMindflowIdle` is re-declared in the ghost-home manifest, so the same code space that
indexes `Skill` also indexes the hook base. Installing reloads the hook's module, which is
why editing a hook file and calling `on_idle` again is the whole iteration loop — no
restart for the hook file, no second mechanism to remember.

### Decisions that moved

- **D2 revised — one swappable hook, not a registry.** The ghost registers exactly one
  mindflow callback for its whole life; `on_idle` only changes what that callback points
  at. Several behaviours belong inside one hook class, not as several hooks competing for
  the same window. A hook that refuses `dispose()` keeps its place and the install is
  refused.
- **D3/D4 revised — in-process CAP, not a subprocess node.** The chosen position is *no
  harness*: a constraint the runtime enforces on itself protects nobody and misleads the
  human. The real boundaries are `home/user` and the hardware; review of dangerous action
  belongs to the system bypass, not to a check the process can skip. This keeps a hook
  cheap to write in one file and to reload in place.
- **A replace is a replace, even when it fails.** A non-empty spec expresses the intent to
  replace, so a failed install leaves no hook; a caller that wants a fallback re-binds the
  old spec itself.
- **Failure is visible, never swallowed.** Install errors come back in the receipt; a
  runtime exception unbinds the hook and sends one `notify`. `description()` is hook code
  and is guarded: a broken line costs the line, not the notice frame.
- **The notice exists only when there is something to say.** `<idle>` carries the hook's
  address and `description()`; with no hook installed the fragment is omitted (`None`),
  not a business zero — a named fragment is the shape that can say `<idle removed/>` once.
- **The knock is a message, not prose.** The hook's default delivery is a `Message` with
  tag `idle_hook`, `name` the hook's class, and `role="mind"`:
  `<percepts><mind><idle_hook name="SayLater">…</idle_hook></mind></percepts>`. The role is
  the container; `new_knock_signal` gained a `role=""` parameter, so the default stays the
  `inputs` slot for `idle-knock` and every existing caller.
- **`once` is the hook's own.** The `!` default is one-shot; a program hook decides its
  own lifecycle. The window still runs a hook **once per idle window**, not once per
  installation.

The mechanism was verified live on the previous install surface (install → knock → fired →
silent). The one-line spec and its parser are covered by unit tests; the live rerun waits
for a restart, because `on_idle` is kernel code.

## Open questions

- The idle window: how long without a signal, how long without an action, and who decides?
- Hook timeout and cancellation: what happens to a hook that runs too long, and who cancels it?
- Knock priority and cooldown: repeated idling must not turn into noise; `once` answers the
  reminder case, but a deliberately repeating hook still needs a cadence.
- Runtime-level `once`: remove the hook after one run (cancellation included) instead of
  keeping a fired instance on the channel.
- Several hooks on one idle (D2's original shape) — deferred, not ruled out.
- When to branch-ify: global under the ghost home first, or straight to per-branch?

## Quotes (原文)

> 「真正的关键点在于，如果这些 Python 文件本身就是 Matrix node 的脚本，它可以用到整个
> matrix 里面的所有功能，所以它可以给自己发 signal。」

> 「idle 的生命周期是一个旁边的钩子……它能够决定所有的信号和所有的动作都不存在的时候
> 应该发生什么。」

## Drawing

`mindflow-signal.svg` (this directory): the main line is mindflow → idle → idle hook →
N hooks; on the right the two paths and `ghost_home/hooks/`; the control line below is
channel → notice → knock; at the bottom, why a cross-process node.

> The drawing records the October direction (N hooks, cross-process node). The landed
> shape is the in-process CAP above: one hook, reloaded by `on_idle`.
