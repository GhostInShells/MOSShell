---
title: Speech Interruption
status: in-progress
# priority: importance within the current stage (iteration cycle) — not development urgency
priority: P1
created: 2026-12-19
updated: 2026-12-19
depends: []
milestone:
description: >-
  What a speech stream leaves behind when it is interrupted — the Speech contract's
  representation of cut speech, and how `say` reports it back to the model.
---

# Speech Interruption

> Use `moss features set-status speech-interruption <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

In live conversation a new `say` usually means the intent changed. Today `say(replace=...)`
defaults to false (queue behind what is still playing); `replace=True` calls `speech.clear()`
in the prepare phase, dropping every stream that already exists.

The gap: a stream dropped by `clear()` does not raise — its `play()` returns normally, so the
cut `say` reports `played Xs`, indistinguishable from a clean completion. Only an asyncio
cancel (interrupt / scope close) reaches `CommandUtil.reraise_stopped(...)` and produces
STOPPED(301) with progress. A model that thinks it said the whole line has swallowed speech.

The work this round is **the abstraction first**: what an interrupted stream leaves behind
(what `Speech` holds after a clear), what the contract says about cut speech, and how the
report of the interruption (a head/tail fragment of the played and the unplayed text) reaches
the model. Flipping `replace` to be the default comes after, and only if the abstraction
supports it.

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

- **Abstraction before behaviour**: do not just flip `replace=True`; design the interruption
  report on the `Speech` / `SpeechStream` contract first.
- **The report is head/tail fragments**: what was played (tail, `…last chars`) and what was
  not said (head, `first chars…`). `played_text()` / `unplayed()` already exist on the stream
  contract; the gap is that `unplayed()` cannot be trusted for backends without clause
  alignment (it returns the whole buffer even after a clean play), so a trustworthy
  interrupted signal is needed.
- **What `Speech` holds**: after a clear, `Speech` still has the cut stream — its unplayed
  text belongs to the interruption report, not thrown away with the stream.
- **Out of scope**: the probe of whether `replace` should be default true — decide after the
  abstraction reads right.

## Exploration paths

<!-- Dead ends hit, pivots made, lessons learned. -->

## Methods

- Where the paths live: `say` / `say_partial` / `_SpeechProgress` / `SpeechChannelModule`
  in `src/ghoshell_moss/core/speech/speech_module.py`; `SpeechStream.play` / `wait_played` /
  `unplayed` / `played_text` in `src/ghoshell_moss/contracts/speech.py`; stream close in
  `src/ghoshell_moss/core/speech/stream_tts_speech.py`; `Speech.clear` in
  `src/ghoshell_moss/core/speech/stream_tts_speech.py`; `CommandUtil.reraise_stopped` in
  `src/ghoshell_moss/core/blueprint/channel_builder.py`; STOPPED = 301 in
  `src/ghoshell_moss/core/concepts/errors.py`.

## Implementation Notes

<!-- Gotchas, non-obvious behaviors, reasons for rejecting simpler alternatives. -->
