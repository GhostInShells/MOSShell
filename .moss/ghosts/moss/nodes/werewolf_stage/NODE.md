---
name: 'werewolf_stage'
description: 'Werewolf table — nine model-played seats (persona first, role second) on one live page: speeches, deaths, potions, shots, votes, pause/step, per-seat voice'
category: webview_apps
singleton: true
persist: true
exec:
  command: python
  args: main.py
---

A nine-seat Werewolf table, played by nine `DoloresAgent`s and watched on one page.

The page is the human's surface: a round table of nine personas, a live transcript,
a phase disc, and controls — **start / pause / continue / step / stop**, a god-view
toggle, and a voice drawer. The channel is the ghost's control surface with the same
verbs, plus `status`.

**Pause is the human's.** A pause takes effect at the next turn boundary; the turn
already in flight finishes. The game itself waits there — after every player action the
session holds until the show has presented it — so the table never runs past the page.
While paused, `step` releases exactly one event, so the table can be walked turn by turn.
The channel and the page share one gate.

**Voice** is per seat: one TTS timbre per persona, a narrator for deaths/tallies/endings.
Lines are streamed chunk by chunk into the shared audio player in order, so a fast table
has no holes between lines and a voice switch is seamless. The mapping
lives in `configs/voices.json` and is editable from the page. If TTS is not assembled, the
game still runs and the page says why.

**Personas are public; roles are dealt.** `stage/personas.py` holds nine character briefs
(background, temperament, speech habits, focus, flaw); `stage/engine.py` deals 3 wolves,
1 seer, 1 witch, 1 hunter, 3 villagers; `intro_prompt` composes persona → role → rules → discipline. The
same nine people can play any deal.

Run: `matrix.nodes:run` with `target=".moss/ghosts/moss/nodes/werewolf_stage"`
(ephemeral port; URL in the `url` notice).
`--demo` starts a scripted game immediately, no model required. `--port N` pins a port.
