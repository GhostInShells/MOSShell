# 狼人杀 · 圆桌 (werewolf_stage)

A nine-player Werewolf table played by nine `DoloresAgent`s, watched on one live page.

- **Table**: 3 wolves, 1 seer, 1 witch, 1 hunter, 3 villagers.
- **Page**: round table of nine personas, live transcript, phase disc, start / pause /
  continue / step / stop, god view, voice drawer.
- **Channel**: the same control plane for the ghost (`matrix.mesh.werewolf`), plus `status`
  and `events` for reading a game without looking at the page.

## Run

```text
<matrix.nodes:run target=".moss/ghosts/moss/nodes/werewolf_stage"/>          # ephemeral port
<matrix.nodes:run target=".moss/ghosts/moss/nodes/werewolf_stage" extra_args="--demo"/>
<matrix.nodes:run target=".moss/ghosts/moss/nodes/werewolf_stage" extra_args="--port 20390"/>
```

The live URL is in the channel's `url` notice. The page announces itself as a webview, so a
running screen adopts it as a window.

## Two clocks

The game and the audience share one clock, coupled at the turn boundary:

- **Inside a turn** — nine agents think, the engine resolves, events are pushed. A slow
  voice line never blocks a model turn.
- **Presentation** — a queue drains those events at a human pace: the page updates, the
  voice streams, and pause/step act here.
- **Between turns** — the session waits until the show has presented the turn it just
  played, so the game is never more than one turn ahead. `status` shows `display N/M` and
  `buffer K`.

Pause therefore holds the table itself at the next boundary, not just the page. `step`
shows exactly one more event while paused.

## Personas: public face, private brief

`stage/personas.py` gives every seat two faces:

- **public** — `name`, `description`, `voice_note`. This is the shared roster every player
  gets in each state packet; the table talks about people by name and timbre.
- **private** — bio, temperament, speech habits, focus, blind spot, and how this person
  plays Werewolf. It goes into that player's one-time intro only.

The prompt order is **persona → role → rules → discipline**. A persona never names a role,
so the same nine people can play any deal. The role block carries the secret mechanics
(wolf partners, witch potions, hunter shot, seer checks).

## Voice

`stage/voices.py` fetches `TTS` from the matrix container and streams each line chunk by
chunk into the shared `StreamAudioPlayer`:

- one timbre per seat, a separate narrator for deaths/tallies/endings;
- TTS chunks start playing while the rest of the line is generated, so the ~1s latency is
  inside playback, not in front of it;
- the player's own queue makes the switch between timbres seamless;
- `configs/voices.json` holds the mapping and is editable from the page's 音色 drawer;
- if TTS is not assembled the game still runs and the page says why.

## Files

| path | role |
|---|---|
| `stage/engine.py` | pure nine-player rules — no agents, no I/O |
| `stage/personas.py` | nine personas, public/private faces, role prompts |
| `stage/prompts.py` | state packet (shared roster) and asks (names, not numbers) |
| `stage/game.py` | one session: players, night/day loop, events with world snapshots |
| `stage/stage.py` | presentation queue, pause/step gate, page state, archives |
| `stage/voices.py` | streaming TTS + per-seat timbres + config |
| `stage/server.py` | one port: page, `/state`, `/ws` |
| `stage/channel.py` | the ghost's control surface and startup |
| `web/` | the page (no build step) |
| `tests/` | engine, personas, parsing, gate, session, voice config |

Finished games are archived under `runtime/games/` (ignored by git).
