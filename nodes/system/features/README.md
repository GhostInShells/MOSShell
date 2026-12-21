# features node

A features directory as a **channel** (for the model) + a **Dyson-shell web surface**
(for the human).

- `channel` (`ghoshell_features_node.channel`) — verbs mirror `moss features`:
  `list`, `get`, `read`, `stages`, `regressions`, `check`, `surface`, `create`,
  `set_status`. The data layer is `ghoshell_moss.core.codex.features` directly.
- `web surface` (`ghoshell_features_node.surface`) — one page over a WebSocket:
  the `state` frame carries features / stages / regressions / counts; `detail`
  frames carry a workstream's FEATURE.md, meta and file list. Uplink `user.action`
  frames (`select` / `confirm` / `set_status` / `create`) become signals to the
  ghost — the page never writes; the model calls the verb.

## Run

```bash
moss nodes run nodes/system/features -- --dir .ai_partners/features
```

`--dir` is relative to the project home; default is the project's
`.ai_partners/features` (or `.features`). Pass `--port N` to pin the surface port
(default: ephemeral; read the channel's `url` notice).

## Layout

```
main.py                   entry: --dir / --port, Matrix.discover().run(main)
index.html                the Dyson-shell page (WS client)
src/ghoshell_features_node/
  channel.py              channel builder + snapshot (read model)
  surface.py              HTTP + WebSocket surface
tests/                    channel + surface tests (pytest)
```
