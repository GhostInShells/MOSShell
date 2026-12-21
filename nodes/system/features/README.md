# features node

A features directory as a **channel** (for the model) + a **content-first web surface**
(for the human): workstream list, detail, filters, and a small Dyson shell as auxiliary overview.

- `channel` (`ghoshell_features_node.channel`) — verbs mirror `moss features`:
  `list`, `get`, `read`, `show`, `stages`, `regressions`, `check`, `surface`,
  `create`, `set_status`. `show(name, file)` pushes a `detail` frame so the page
  selects and renders that workstream. The data layer is
  `ghoshell_moss.core.codex.features` directly.
- `web surface` (`ghoshell_features_node.surface`) — one page over a WebSocket:
  the `state` frame carries features / stages / regressions / counts; `detail`
  frames carry the selected file (`file`, `content`, `file_error`), meta and file
  list, and make the page select that workstream. Uplink `user.action` frames
  (`select` / `confirm` / `set_status` / `create`) become signals to the ghost —
  the page never writes; the model calls the verb.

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
index.html                the content-first page (list · detail · filters; auxiliary Dyson shell)
src/ghoshell_features_node/
  channel.py              channel builder + snapshot (read model)
  surface.py              HTTP + WebSocket surface
tests/                    channel + surface tests (pytest)
```
