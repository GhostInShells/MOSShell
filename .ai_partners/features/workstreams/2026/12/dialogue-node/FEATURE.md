---
created: 2026-12-21
depends: []
description: 'A visual-first, full-screen dialogue node: threads of numbered, append-only
  blocks (markdown / question / choice / table / draw / board / file / upload / status)
  shown one at a time with snap sliding, re-read by block number, streamed by multiple
  commands, reachable from a phone via LAN QR and voice input.'
milestone: null
priority: P2
status: in-progress
status_note: design reviewed 2026-12-21; phase 1 implementation starting
title: Dialogue Node
updated: '2026-12-21'
---

# Dialogue Node

> Use `moss features set-status dialogue-node <status> -m "note"` to update state.

设计草案：[design/2026-12-21-dialogue-design.md](design/2026-12-21-dialogue-design.md)
原型：[prototype/dialogue-prototype.html](prototype/dialogue-prototype.html)（单文件、零依赖，浏览器直接打开）

## Motivation

thirdgerb, 2026-12-21:

> 最重要是视觉交互，不是音频交互：让模型在听话或者怎么回事的时候，能够把各种各样的视觉的
> 能力，不像我们现在这样传很多个屏幕，然后它可以在一个屏幕上通过某种机制不断地去切换。

Today every visual capability is its own screen/node (features, svg_works, artifacts, screen
manager) — handing the human a conversation means stacking windows. `dialogue` is one heavy
webview node where a conversation is a **visual thread**: full-screen focus, one big block at a
time, snap sliding between blocks, numbered append-only history, and block types that cover the
common dialogue forms (question, choice, table, markdown, canvas, board, files).

## Design Index

- [design/2026-12-21-dialogue-design.md](design/2026-12-21-dialogue-design.md) — the full draft:
  data model, commands, visual language, phone/QR, files/board, server shape, security, open questions.
- [prototype/dialogue-prototype.html](prototype/dialogue-prototype.html) — the interactive prototype.

## Key Decisions

- **One focus at a time; 1–3 blocks visible.** A vertical snap deck: focused block centered at
  ~78vh, the previous/next block peeking (scaled, blurred, dimmed). Not an endless IM column.
- **Sliding is the core gesture.** Desktop: wheel (one notch = one block, ~560 ms lock), keyboard
  arrows/PgUp/PgDn/Home/End. Touch: native `scroll-snap` swipe. A right-side numbered rail jumps
  directly to a block.
- **Blocks are numbered and append-only.** `n` is a permanent address within a thread;
  `state` changes never renumber. The model can `read(n)`; the human can jump by number.
- **Reader focus is the reader's.** New blocks auto-follow only when the reader is at the live
  head; while reading history they do not yank the view — a "↓ new block #n" pill appears.
- **One channel, many commands, one streaming grammar.** Each command takes `chunks__` and its
  own source syntax; the block kind selects the renderer (`say` / `ask` / `choose` / `table` /
  `draw` / `board` / `file` / `upload` / `status`).
- **Human actions come back as signals; passive state stays in named notices.** Answers /
  choices / board submits / uploads / voice input are signal-worthy; selecting text, scrolling,
  focusing a block only update named notices (`selected`, `activity`, `pending`, `thread`).
- **QR into the room.** Bind `0.0.0.0` explicitly → page shows a QR (`?pair=<token>`); phone
  opens the same thread, same frames, swipe + a voice input button (record → node pipeline).
- **Visual taste is an acceptance criterion.** Dark ink-and-glass cards, serif display headings,
  spring easing, streaming caret, focus blur/scale choreography; `prefers-reduced-motion` honored.
- **Prototype first.** The worktree prototype validates the deck, sliding, block renderers,
  interactions, QR (validated by OpenCV decode) and mobile layout before any node code lands.

### Review decisions (2026-12-21, thirdgerb + moss)

- **One interface, not a dozen small features.** Upload, download + QR, board, voice, draw —
  all are members of this node's block/channel mechanism, grown in phases. Not scattered
  single-purpose nodes.
- **Phase 1 scope = the mechanism + the minimal closed loop**: thread/block append-only log +
  replay, command → block with `chunks__` streaming, page renderer by kind, human actions
  return by block number. First block kinds: `say` (streamed markdown), `ask`/`choose`
  (answer → signal). Full-screen focus, numbered rail, live follow. The rest
  (draw / board / voice / QR / file / upload / status) come after, on the same mechanism.
- **Upload is a command-issued numbered block, not a standing drop zone.** The model sends an
  upload command → a block in the thread; the human drops the file there; the block is
  one-shot (answered). Its target path comes from the command, must stay inside the project
  home; with no path it defaults under this node's own directory (e.g. `runtime/assets/`).
- **Download is a `file` block; QR-code download** for the common "hand this file to a phone"
  case (e.g. a packaged binary / a work).
- **A block can carry a `room`.** Answer on a block with a room → post to that messagebox room
  (sender identity = this node's address/name, e.g. `dialogue`), *not* a signal to the ego.
  Without a room the answer comes back as a signal. The node speaks both protocols
  (messagebox + signal).
- **`show(n)` moves the reader's viewpoint** (same kind as features' `show`); reading/scrolling
  is passive.
- Still open: block re-answer idempotency, upload size/cleanup policy.

## Exploration paths

- Considered a conventional chat column with rich cards — rejected: endless scroll, no focus,
  no block addresses, and it turns into IM.
- Considered a canvas-only whiteboard — rejected: one visual language cannot cover markdown,
  questions, files and tables.
- QR: a pure-JS byte-mode encoder (ECC L, versions 1–5, mask 0) was written into the prototype
  rather than adding a dependency; validated by OpenCV's `QRCodeDetector` (decodes back correctly).

## Methods

- Prototype uses a small Markdown parser (no dependency), CSS scroll-snap + IntersectionObserver
  for focus tracking, custom wheel stepping, pointer-drawn board canvas, File API upload mock,
  selection → `selected` pill.
- Screenshots/checks done with Playwright (desktop 1440×900 and mobile 390×844): every block kind
  rendered; question/choice/board/upload interactions set `answered`; streaming append and
  new-block pill work; thread drawer switches; QR modal renders; no console errors.

## Implementation Notes

- Prototype location: `prototype/dialogue-prototype.html`; open directly (file://) or via a
  static server. No node/main.py yet — pending thirdgerb review of the visual direction.
- Review screenshots (Playwright): `prototype/screenshots/` — focus, question, draw, board,
  QR modal, mobile, threads drawer.
- Prototype events are pushed to `window.__dialogueEvents` via `sendEvent(type, payload)` — the
  frame shapes match §9 of the design (answer / upload / board.submit / voice).
- Rollback: `git checkout -- .` in the worktree; nothing was committed.

## Open Questions

See §12 of the design doc: thread drawer vs side rail, whether `show(n)` moves the reader's
focus, which host ASR path voice uses, `draw` streaming syntax (raw SVG vs op grammar), block
editing vs append-only, shared cursor across devices, upload limits/cleanup, TTS back-channel
to the phone, light theme.