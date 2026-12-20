---
name: testing
description: how I run tests in this repo — touched suites first; the full suite is zenoh-sensitive
---

# Testing

**Run the touched suites, not the full tree.**

- Working on dolores → `pytest tests/ghoshell_moss/ghosts/dolores`; on ground →
  `pytest tests/ghoshell_moss/ground`; usually both together:
  `python -m pytest tests/ghoshell_moss/ghosts/dolores tests/ghoshell_moss/ground -q`.
- **Why** (thirdgerb, 2026-12-19): some tests go through zenoh and are environment-sensitive. The
  full run is slow, and a failure may come from zenoh rather than from the change — noise, not
  signal.
- If a full run is genuinely needed: launch it as a background job, don't block on it, and
  triage zenoh-caused failures separately from real regressions.
- **Always run project tests as a background job — never block the interaction** (thirdgerb,
  2026-12-20; after a ~10-minute foreground pytest run had to be interrupted). Or use the
  `terminal` node when the screen is mounted, so the human watches the command stream.

Why this file exists: a promise said in chat ("from now on I'll only …") is forgotten by the
next epoch. A rule that will matter again is written down the moment it appears.
