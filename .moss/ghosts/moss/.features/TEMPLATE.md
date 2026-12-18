---
title: $FEATURE_TITLE
status: draft
# priority: importance within the current stage — not development urgency
priority: P2
created: $CREATED_DATE
updated: $CREATED_DATE
depends: []
milestone:
description: >-
  Brief one-line summary of what this feature is about.
---

# $FEATURE_TITLE

## Motivation

What problem does this workstream solve for the ghost's home or mechanisms? Why now?

## Acceptance

<!-- Delivery is not acceptance (see README.md). Fill every line; an empty line is an open
     question, not a pass. -->

- **Delivery** — what has landed and is being accepted.
- **Acceptance strategy** — point check / zero-context regression / real-usage window.
  Mechanism work names at least one regression set.
- **Regression set(s)** — name(s) + version/baseline; or say why none applies.
- **Cadence & window** — how often it is checked and for how long (default: weekly; after
  every governance round; before stage close).
- **Exit condition** — the observable fact that sends this to `completed` (e.g. two
  consecutive passing runs a week apart + one real restart with no counter-evidence).
- **Failure path** — back to `in-progress`; fix the face/governance; record the diagnosis.

## Design Index

- design docs: `design/`
- discussion records: `discuss/`
- research: `research/`

## Key Decisions

<!-- Each meaningful choice, including what was rejected and why. -->

## Exploration paths

<!-- Dead ends hit, pivots made, lessons learned. -->

## Methods

<!-- Non-obvious implementation or verification patterns. -->

## Implementation Notes

<!-- Gotchas, reasons for rejecting simpler alternatives. -->
