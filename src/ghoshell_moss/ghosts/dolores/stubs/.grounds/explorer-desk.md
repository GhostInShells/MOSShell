---
name: explorer-desk
description: A research desk — the explorer's workspace for one topic. It is long-lived: keep material across rounds.
pins:
- label: desk
  verb: ls
  arguments:
    path: $CWD
    depth: 2
    limit: 40
  description: What is on this desk right now.
---

# Explorer desk

This is the desk of one research line — a topic, a memento line, and this workspace. It is
yours: keep extracts, drafts, notes and half-finished answers here, so the next session can
continue from the desk instead of rebuilding the question.

The desk and its line are **long-lived**. Do not archive the line because one round is done;
archive only when the topic is closed for good. The desk stays on disk after an archive.

Write a `GROUND.md` here when the desk has a shape worth rendering — it replaces this template
and becomes the face your next session wakes in. The body is what the ego reads; the pins can
list the files that matter. This template is the default face, not the record: the record is
the line's commits, and the ego reads them through memento (owner `explorer`).
