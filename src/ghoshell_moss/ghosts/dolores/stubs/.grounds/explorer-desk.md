---
name: explorer-desk
description: A research desk — the explorer's workspace for one research line. Edit short-lived notes and persistent artifacts here; they stay with the line's memento.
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

This is the desk of one research line — its ground. Edit it freely.

You can edit anything here: short-lived notes and persistent artifacts both live on this
desk, and everything you leave here stays with this line's memento — the next session
wakes on this field as its opening face.

- short-lived: scratch notes, probes — things you will not need after this round;
- persistent: findings, extracts, drafts — things the next round should pick up.

Write a `GROUND.md` here when the desk has a shape worth rendering — it replaces this
template and becomes the face your next session wakes in. The record of the research is
the line's commits; the desk is where its material lives.
