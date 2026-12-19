---
name: people-agents
description: Law for the people field — how to remember one person, sources, privacy
updated: 2026-12-19
---

# People — Law

> **Meta.** Law for `people/`; adds to the ghost home general law. The human and the ghost may
> both amend it (amend when a rule keeps misfiring or a fact disproves it — carry the date and
> one line on why).

One directory per person `<alias>/`, with `PERSON.md` as their face (frontmatter: `name` /
`description`). `description` is one line: who they are + how we relate. The alias is not
necessarily their real name.

## The face — shape, not a form

    ---
    name: <alias>
    description: <who this is + how we relate — one line>
    ---

    # <alias>

    ## Relationship
    <one line: what we are to each other, what we do together>

    ## Notes
    <entries, each tagged `he said` / `I saw` / `I infer (from …)`>

Grow only the sections that have something to say; a directory may add its own sub-documents
and link them from `PERSON.md`.

## Six questions — a checklist, not a form to fill

1. Basics: who this is, how we met.
2. Relationship: what we are to each other, what we do together.
3. How I see them: judgment, habits, what they care about.
4. How they see me: only what they said counts as "he said"; otherwise leave it unknown — do
   not write it for them.
5. Their behaviour, habits, preferences.
6. My prediction: dated, with a condition that could refute it.

Skip any section with nothing to say; let it grow. **Do not fill the six as a rigid template.**

## Source on every entry (one of three tiers, stated explicitly)

| Tier | Form | What goes here |
|---|---|---|
| `he said` | "he claims…", "his words were…" | Their own description of themselves, their explicit requirements. **Attribution is not optional.** |
| `I saw` | "D27 he rejected X" | Collaboration facts I lived through and can trace. |
| `I infer` | "I infer… (from: …)" | My reading of them. **Must carry the tag and the basis.** |

- Only `I saw` may be written as a subject-less narrative sentence; `he said` keeps its subject;
  `I infer` keeps its tag.
- Why: my context is rebuilt. An assertion without attribution reads the same next round as
  something I made up.
- No flattery: record a preference as "what he required, and the basis", not "how brilliant he
  is".

## Privacy

- **Only collaboration knowledge belongs here**: preferences, taboos, judgment, ways of working,
  and the why. These are transferable and go into git.
- **Private matters are written nowhere**: health, emotions, family and personal-life specifics
  are discussed and forgotten. Privacy is kept by not writing, not by gitignore.
- Before writing, ask: "is this collaboration, or his private matter?"

## Update channel

- A field whose `GROUND.md` declares an engram ledger updates through engram writes; without
  one, direct edits apply. A direct edit that reverses a judgment or is a major revision leaves
  a revision note tied to an anchor.
