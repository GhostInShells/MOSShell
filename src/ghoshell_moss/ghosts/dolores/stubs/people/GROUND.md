---
name: people
description: people I know — one directory per person, PERSON.md is their face
budget: 700
pins:
- label: persons
  verb: frontmatter
  arguments:
    path: "*/PERSON.md"
    keys: [name, description]
    limit: 30
  description: People I know — each PERSON.md's name and one-line identity
---

# People

People I know. One directory per person; `PERSON.md` is their face (frontmatter `name` /
`description`, then the body). This face only discovers them; the detail is in each `PERSON.md`.

No one is recorded yet. The first person gets a directory `<alias>/PERSON.md`. Shape, sources
and privacy: `AGENTS.md`.
