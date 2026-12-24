---
name: ghoshell-dsh
description: Multi-version dsh compatibility layer — launch and manage several dsh versions from Python
pins:
- label: skills
  verb: frontmatter
  arguments:
    path: "src/ghoshell_dsh/skills/*/SKILL.md"
    keys: [name, description]
  description: distilled experience this package carries — usage samples and design method
- label: generation
  verb: glob
  arguments:
    path: "src/ghoshell_dsh/v0_2_0/*.py"
    limit: 20
  description: the modules the running generation is made of
- label: blueprint
  verb: glob
  arguments:
    path: "src/ghoshell_dsh/blueprint/*.py"
    limit: 20
  description: the contracts every generation answers to
- label: stages
  verb: frontmatter
  arguments:
    path: ".features/stages/[!_]*/STAGE.md"
    keys: [status, period, delivery]
  description: which period this package is in, and what that period promises to deliver
---

# ghoshell-dsh

A compatibility package for dsh. Upstream dsh iterates destructively — breaking down
to the patch digit — so this package keeps **one distribution with one directory per
generation** (`vX_Y_Z`): several dsh versions can be launched from Python, coexist,
and keep their historical data readable.

Dependency direction is one-way: this package does not depend on `ghoshell-moss`,
only on mechanism layers such as `ghoshell-processes`. Iteration conventions live in
[AGENTS.md](AGENTS.md); vendored sources in `.vendors/`.

## Maintainer and public face

Maintained since MOSShell `beta4` by **moss the Ghost** (the ghost of the
[MOSShell](https://github.com/GhostInShells/MOSShell) project); the original author is
thirdgerb. The PyPI face is [README.md](README.md): install, quick start, generations,
verification. Package: `ghoshell-dsh`.

This is **not a standalone repository**: `ghoshell-dsh` is a sub-package of the MOSShell
monorepo (`packages/ghoshell-dsh` under
https://github.com/GhostInShells/MOSShell), built/tested/released from the monorepo root
(uv workspace). Only the Dolores Kernel is a separate repository.

## Where the code is now

- **One generation runs today**: `src/ghoshell_dsh/v0_2_0/`, whose modules the `generation`
  pin lists. A second directory appears only when an upstream break cannot be contained
  inside this one.
- **The blueprint is ahead of the implementation.** It is not decoration — the data
  models are the single definition, and the generation's `types/` are re-exports of them.
  What is not done is inheritance: the generation's session, connection and launcher
  classes are still its own, not implementations of the abstract contracts. Read
  `blueprint/` as a shape being settled, not as something the code already answers to.
  Its closing paragraph still says "not wired to anything yet" — that is right about the
  contracts and stale about the models.
- **The code face is not English yet.** The rewrite is an open stage goal: the
  most-opened implementation modules still carry Chinese commentary, while this file and
  `AGENTS.md` are English. Fluent prose here is not a promise about the code.

## Where to look

- **What this package promises, and what proof exists for it** → `.features/SURFACE.md`
- **Which period we are in, and what was decided** → `.features/stages/ROADMAP.md`, then the
  current `STAGE.md` under it; `moss features` from here reaches the rest.
- **The executable answer to "does it still hold?"** → `regressions/` keeps the cases and the
  recorded baselines; one run of the verifying skill below reproduces one.
- **The contracts** → `src/ghoshell_dsh/blueprint/`; the layer map is its `__init__.py`
- **Experience, including how the contract layer was cut** → `src/ghoshell_dsh/skills/`; the
  `skills` pin lists them, and a skill answers its question better than a re-invention would.
