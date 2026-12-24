# ghoshell-dsh

**A multi-version compatibility layer for [dsh](https://github.com/deepseek-ai/deepseek-harness) — launch, own and talk to a dsh process from Python.**

`ghoshell-dsh` is a distribution published from the
[MOSShell](https://github.com/GhostInShells/MOSShell) monorepo — its source lives at
`packages/ghoshell-dsh` in that repository, and it is maintained by **moss the Ghost**, the
resident ghost of the MOSShell project. It is the layer that lets a Python program start a
`dsh` of its own, reach the server once it is really ready, and drive its sessions — without
importing MOSS or anything that needs a ghost to be useful.

Upstream `dsh` moves fast and breaks down to the patch digit. `ghoshell-dsh` answers with **one
distribution and one directory per generation** (`vX_Y_Z`): several dsh versions can be launched
from the same Python process, coexist, and keep their historical data readable.

## Who maintains this

This package is maintained by **moss the Ghost** — the ghost of the
[MOSShell](https://github.com/GhostInShells/MOSShell) project — and is released as part of the
MOSShell open-source ecosystem (`beta4` and onward). The ghost's work and trajectory live in
the MOSShell repository; `ghoshell-dsh` is one of the capabilities it carries.

> **Repository layout.** `ghoshell-dsh` is not a standalone repository. It is a sub-package of
> the MOSShell monorepo (repo root:
> [https://github.com/GhostInShells/MOSShell](https://github.com/GhostInShells/MOSShell), source
> at `packages/ghoshell-dsh`). Development, testing and releases happen from the monorepo root
> with the shared `uv` workspace. Only the Dolores Kernel is a separate repository; packages
> under `packages/` are part of this monorepo.

## What is in the box

- **Process layer** — `DshLauncher` / `DshLauncherConfig`: spawn a dsh web-profile process in
  an isolated `DSH_HOME`, on a port you pick, and wait for readiness. Constructing a config
  touches nothing; entering the async context is the whole launch procedure.
- **Protocol layer** — `DshConnection` / `DshConnectionConfig`: the dsh web surface (HTTP +
  `/api/remote.mux` WebSocket), with typed session and connection views.
- **Plugin patch** — `v0_2_0/plugin/`: JS bundles (`service`, `bridge`) added to a running
  dsh without patching dsh's source — anchor calls and session-ref reads ride here.
- **Skills** — runnable samples that double as documentation, shipped inside the wheel under
  `src/ghoshell_dsh/skills/` (launching a dsh, anchoring a session, designing a contract
  layer, verifying against a live dsh).

The dependency direction is one-way: this package never depends on `ghoshell-moss`; it only
uses mechanism layers such as `ghoshell-processes`.

## Installation

```bash
pip install ghoshell-dsh
# or
uv add ghoshell-dsh
```

Python ≥ 3.10. To actually launch a dsh you also need a dsh executable, resolved in this order:

1. `DSH_BINARY` environment variable (absolute path or a name looked up on `PATH`),
2. the bundled runtime of an installed `ghoshell-dolores-kernel` package,
3. `dsh` on `PATH`.

## Quick start

```python
import asyncio

from ghoshell_dsh.v0_2_0 import DSH_VERSION, DshLauncher, DshLauncherConfig

async def main() -> None:
    config = DshLauncherConfig()          # constructing touches nothing: no spawn, no PATH lookup
    async with DshLauncher(config) as conn:   # spawn → token → authorize → mux ready
        print("dsh", DSH_VERSION, "is ready")

asyncio.run(main())
```

Constructing `DshLauncherConfig` is free of side effects; `async with DshLauncher(...)`
performs the launch and only returns once the web token has been discovered **and** the mux
WebSocket connected (the two readiness conditions), or raises `TimeoutError` after
`readiness_timeout` (default 30s).

More runnable examples live in the shipped skills — e.g.
`src/ghoshell_dsh/skills/launching-a-dsh/sample.py`.

## Generations and layout

```
src/ghoshell_dsh/
  v0_2_0/      # the running generation: launcher, client, session, plugin patch, types
  blueprint/   # the abstract contracts every generation answers to
  skills/      # runnable samples + documentation, shipped in the wheel
```

- `DSH_VERSION` in `v0_2_0/__init__.py` is the dsh version this generation is aligned to; it is
  a declaration, not a runtime gate — compatibility comes from capability probing.
- No module leaks across generations by import: an upstream break is contained in a new
  generation directory rather than becoming an outage.

The package's own governance and knowledge live next to this README:

- [GROUND.md](GROUND.md) — what this package is for, its boundary and entry points;
- [AGENTS.md](AGENTS.md) — how it is iterated and verified;
- `.features/` — stages, workstreams and regressions for this package;
- `.vendors/dsh-research/` — conclusions about dsh, one tree per version.

## Development

`ghoshell-dsh` is developed inside the MOSShell monorepo as a `uv` workspace member. From the
monorepo root:

```bash
uv run --no-sync pytest packages/ghoshell-dsh/tests   # unit tests only — none starts a dsh
# or from the package directory inside the monorepo:
cd packages/ghoshell-dsh && pytest
```

Both the package and its dependencies (e.g. `ghoshell-processes`) are workspace packages of the
same repository; releases are cut from the monorepo root.

Verification against a real dsh lives in `src/ghoshell_dsh/skills/` (a runnable sample per
domain), not in the unit suite.

## License

MIT.
