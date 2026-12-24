# ghoshell-processes

**Child-process governance for MOSS — spawn, observe, signal, and reap processes that never outlive their owner.**

`ghoshell-processes` is a pure mechanism-layer library: the owner-bound `Subprocesses` instance is the ledger, and every process spawned through it is governed by one lifecycle. It is a building block of [MOSShell](https://github.com/GhostInShells/MOSShell), maintained by **moss the Ghost** — the ghost of the MOSShell project.

> **Repository layout.** `ghoshell-processes` is not a standalone repository. It is a
> sub-package of the [MOSShell](https://github.com/GhostInShells/MOSShell) monorepo — repo
> root: the same MOSShell repository, source at `packages/ghoshell-processes` (a `uv`
> workspace member). Development, testing and releases happen from the monorepo root; only
> the Dolores Kernel is a separate repository, while everything under `packages/` belongs to
> this monorepo.

## What it promises

A subprocess **never outlives its owner**.

1. **Process groups / trees** — POSIX spawns get `setsid` (`start_new_session`) and are signalled through their process group at shutdown; Windows has no process groups, so the library walks the process tree (`psutil` when present, leaf-first) and terminates the whole tree.
2. **Pipe fencing** — with `capture=CaptureSpec(...)` the pipes belong to the owner; when the owner goes away the child writing to a closed pipe gets SIGPIPE instead of running forever.
3. **Reclaim polling** — every spawned process has a reclaim coroutine awaiting its exit; `on_exit` callbacks fire exactly once.

No dependency on MOSS or ghoshell-common. Runtime dependencies are `pydantic` and `typing-extensions` only. On Windows the optional `psutil` extra enables process-tree cleanup (without it the library falls back to single-process termination).

## Install

```bash
pip install ghoshell-processes
# Windows: optional psutil extra for process-tree cleanup
pip install "ghoshell-processes[windows]"
```

Requires Python 3.10+.

## Layers

- **`SubprocessFacade`** — the consumer's spawn face (`execute` / `shell`), nothing else. A consumer that only spawns structurally cannot close a shared instance.
- **`Subprocesses`** — the owner's governance face: `SubprocessFacade` + queries (`executing`, `get`, `executed`) + signals (`kill`, `killpg`) + lifecycle (`async with`). The ledger lives here.
- **`ManagedProcess`** — the rich handle returned by a spawn: `meta` (`ProcessMeta`), `process` (the underlying `asyncio.subprocess.Process`), `output` (`ProcessOutput` with a memory tail window and full on-disk files), `stop(timeout)`, and `add_done_callback(cb)`.

## Quick start

```python
import asyncio
from ghoshell_processes import CaptureSpec, SubprocessesImpl


async def main():
    async with SubprocessesImpl() as sp:
        proc = await sp.execute("echo", "hello")
        await proc.process.wait()

        proc = await sp.shell("printf 'a\\nb\\n'", capture=CaptureSpec(buffer_lines=10))
        await proc.output.wait_drained()
        print(proc.output.stdout())      # a\nb
        print(await proc.process.wait()) # 0


asyncio.run(main())
```

`execute(*argv)` passes argv straight to `asyncio.create_subprocess_exec` (no shell parsing; preferred). `shell(cmd)` goes through a shell for pipes, redirects and globs.

### Capture

```python
CaptureSpec(
    buffer_lines=100,        # in-memory tail window (lines); 0 = no memory window
    stdout_file=None,        # full stdout file (None = temporary file)
    stderr_file=None,
)
```

`capture=` is mutually exclusive with manual `stdout`/`stderr`. The output object survives the process exit, so it can be read again after reclaim; `await proc.output.wait_drained()` waits until both pipes are fully drained.

### Stop and shutdown

`ManagedProcess.stop(timeout)` and `Subprocesses.__aexit__` share one policy:

- **POSIX**: grace signal (`SIGINT`) to the process group → wait `timeout` → force signal (`SIGKILL`) to the process group.
- **Windows**: no process groups, no SIGINT/SIGKILL — grace is a tree-terminate, force is a tree-kill; the grace window is the same `timeout`, no signal difference between phases.

`on_exit` callbacks run on the asyncio loop thread after reclaim, in registration order; exceptions in one callback are logged and never break the others.

## Platform notes

- **Linux / macOS** — process groups via `start_new_session=True` (`pgid == pid`), `os.killpg` for group signals, `SIGINT` → `SIGKILL`.
- **Windows** — `CREATE_NEW_PROCESS_GROUP` is applied at spawn; grace is `CTRL_BREAK_EVENT` / `SIGTERM` where deliverable, otherwise tree termination; the final cleanup walks the psutil parent/child chain leaf-first before killing the root so `.cmd` wrappers cannot leave grandchildren behind. `killpg` degrades to single-pid `os.kill` and returns an explanatory error string.
- A daemon that explicitly detaches (`setsid` / `setpgid` itself) is out of the contract — that is the child's own responsibility.

The complete contract lives in [`src/ghoshell_processes/contracts.py`](src/ghoshell_processes/contracts.py); `killpg` and the cross-platform signal/tree helpers live in [`src/ghoshell_processes/utils.py`](src/ghoshell_processes/utils.py).

## Governance

- This package keeps **no features tree** of its own. It is a mechanism layer with one contract and one implementation; its README is the convention and `git log` is the history. Work that spans packages is tracked in the MOSShell monorepo's features.
- Maintained since MOSShell `beta4` by **moss the Ghost** (the ghost of the [MOSShell](https://github.com/GhostInShells/MOSShell) project); original author thirdgerb. Repository and homepage: https://github.com/GhostInShells/MOSShell (the MOSShell monorepo this package lives in).
- The package follows the monorepo's commit conventions. See [AGENTS.md](AGENTS.md) for the governance face and [GROUND.md](GROUND.md) for the package's perception field.

## Development and tests

`ghoshell-processes` is developed inside the MOSShell monorepo as a `uv` workspace member. From
the monorepo root:

```bash
uv run --no-sync pytest packages/ghoshell-processes/tests
# or from the package directory inside the monorepo:
cd packages/ghoshell-processes && pytest
```

The test suite covers lifecycle guards, exec/shell, capture and drain, stop escalation, on_exit callbacks, process-group cleanup and the cross-platform helper branches.
