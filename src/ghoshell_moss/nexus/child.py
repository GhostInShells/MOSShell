"""Subprocess entry of a nexus runtime: ``python -m ghoshell_moss.nexus.child <config-json>``.

Config keys: ``name``, ``room``, ``workspace``, ``project``, ``mode``, ``ghost``, ``network``,
``scope``, ``roots``, ``token``. The bridge (``moss nexus serve``) writes this config and
spawns the runtime; a parent death closes the child's stdin pipe, which stops the runtime.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import sys
import threading
from pathlib import Path

from ghoshell_moss.core.blueprint.environment import Environment

from .runtime import NexusRuntime


def _watch_stdin(runtime: NexusRuntime, loop: asyncio.AbstractEventLoop) -> None:
    """Stop the runtime when stdin reaches EOF (the parent bridge is gone)."""

    def _run() -> None:
        try:
            stream = sys.stdin.buffer
            while stream.read(1):
                pass
        except Exception:  # noqa: BLE001 — a broken pipe just means the parent is gone
            pass
        try:
            loop.call_soon_threadsafe(runtime.stop)
        except RuntimeError:
            pass

    threading.Thread(target=_run, daemon=True, name="nexus-stdin-watch").start()


async def _run(config: dict) -> None:
    env = Environment(
        workspace=Path(config["workspace"]),
        project=Path(config["project"]),
        mode=config.get("mode") or None,
        ghost=config.get("ghost") or None,
        network=config.get("network") or None,
        scope=config.get("scope") or None,
    )
    env.seal()
    roots = [Path(raw) for raw in (config.get("roots") or [])]
    runtime = NexusRuntime(
        env=env,
        name=str(config["name"]),
        room=str(config["room"]),
        roots=roots or None,
        token=str(config.get("token") or ""),
    )
    async with runtime:
        runtime.emit_event({
            "event": "ready",
            "port": runtime.port,
            "cell": runtime.cell_address,
            "scope": runtime.scope,
        })
        loop = asyncio.get_running_loop()
        _watch_stdin(runtime, loop)
        # SIGTERM / SIGINT stop like stdin EOF: set the stop flag so the `async with runtime`
        # teardown runs (matrix close → the nodes the nexus started stop with it). Without a
        # handler the default signal kills the process and shoots the teardown.
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, runtime.stop)
        await runtime.wait_closed()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m ghoshell_moss.nexus.child <config-json>")
    config = json.loads(sys.argv[1])
    asyncio.run(_run(config))


if __name__ == "__main__":
    main()
