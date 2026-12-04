"""The ghost's live emanation registry.

One manager per ghost. It turns declarations into modules — once each, at discovery — keeps the
single output path from a run to the ego, and builds the root channel the ego speaks to. It never
runs a loop: admitting, dispatching, cancelling and cleaning up belong to the module that owns
them. What lives here is *what exists* and *when an edge arrives*.

Two rules are easy to get wrong, so they are stated once:

- a kind the config filters out is **never built** — no factory call, no module, no channel — so
  disabling a kind costs exactly nothing;
- a broken declaration costs its own kind and no other: discovery logs and continues, and the
  ghost still boots with the kinds that did load.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable
from typing import Self

from ghoshell_container import IoCContainer

from ghoshell_moss.core.codex.discover import ScanError, scan_package
from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

from .blueprint import (
    DOLORES_EMANATION_PACKAGE,
    EmanationMeta,
    EmanationModule,
    EmanationOutput,
    EmanationsConfig,
    EmanationsManager,
)

__all__ = ["LocalEmanationsManager"]


class LocalEmanationsManager(EmanationsManager):
    """Discovery, custody of the modules, and the root channel.

    The config is read once, at construction: a kind that was filtered out has no module, so a
    later change to the filters could only be honored by rebuilding every module — that is a
    restart, not a runtime toggle, and pretending otherwise would leave half the registry alive.
    """

    def __init__(
            self,
            container: IoCContainer,
            *,
            config: EmanationsConfig | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        self._container = container
        self._logger = logger or logging.getLogger("moss.emanation")
        self._config = config
        self._metas: dict[str, EmanationMeta] = {}
        self._modules: dict[str, EmanationModule] = {}
        self._discards: list[Callable[[], None]] = []
        self._output_hook: Callable[[EmanationOutput], None] | None = None
        self._running = False
        # kind -> why it is not running, for the ones the manager tried and failed to open.
        self._failures: dict[str, str] = {}

    # ── what the composition root reads ──────────────────────────────────────

    @property
    def config(self) -> EmanationsConfig:
        if self._config is None:
            store = self._container.force_fetch(DoloresConfigStore)
            self._config = store.get_or_create(EmanationsConfig())
        return self._config

    @property
    def enabled(self) -> bool:
        """Whether the organ is mounted at all — the root channel exists only when it is."""
        return self.config.enabled

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    def manifest(self) -> dict[str, EmanationMeta]:
        return dict(self._metas)

    def modules(self) -> dict[str, EmanationModule]:
        return dict(self._modules)

    def kind_states(self) -> dict[str, tuple[str, str]]:
        states: dict[str, tuple[str, str]] = {}
        for kind, module in self._modules.items():
            if module.is_running:
                states[kind] = ("running", "")
            elif kind in self._failures:
                states[kind] = ("failed", self._failures[kind])
            else:
                states[kind] = ("not started", "")
        return states

    # ── the output path: one hook, fed by every module ───────────────────────

    def on_output(self, callback: Callable[[EmanationOutput], None] | None) -> None:
        self._output_hook = callback

    def _forward_output(self, output: EmanationOutput) -> None:
        hook = self._output_hook
        if hook is None:
            return
        try:
            hook(output)
        except Exception:
            self._logger.exception(
                "emanation output hook failed for %s", output.info.unique_name,
            )

    # ── discovery ────────────────────────────────────────────────────────────

    async def set_metas(self, *metas: EmanationMeta) -> None:
        self._metas = {meta.kind(): meta for meta in metas}
        await self._rebuild_modules()

    def _discover(self) -> dict[str, EmanationMeta]:
        """Read the ghost's kinds package. An absent package is the ordinary empty state."""
        try:
            spec = importlib.util.find_spec(DOLORES_EMANATION_PACKAGE)
        except ModuleNotFoundError:
            return {}
        if spec is None:
            return {}

        errors: list[ScanError] = []
        found: dict[str, EmanationMeta] = {}
        for module in scan_package(
                DOLORES_EMANATION_PACKAGE, max_depth=1, strict=False, errors=errors,
        ):
            try:
                for name, candidate in module.iter_members(respect_all=True):
                    if not isinstance(candidate, EmanationMeta):
                        continue
                    kind = candidate.kind()
                    if kind in found:
                        self._logger.warning(
                            "duplicate emanation kind %r at %s:%s — keeping the first",
                            kind, module.module_path, name,
                        )
                        continue
                    found[kind] = candidate
            except Exception:
                self._logger.exception(
                    "emanation module %s failed to scan", module.module_path,
                )
        for error in errors:
            self._logger.error(
                "emanation scan %s failed at %s: %r",
                error.module_path, error.stage, error.exception,
            )
        return found

    # ── custody ──────────────────────────────────────────────────────────────

    async def _rebuild_modules(self) -> None:
        """Close what was built, then build the selected kinds — each exactly once."""
        await self._close_modules()
        self._modules.clear()
        self._failures.clear()

        for kind, meta in self._metas.items():
            if not self.selected(meta):
                continue
            try:
                module = meta.factory(self._container)
            except Exception:
                self._logger.exception("emanation kind %r failed to build", kind)
                continue
            self._modules[kind] = module
            self._discards.append(module.on_output(self._forward_output))
        # A rebuild while the ghost is up must leave the new modules in the state the old ones
        # held: autostarted kinds are the manager's, and nothing else would open them.
        if self._running:
            await self._start_autostarted()

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def __aenter__(self) -> Self:
        if self._running:
            return self
        if not self._metas:
            await self.set_metas(*self._discover().values())
        self._running = True
        await self._start_autostarted()
        return self

    async def _start_autostarted(self) -> None:
        """Open the kinds whose declaration says they live with the ghost.

        A module that fails to start costs its own kind and nothing else: the ghost boots, the
        reason lands in :meth:`kind_states`, and the root notice carries it until someone looks.
        """
        for kind, module in self._modules.items():
            if not module.meta.autostart:
                continue
            try:
                await module.__aenter__()
            except Exception as exc:
                self._failures[kind] = f"{type(exc).__name__}: {exc}"[:200]
                self._logger.exception("emanation kind %r failed to start", kind)
            else:
                self._failures.pop(kind, None)

    async def _close_modules(self) -> None:
        """Close every built module, then drop their subscriptions.

        A run's ``finally`` may still need what the container is about to drop, so the shutdown
        path has to close the modules before the resources go. The channel close is the other,
        idempotent caller: whichever comes first wins, and the second one is a no-op.
        """
        for kind, module in self._modules.items():
            try:
                await module.__aexit__(None, None, None)
            except Exception:
                self._logger.exception("emanation module %r failed to close", kind)
        for discard in self._discards:
            discard()
        self._discards.clear()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._running:
            return
        await self._close_modules()
        self._running = False
