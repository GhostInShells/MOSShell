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
from .load import load_emanation_metas, parse_emanation_load_spec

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
        # Per-kind output subscription: an incremental replace closes the old module and drops
        # its subscription; the new module's channel is a fresh object.
        self._module_discards: dict[str, Callable[[], None]] = {}
        self._output_hook: Callable[[EmanationOutput], None] | None = None
        self._running = False
        # kind -> why it is not running, for the ones the manager tried and failed to open.
        self._failures: dict[str, str] = {}
        # Kinds whose channel the ego has mounted. Only these are children of the root; the
        # rest ride the root notice as one-line hints (see EmanationsManager.as_ego_channel).
        self._mounted: set[str] = set()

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

    def mounted_kinds(self) -> set[str]:
        return set(self._mounted)

    async def mount(self, kind: str) -> str:
        module = self._modules.get(kind)
        if module is None:
            loaded = ", ".join(sorted(self._modules)) or "none"
            return (
                f"[emanations] `{kind}` is not loaded — `load` it first "
                f"(loaded kinds: {loaded})"
            )
        if kind in self._mounted:
            return f"[emanations] `{kind}` is already mounted"
        self._mounted.add(kind)
        return f"[emanations] mounted `{kind}` — its channel is visible from the next refresh"

    async def unmount(self, kind: str) -> str:
        if kind not in self._mounted:
            return f"[emanations] `{kind}` is not mounted"
        self._mounted.discard(kind)
        return f"[emanations] unmounted `{kind}` — back to a notice hint"

    def kind_states(self) -> dict[str, tuple[str, str]]:
        states: dict[str, tuple[str, str]] = {}
        for kind, module in self._modules.items():
            if module.is_running:
                states[kind] = ("running", "")
            elif kind in self._failures:
                states[kind] = ("failed", self._failures[kind])
            else:
                states[kind] = ("not started", "")
        for kind, reason in self._failures.items():
            if kind not in states:
                states[kind] = ("failed", reason)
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

    async def set_metas(self, *metas: EmanationMeta) -> None:
        """Replace the registry and load the kinds marked as default children."""
        await self._close_modules()
        self._metas = {meta.kind(): meta for meta in metas}
        self._failures.clear()
        for meta in self._metas.values():
            if not self.selected(meta) or not meta.default_child:
                continue
            await self._load_meta(meta)

    async def _load_meta(self, meta: EmanationMeta) -> str:
        """Build and (when the manager is open) enter one kind; a failure leaves it unloaded."""
        kind = meta.kind()
        if not self.selected(meta):
            return f"[emanations] kind `{kind}` is filtered out by config"
        try:
            module = meta.factory(self._container)
        except Exception as exc:
            self._failures[kind] = f"{type(exc).__name__}: {exc}"[:200]
            self._logger.exception("emanation kind %r failed to build", kind)
            return f"[emanations] `{kind}` not loaded: {type(exc).__name__}: {exc}"
        if self._running:
            try:
                await module.__aenter__()
            except Exception as exc:
                self._failures[kind] = f"{type(exc).__name__}: {exc}"[:200]
                self._logger.exception("emanation kind %r failed to start", kind)
                try:
                    await module.__aexit__(None, None, None)
                except Exception:
                    pass
                return f"[emanations] `{kind}` not loaded: {type(exc).__name__}: {exc}"
        self._modules[kind] = module
        self._metas[kind] = meta
        discard = module.on_output(self._forward_output)
        self._discards.append(discard)
        self._module_discards[kind] = discard
        self._failures.pop(kind, None)
        return ""

    async def set_meta(self, meta: EmanationMeta) -> str:
        """Install or replace one kind — build first, then close the old one, then swap."""
        kind = meta.kind()
        if not self.selected(meta):
            return f"[emanations] kind `{kind}` is filtered out by config"
        try:
            module = meta.factory(self._container)
        except Exception as exc:
            self._failures[kind] = f"{type(exc).__name__}: {exc}"[:200]
            self._logger.exception("emanation kind %r failed to build", kind)
            return f"[emanations] `{kind}` not loaded: {type(exc).__name__}: {exc}"

        old = self._modules.pop(kind, None)
        old_runs = 0
        if old is not None:
            old_runs = len(old.running_loops()) + len(old.pending_loops())
            try:
                await old.__aexit__(None, None, None)
            except Exception:
                self._logger.exception(
                    "emanation kind %r failed to close before replacement", kind,
                )
            discard = self._module_discards.pop(kind, None)
            if discard is not None:
                discard()

        self._metas[kind] = meta
        self._modules[kind] = module
        discard = module.on_output(self._forward_output)
        self._discards.append(discard)
        self._module_discards[kind] = discard

        if self._running:
            try:
                await module.__aenter__()
            except Exception as exc:
                self._failures[kind] = f"{type(exc).__name__}: {exc}"[:200]
                self._logger.exception("emanation kind %r failed to start", kind)
                self._modules.pop(kind, None)
                self._module_discards.pop(kind, None)
                discard()
                try:
                    await module.__aexit__(None, None, None)
                except Exception:
                    pass
                return f"[emanations] `{kind}` not loaded: {type(exc).__name__}: {exc}"
        self._failures.pop(kind, None)

        action = "reloaded" if old is not None else "loaded"
        stopped = f"; stopped {old_runs} run(s)" if old_runs else ""
        return f"[emanations] {action} `{kind}`{stopped}"

    async def unload(self, kind: str) -> str:
        """Close one loaded kind; the declaration stays in the registry for a later `load`."""
        module = self._modules.pop(kind, None)
        if module is None:
            return f"[emanations] `{kind}` is not loaded"
        self._mounted.discard(kind)
        runs = len(module.running_loops()) + len(module.pending_loops())
        try:
            await module.__aexit__(None, None, None)
        except Exception:
            self._logger.exception("emanation kind %r failed to close", kind)
        discard = self._module_discards.pop(kind, None)
        if discard is not None:
            discard()
        self._failures.pop(kind, None)
        stopped = f"; stopped {runs} run(s)" if runs else ""
        return f"[emanations] unloaded `{kind}`{stopped}"

    async def load_spec(self, spec: str) -> str:
        """Turn one `load` body into declarations, then install each one incrementally."""
        try:
            parsed = parse_emanation_load_spec(spec)
            metas = load_emanation_metas(parsed)
        except (ValueError, TypeError, ImportError, AttributeError) as exc:
            # A bad spec or a mistyped path is a caller mistake, not an internal fault: the
            # receipt says what failed without a traceback in the ghost's log.
            return f"[emanations] cannot load `{spec.strip()}`: {type(exc).__name__}: {exc}"
        except Exception as exc:
            self._logger.exception("emanation load failed for %r", spec)
            return f"[emanations] cannot load `{spec.strip()}`: {type(exc).__name__}: {exc}"
        if not metas:
            return f"[emanations] `{spec.strip()}` declares no EmanationMeta"
        receipts = []
        for meta in metas:
            receipt = await self.set_meta(meta)
            if receipt:
                receipts.append(receipt)
        return "\n".join(receipts) if receipts else f"[emanations] `{spec.strip()}` loaded"

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def __aenter__(self) -> Self:
        if self._running:
            return self
        if not self._metas:
            self._metas = dict(self._discover())
        self._running = True
        for kind, meta in list(self._metas.items()):
            if not self.selected(meta):
                continue
            module = self._modules.get(kind)
            if module is not None:
                # Built by a set_metas before the manager opened; open it now.
                try:
                    await module.__aenter__()
                except Exception as exc:
                    self._failures[kind] = f"{type(exc).__name__}: {exc}"[:200]
                    self._logger.exception("emanation kind %r failed to start", kind)
                    self._modules.pop(kind, None)
                    discard = self._module_discards.pop(kind, None)
                    if discard is not None:
                        discard()
                else:
                    self._failures.pop(kind, None)
            elif meta.default_child:
                await self._load_meta(meta)
        return self

    async def _close_modules(self) -> None:
        """Close every loaded module, then drop their subscriptions."""
        self._mounted.clear()
        for kind, module in self._modules.items():
            try:
                await module.__aexit__(None, None, None)
            except Exception:
                self._logger.exception("emanation module %r failed to close", kind)
        self._modules.clear()
        for discard in self._discards:
            discard()
        self._discards.clear()
        self._module_discards.clear()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._running:
            return
        await self._close_modules()
        self._running = False
