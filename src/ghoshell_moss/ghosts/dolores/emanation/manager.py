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

from ghoshell_moss import new_prime_channel
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.codex.discover import ScanError, scan_package
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor
from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore

from .blueprint import (
    DOLORES_EMANATION_PACKAGE,
    EmanationInfo,
    EmanationMeta,
    EmanationModule,
    EmanationNotRunningError,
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
        # rest ride the root notice as one-line hints (see LocalEmanationsManager.as_ego_channel).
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

    # ── routing and lifecycle ───────────────────────────────────────────────

    def selected(self, meta: EmanationMeta) -> bool:
        """Whether this kind is allowed on the ghost's surface right now.

        The one filter: building a module and mounting a kind's channel both ask here, so a kind
        can never be half-mounted — built but hidden, or listed but unbuildable. ``config`` is
        read live, which is what lets a refresh change the answer without a restart.
        """
        config = self.config
        if not config.enabled:
            return False
        kind = meta.kind()
        if config.whitelist is not None and kind not in config.whitelist:
            return False
        if config.blacklist and kind in config.blacklist:
            return False
        return True

    def _module_or_raise(self, kind: str) -> EmanationModule:
        module = self.modules().get(kind)
        if module is None or not module.is_running:
            raise EmanationNotRunningError(f"emanation kind {kind!r} is not running")
        return module

    async def stop_emanation(self, unique_name: str, reason: str = "") -> str:
        """Stop one instance by address. The ladder lives in the module, not here."""
        info = EmanationInfo.unpack(unique_name)
        return await self._module_or_raise(info.kind).stop(info.name, reason)

    async def stop_emanation_by_kind(self, kind: str, reason: str = "") -> str:
        """Stop every instance of one kind — queued ones included, so the receipt is honest."""
        module = self.modules().get(kind)
        if module is None:
            raise EmanationNotRunningError(f"emanation kind {kind!r} is unknown")
        if not module.is_running:
            return f"no running {kind} emanation"
        return await module.stop_all(reason)

    async def tick(self, anchor: DshSessionAnchor) -> int:
        """Hand one step edge to every open module; return how many runs started.

        The other half of admission: a run accepted now starts at the next edge, and this is
        where the edge arrives. One kind that fails costs its own queue, never another's.

        Non-blocking: each module only creates tasks, so the await never waits for a run — it
        exists because task creation is loop-bound, and this must say so.
        """
        started = 0
        for kind, module in self.modules().items():
            if not module.is_running:
                continue
            try:
                started += await module.tick(anchor)
            except Exception:
                self.logger.exception("emanation kind %r failed to tick", kind)
        return started

    # ── channel ──────────────────────────────────────────────────────────────

    def _organ_available(self) -> bool:
        """The organ's own switch: off means the channel stays but loses its whole face."""
        return self.config.enabled

    def as_ego_channel(self) -> PrimeChannel:
        """return the channel that ego can control emanations with"""
        channel = new_prime_channel(
            name="emanations",
            description=self.config.description,
            # The root is one organ; its children are the loaded kinds. No gate: a loaded kind
            # is a child the ego can speak to, and unloading it is an explicit `unload`.
            uid="dolores:emanations",
        )
        # build instruction
        channel.build.instruction(self.config.channel_instruction)
        # The organ answers to its config on every refresh: switched off means every command it
        # carries is unavailable, so nothing can be started behind a closed door.
        channel.build.available(self._organ_available)

        def _virtual_children() -> dict[str, Channel]:
            """Re-read on every refresh — this is where runtime governance lives.

            Only **mounted** kinds are children: loading a kind makes its module live, and
            `mount(kind)` brings its channel into the tree (its instruction, notice and verbs).
            Until then the kind is a one-line hint on the root notice — a brief of counts and
            the newest few — so an unmounted kind costs the facade no instructions and no
            verbs, and its channel is never evaluated on refresh. Each module owns its channel
            and hands back the same one; a reloaded module is a new object with a fresh
            channel, so the tree replaces the old runtime.
            """
            children: dict[str, Channel] = {}
            mounted = self.mounted_kinds()
            for kind, module in self.modules().items():
                if kind not in mounted or not self.selected(module.meta):
                    continue
                child = module.as_ego_channel()
                if child is None:
                    # Headless: nothing to open. Listed by `instances`, stoppable from there.
                    continue
                children[kind] = child
            return children

        channel.build.virtual_children(_virtual_children)

        @channel.build.command(always_observe=True)
        async def instances(
            kind: str = "",
            state: str = "",
            limit: int = 20,
            offset: int = 0,
        ) -> str:
            """List emanation instances — a summary line first, then one page of rows.

            The summary counts every loaded kind and every queued/running instance; the
            filters narrow the rows below it, not the summary. A kind that never started,
            or failed to, is printed with its reason: silence has two meanings, and the
            ego must be able to tell "nothing is running" from "this kind never came up".

            :param kind: only this kind's rows.
            :param state: only instance rows whose state text contains this word
                (queued / running / waiting).
            :param limit: page size (20 by default).
            :param offset: start position in the filtered rows.
            """
            kind_filter = (kind or "").strip()
            state_filter = (state or "").strip().lower()
            page_size = max(1, int(limit)) if limit is not None else 20
            start = max(0, int(offset))
            states = self.kind_states()
            loaded = self.modules()
            instance_rows: list[str] = []
            status_rows: list[str] = []
            total_instances = 0
            active = 0
            queued = 0
            for kind_name, module in loaded.items():
                if module.is_running:
                    loop_states = module.loop_states()
                    if not loop_states:
                        if not kind_filter or kind_filter == kind_name:
                            status_rows.append(f"{kind_name}: running (no instances)")
                    for name, text in loop_states.items():
                        total_instances += 1
                        if text == "queued":
                            queued += 1
                        else:
                            active += 1
                        if kind_filter and kind_name != kind_filter:
                            continue
                        if state_filter and state_filter not in text.lower():
                            continue
                        instance_rows.append(f"{kind_name}/{name}: {text}")
                    continue
                status, reason = states.get(kind_name, ("not started", ""))
                if not kind_filter or kind_filter == kind_name:
                    status_rows.append(
                        f"{kind_name}: {status}" + (f" — {reason}" if reason else "")
                    )
            for kind_name, meta in self.manifest().items():
                if kind_name in loaded or not self.selected(meta):
                    continue
                if kind_filter and kind_filter != kind_name:
                    continue
                status, reason = states.get(kind_name, ("not loaded", ""))
                status_rows.append(
                    f"{kind_name}: {status}" + (f" — {reason}" if reason else "")
                )
            rows = instance_rows if state_filter else instance_rows + status_rows
            if not rows and total_instances == 0 and not status_rows:
                if not loaded and not self.manifest():
                    return "no emanation kind is discovered"
            summary = (
                f"emanations: {len(loaded)} loaded kind(s) · {total_instances} instance(s) "
                f"({active} active, {queued} queued)"
            )
            if state_filter:
                summary += f" · filtered by state={state_filter}"
            if kind_filter:
                summary += f" · kind={kind_filter}"
            if not rows:
                return summary + "\n(no matching emanation instance)"
            total = len(rows)
            page = rows[start:start + page_size]
            if not page:
                return summary + f"\n(offset {start} is past the {total} matching row(s))"
            lines = [summary, *page]
            end = start + len(page)
            if end < total or start > 0:
                lines.append(
                    f"... rows {start + 1}-{end} of {total} · pass offset={end} for the next page"
                )
            return "\n".join(lines)

        @channel.build.command(always_observe=True)
        async def stop(unique_name: str, reason: str = "") -> str:
            """Stop one instance, queued or running.

            :param unique_name: the full address `kind/name`, as `instances` prints it.
            :param reason: one line recorded with the run's end.
            """
            return await self.stop_emanation(unique_name, reason)

        @channel.build.command(always_observe=True)
        async def stop_kind(kind: str, reason: str = "") -> str:
            """Stop every instance of one kind, queued ones included.

            :param kind: the kind name — one child of this channel.
            :param reason: one line recorded with each run's end.
            """
            return await self.stop_emanation_by_kind(kind, reason)

        @channel.build.command(always_observe=True)
        async def load(text__: str) -> str:
            """Install an emanation kind from your code space — no restart.

            Write the kind (a module-level `EmanationMeta`), then load it:

            - `module` — scan the module's declarations;
            - `module:Class(k=v)` — instantiate a class with literal kwargs;
            - `module:instance` — use a module-level instance.

            The module is reloaded, so loading is how an edit takes effect. Loading a loaded
            kind replaces it; a failed load leaves the current kind in place. `unload` closes a
            loaded kind.

            The spec is the tag's own text, not an attribute.

            :param text__: the load spec.
            """
            return await self.load_spec(text__)

        @channel.build.command(always_observe=True)
        async def unload(kind: str) -> str:
            """Close a loaded kind — its module stops; the declaration stays listed until `load`.

            :param kind: the kind name — one child of this channel.
            """
            return await self.unload(kind)

        @channel.build.command(always_observe=True)
        async def mount(kind: str) -> str:
            """Mount a loaded kind's channel — its instruction, notice and verbs become visible.

            Only mounted kinds are children of this channel. The notice keeps a one-line hint
            (counts and the newest few) for every loaded kind until it is mounted; after
            mounting the hint is dropped, because the channel itself speaks. Mounting is scoped
            to this process; `unload` also unmounts.

            :param kind: the loaded kind to mount — e.g. `commune`.
            """
            return await self.mount(kind)

        @channel.build.command(always_observe=True)
        async def unmount(kind: str) -> str:
            """Unmount a kind's channel — it goes back to a one-line hint on the notice.

            :param kind: the mounted kind to put away.
            """
            return await self.unmount(kind)

        @channel.build.command(always_observe=False)
        async def send(target: str, text__: str = "") -> str:
            """Send a message to one emanation — it lands in `emanation/kind/name:inbox`.

            `target` is `kind/name`, the same address `instances` prints (e.g.
            `explorer/stage3-review`). The message goes to that emanation's own message-box
            inbox: a waiting run wakes on it, a running one reads it at its next wait, and its
            answers and questions come back through the same inbox.

            :param target: the emanation address without the `emanation/` prefix:
                `kind/name`.
            :param text__: the message body (the tag's own text).
            """
            raw = (target or "").strip().strip("/").removeprefix("emanation/")
            parts = raw.split("/")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                return (
                    f"[emanations] `send` wants `kind/name` (as `instances` prints it), "
                    f"got {target!r}"
                )
            kind, name = parts
            if kind not in self.modules():
                loaded = ", ".join(sorted(self.modules())) or "none"
                return f"[emanations] no loaded kind `{kind}` (loaded: {loaded})"
            address = f"emanation/{kind}/{name}"
            from ghoshell_moss.core.blueprint.channel_builder import CommandUtil
            from ghoshell_moss.core.blueprint.message_bus import MessageBus

            try:
                bus = CommandUtil.get_contract(MessageBus)
            except Exception:
                bus = None
            if bus is None:
                return "[emanations] no message bus is mounted — the message was not sent"
            try:
                bus.account(address)
                sender = bus.account(None)
                message = sender.send(address, text__ or "")
            except Exception as error:
                return f"[emanations] could not send to `{address}`: {error}"
            return f"sent #{message.seq} to `{message.room}`"

        async def _kind_hints() -> dict[str, str | None]:
            # One named fragment per loaded kind: its brief while unmounted — counts and the
            # newest few, from memory only (module.brief). Once mounted the fragment is dropped
            # (`None` is a removal), because the channel's own notice now speaks for it. A
            # kind that failed to start is an alarm, not silence: it stays until looked at.
            hints: dict[str, str] = {}
            mounted = self.mounted_kinds()
            states = self.kind_states()
            for kind, module in self.modules().items():
                if kind in mounted:
                    continue
                try:
                    text = module.brief().strip()
                except Exception:
                    self.logger.exception("emanation kind %r brief failed", kind)
                    text = ""
                hints[kind] = text or "idle"
            for kind, (state, reason) in states.items():
                if state == "failed":
                    hints[kind] = f"failed — {reason}" if reason else "failed"
            return hints

        def _catalog() -> str:
            # Static by design: description is why/when, and the live numbers ride the hints.
            loaded = self.modules()
            rows = []
            for kind, meta in self.manifest().items():
                if not self.selected(meta):
                    continue
                marker = "loaded" if kind in loaded else "not loaded"
                rows.append(f"[{kind}]: {meta.description} ([{marker}])")
            return "\n".join(rows) if rows else "no emanation kind discovered"

        async def _notices() -> dict[str, str | None]:
            notices: dict[str, str | None] = {"catalog": _catalog()}
            notices.update(await _kind_hints())
            return notices

        channel.build.named_notices(_notices)
        return channel

