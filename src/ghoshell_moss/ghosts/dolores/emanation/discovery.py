"""Discovery for emanation modules — a package scan and a ghost-home directory scan.

Two sources, one contract. A shipped kind lives in the ``kinds`` package and is imported the
ordinary way; a ghost-authored kind lives under the ghost home's ``DOLORES/emanations`` tree
and is **compiled from the file** into a synthetic module name, so the file on disk is the
source of truth and a reload never has to touch ``sys.modules`` or decide what a "real"
module import would cache.

Disciplines:

- identity is ``EmanationMeta.kind()`` / ``conf_name()``, never the file path — a moved file
  keeps its config;
- one broken file yields one error entry and does not stop the rest of the scan;
- an unchanged file (same mtime and size) is not recompiled;
- a reload replaces the class only for **future** instances; live instances keep running
  the class they were created with.
"""

from __future__ import annotations

import logging
import types
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ghoshell_moss.contracts.configs import ConfigStore
from ghoshell_moss.core.codex.discover import scan_package

from .module import EmanationMeta

__all__ = [
    "EMANATION_KINDS_PACKAGE",
    "DiscoveredEmanation",
    "EmanationDiscovery",
    "load_config",
]

EMANATION_KINDS_PACKAGE = "ghoshell_moss.ghosts.dolores.emanation.kinds"
"""The shipped kinds. An empty package is legal: the ghost home supplies its own."""

_LOGGER = logging.getLogger("moss")


@dataclass
class DiscoveredEmanation:
    """One discovery result: a meta and where it came from, or the error that stopped it."""

    found_at: Path
    import_path: str
    meta: EmanationMeta | None = None
    error: Exception | None = None

    @property
    def kind(self) -> str:
        return self.meta.kind() if self.meta is not None else ""

    @property
    def is_error(self) -> bool:
        return self.error is not None


@dataclass
class _CachedFile:
    """One file's last compile result, keyed by (mtime_ns, size)."""

    mtime_ns: int
    size: int
    module_name: str
    metas: list[tuple[str, EmanationMeta]] = field(default_factory=list)
    error: Exception | None = None


class EmanationDiscovery:
    """Scan the shipped package and the ghost's own emanation tree.

    The object is long-lived on purpose: the per-file cache is what makes a rescan cheap,
    and it is also what makes hot reload explicit — a file is recompiled exactly when its
    mtime or size changed.
    """

    def __init__(
            self,
            *,
            package: str | None = None,
            roots: Iterable[str | Path] = (),
            logger: logging.Logger | None = None,
    ) -> None:
        self._package = package
        self._roots = [Path(root) for root in roots]
        self._cache: dict[Path, _CachedFile] = {}
        self._logger = logger or _LOGGER

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    @property
    def roots(self) -> list[Path]:
        return list(self._roots)

    # ── public ───────────────────────────────────────────────────────

    def discover(self) -> list[DiscoveredEmanation]:
        """One snapshot of every kind reachable right now, errors included."""
        found: list[DiscoveredEmanation] = []
        if self._package:
            found.extend(self._scan_package(self._package))
        for root in self._roots:
            found.extend(self._scan_root(root))
        return self._dedupe(found)

    def forget(self, path: str | Path) -> None:
        """Drop one file's cache entry — a forced recompile on the next scan."""
        self._cache.pop(Path(path), None)

    # ── package source ───────────────────────────────────────────────

    def _scan_package(self, package: str) -> Iterator[DiscoveredEmanation]:
        errors: list = []
        for module_manifest in scan_package(
                package, max_depth=2, strict=False, errors=errors,
        ):
            found_at = Path(module_manifest.file_path) if module_manifest.file_path else Path(package)
            try:
                for name, obj in module_manifest.iter_members(respect_all=True):
                    if isinstance(obj, EmanationMeta):
                        yield DiscoveredEmanation(
                            found_at=found_at,
                            import_path=f"{module_manifest.module_path}:{name}",
                            meta=obj,
                        )
            except Exception as error:  # a broken module is data, not a crash
                yield DiscoveredEmanation(
                    found_at=found_at,
                    import_path=module_manifest.module_path,
                    error=error,
                )
        for scan_error in errors:
            yield DiscoveredEmanation(
                found_at=Path(package),
                import_path=scan_error.module_path,
                error=scan_error.exception,
            )

    # ── directory source (ghost home) ────────────────────────────────

    def _scan_root(self, root: Path) -> Iterator[DiscoveredEmanation]:
        if not root.is_dir():
            return
        for path in sorted(root.rglob("*.py")):
            if path.name.startswith("_") or "__pycache__" in path.parts:
                continue
            yield from self._scan_file(path)

    def _scan_file(self, path: Path) -> Iterator[DiscoveredEmanation]:
        try:
            stat = path.stat()
        except OSError as error:
            yield DiscoveredEmanation(found_at=path, import_path=str(path), error=error)
            return

        cached = self._cache.get(path)
        if (
                cached is not None
                and cached.mtime_ns == stat.st_mtime_ns
                and cached.size == stat.st_size
        ):
            yield from _entries_from_cache(path, cached)
            return

        module_name = f"dolores_emanation_{path.stem}_{abs(hash(str(path))) & 0xFFFF:04x}"
        try:
            module = _load_file(path, module_name)
        except Exception as error:
            entry = _CachedFile(stat.st_mtime_ns, stat.st_size, module_name, error=error)
            self._cache[path] = entry
            yield from _entries_from_cache(path, entry)
            return

        metas: list[tuple[str, EmanationMeta]] = []
        for name, obj in vars(module).items():
            if isinstance(obj, EmanationMeta):
                metas.append((name, obj))
        entry = _CachedFile(stat.st_mtime_ns, stat.st_size, module_name, metas=metas)
        self._cache[path] = entry
        yield from _entries_from_cache(path, entry)

    # ── dedupe ───────────────────────────────────────────────────────

    def _dedupe(self, found: list[DiscoveredEmanation]) -> list[DiscoveredEmanation]:
        """First declaration wins; a second one becomes an error entry.

        Two files declaring the same kind is a configuration mistake with no safe default:
        silently merging them would make the kind's behavior depend on scan order.
        """
        seen: dict[str, DiscoveredEmanation] = {}
        result: list[DiscoveredEmanation] = []
        for entry in found:
            if entry.meta is None:
                result.append(entry)
                continue
            kind = entry.meta.kind()
            first = seen.get(kind)
            if first is None:
                seen[kind] = entry
                result.append(entry)
                continue
            result.append(DiscoveredEmanation(
                found_at=entry.found_at,
                import_path=entry.import_path,
                error=RuntimeError(
                    f"duplicate emanation kind {kind!r}: already declared at "
                    f"{first.import_path}"
                ),
            ))
        return result


def _entries_from_cache(path: Path, cached: _CachedFile) -> Iterator[DiscoveredEmanation]:
    if cached.error is not None:
        yield DiscoveredEmanation(found_at=path, import_path=str(path), error=cached.error)
        return
    if not cached.metas:
        # A file with no declaration is legal (a helper module next to a kind).
        return
    for name, meta in cached.metas:
        yield DiscoveredEmanation(
            found_at=path,
            import_path=f"{cached.module_name}:{name}",
            meta=meta,
        )


def _load_file(path: Path, module_name: str) -> types.ModuleType:
    """Compile one file into a synthetic module — no sys.modules, no import cache.

    The module is not registered anywhere: it exists only long enough to collect the
    ``EmanationMeta`` declarations in its namespace. Kinds must import their dependencies by
    absolute path (the ``DOLORES`` tree is on ``sys.path``); a relative import from a kind
    file would need a package context this loader deliberately does not fake.
    """
    source = path.read_text(encoding="utf-8")
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    module.__package__ = ""
    # Deliberate: a kind file is compiled into a throwaway module so a rescan cannot be
    # shadowed by the import cache. The file is the ghost's own code under its home.
    exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102
    return module


def load_config(
        meta: EmanationMeta,
        store: ConfigStore,
        *,
        logger: logging.Logger | None = None,
) -> EmanationMeta:
    """Read the kind's config from the store, seeding it on first use.

    A file that fails validation (an old schema after a kind changed) must not take the
    ghost down and must not be overwritten: log it, use the declaration's defaults for this
    boot, and leave the file for the human to fix.
    """
    log = logger or _LOGGER
    try:
        return store.get_or_create(meta)
    except Exception:
        log.exception(
            "emanation config %r is unusable; falling back to the declaration defaults",
            meta.conf_name(),
        )
        return meta
