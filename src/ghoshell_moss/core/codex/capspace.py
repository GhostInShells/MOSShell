"""The code space — one root, one manifest, and the CAP families the manifest indexes.

Two modules carry the name ``code_as_prompt`` and they are not the same thing:

- ``ghoshell_moss.code_as_prompt`` is the **protocol**: what a CAP is and the rules for
  writing one. One copy, in the framework, read by anyone who wants the doctrine.
- ``code_as_prompt`` at the root of a ghost home's ``python/src`` is the **manifest**:
  the module that tells a running project which cap families exist here. Importing it
  is also how the space is found — its directory is the root.

Scanning reads source. An import happens only in thorough mode, and only for a class
whose base the parser cannot name.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from .pyast import ClassDef, ParsedModule, inherits, iter_sources, parse_file

__all__ = [
    "MANIFEST_FILE",
    "MANIFEST_MODULE",
    "PROTOCOL_MODULE",
    "CapSpaceError",
    "CodeSpace",
    "FamilyHit",
    "ScanReport",
]

MANIFEST_MODULE = "code_as_prompt"
"""The manifest a running project puts at the root of its code space."""

MANIFEST_FILE = f"{MANIFEST_MODULE}.py"

PROTOCOL_MODULE = "ghoshell_moss.code_as_prompt"
"""The protocol: one module, one copy, no per-space variant."""

Progress = Callable[[Path], None]
"""Called once per parsed file, as the walk goes. Printing it is the caller's business."""


class CapSpaceError(Exception):
    """The space cannot be located, or the thing asked of it does not exist."""


@dataclass(frozen=True)
class FamilyHit:
    """One class the scan believes inherits the base."""

    module: str
    file: Path
    klass: str
    lineno: int
    bases: tuple[str, ...]
    via: str
    """``ast`` when the source settled it, ``import`` when only the object could."""
    generations: int = 1
    """1 = a direct child. Above 1 the match is by base *name*, not by object."""
    origin: str = "space"
    """``space`` when the class's own file sits under the root, ``package`` when this
    space re-exports a class defined elsewhere. A reader needs both facts: the class is
    what they install, the origin is what they can edit."""

    doc: str = ""
    """The class docstring — for a CAP it IS the instruction, so it travels with the hit.""" 


@dataclass(frozen=True)
class ScanReport:
    """What a scan saw — data, not a rendering.

    ``scanned`` counts parsed files; ``skipped`` names every file that was left out
    and why. A scanner that does not say both numbers cannot be trusted to have
    looked, so they travel together.
    """

    base: str
    base_path: str
    """The base as an import address — ``module:Class`` — the handle a reader can use."""
    origin: Path | None
    hits: tuple[FamilyHit, ...]
    scanned: int
    skipped: tuple[tuple[str, str], ...]
    imported: tuple[str, ...]
    """Modules imported for the fallback — empty in strict mode."""

    @property
    def ast_hits(self) -> int:
        return sum(1 for hit in self.hits if hit.via == "ast")

    @property
    def import_hits(self) -> int:
        return sum(1 for hit in self.hits if hit.via == "import")


@dataclass(frozen=True)
class CodeSpace:
    """Where a ghost's code lives, and the manifest that marks it."""

    root: Path
    manifest: Path
    module: str = MANIFEST_MODULE

    @classmethod
    def at(cls, root: str | Path, manifest: str | Path | None = None) -> CodeSpace:
        """Build a space from a known directory — for tests and for explicit callers."""
        root = Path(root).resolve()
        return cls(
            root=root,
            manifest=Path(manifest).resolve() if manifest else root / MANIFEST_FILE,
        )

    @classmethod
    def locate(cls, module: str = MANIFEST_MODULE) -> CodeSpace:
        """Find the space by importing its manifest — the only admission test."""
        try:
            imported = importlib.import_module(module)
        except ImportError as exc:
            raise CapSpaceError(
                f"`{module}` is not importable, so there is no code space here: {exc}"
            ) from exc
        file = getattr(imported, "__file__", None)
        if not file:
            raise CapSpaceError(f"`{module}` has no __file__; it is not a source module")
        manifest = Path(file).resolve()
        return cls(root=manifest.parent, manifest=manifest, module=module)

    # ── what the space declares ──────────────────────────────────────

    def index(self) -> tuple[type, ...]:
        """The CAP subclasses the manifest exports — the families this space uses.

        The manifest may hold anything else it likes; only CAP subclasses are the
        index, because those are the bases a scan can be asked about.
        """
        from ghoshell_moss.code_as_prompt import CAP

        try:
            module = importlib.import_module(self.module)
        except ImportError as exc:
            raise CapSpaceError(f"`{self.module}` is not importable: {exc}") from exc
        names = getattr(module, "__all__", None)
        if names is None:
            names = [name for name in vars(module) if not name.startswith("_")]
        found = [getattr(module, name, None) for name in names]
        families = {
            value
            for value in found
            if isinstance(value, type) and issubclass(value, CAP) and value is not CAP
        }
        return tuple(sorted(families, key=lambda cls: cls.__name__))

    def manifest_source(self) -> str:
        """The manifest's source, exactly as ``inspect.getsource`` returns it."""
        try:
            module = importlib.import_module(self.module)
        except ImportError as exc:
            raise CapSpaceError(f"`{self.module}` is not importable: {exc}") from exc
        return inspect.getsource(module)

    # ── what it inherits ─────────────────────────────────────────────

    def scan(
        self,
        base: type | str,
        *,
        thorough: bool = False,
        max_depth: int | None = None,
        generations: int | None = None,
        private: bool = False,
        exclude_manifest: bool = True,
        progress: Progress | None = None,
    ) -> ScanReport:
        """Every class under this space that inherits ``base``.

        Two different depths, two different questions:

        - ``max_depth`` bounds the **walk** — how deep under the root to look.
        - ``generations`` bounds the **family** — ``1`` is the direct children only,
          ``None`` walks the whole lineage.

        Strict mode compares the source: ``CAP`` or ``x.CAP``. Thorough mode also
        follows the file's alias map, and imports a module when a class's base is
        something the parser cannot name at all.

        Beyond one generation the match is by **name**: the parser knows that
        ``class B(A)`` and that ``A`` inherits the base, not that two ``A``s are the
        same object. ``generations`` on each hit is what makes that auditable.
        """
        target = base if isinstance(base, str) else base.__name__
        import_path = base if isinstance(base, str) else _generate_import_path(base)
        origin = None if isinstance(base, str) else _origin_of(base)

        hits: list[FamilyHit] = []
        records: list[tuple[ParsedModule, ClassDef]] = []
        skipped: list[tuple[str, str]] = []
        imported: list[str] = []
        scanned = 0

        for path in iter_sources(self.root, max_depth=max_depth, private=private):
            if exclude_manifest and path.resolve() == self.manifest:
                # The manifest declares the families; it is not one of them. Its own
                # classes still join the lineage — otherwise a grandchild whose parent
                # is declared there loses its parents.
                skipped.append((str(path), "the manifest"))
                declared = parse_file(path, root=self.root)
                if declared is not None:
                    records.extend((declared, cls) for cls in declared.classes)
                continue
            parsed = parse_file(path, root=self.root)
            if parsed is None:
                skipped.append((str(path), "unparsed"))
                continue
            scanned += 1
            if progress is not None:
                progress(path)

            unnamed: list[ClassDef] = []
            for cls in parsed.classes:
                records.append((parsed, cls))
                if inherits(cls, target, parsed.aliases, thorough=thorough):
                    hits.append(_hit(parsed, cls, "ast"))
                elif cls.dynamic and thorough:
                    unnamed.append(cls)

            if unnamed and not isinstance(base, str):
                module = _import_module(parsed.module, skipped)
                if module is None:
                    continue
                imported.append(parsed.module)
                for cls in unnamed:
                    if _is_subclass(module, cls.name, base):
                        hits.append(_hit(parsed, cls, "import"))

        if not isinstance(base, str):
            # Source cannot see a re-export: a package that names a mechanism in its
            # ``__init__`` declares it for this space without a class statement to parse.
            # Those modules are already in memory (the manifest imported them), so the
            # answer is read off the live namespaces instead of the files.
            hits.extend(self._declared_hits(base, imported))

        if generations != 1:
            hits = _expand_lineage(
                records, hits, target=target, limit=generations, thorough=thorough
            )
            if exclude_manifest:
                hits = [hit for hit in hits if hit.file.resolve() != self.manifest]

        # One class can be reached twice — once from its source, once from a namespace that
        # re-exports it. Keying on the class's own address (file, line, name) rather than on
        # the module it was seen through is what makes those two one class instead of two.
        # The source wins: it is where the reader can change it.
        unique: dict[tuple[str, int, str], FamilyHit] = {}
        for hit in hits:
            key = (str(hit.file.resolve()) if hit.file else "", hit.lineno, hit.klass)
            unique.setdefault(key, hit)
        hits = list(unique.values())

        if not hits and isinstance(base, type) and _is_cap(base):
            # Nothing inherits it, and it is itself a CAP — then the answer to "which CAPs
            # are here" is the class asked about. A leaf is a family of one; saying "not
            # found" about a class that is standing right there is the wrong sentence.
            hits = [_object_hit(base, base.__module__, self.root, via="base", generations=0)]

        hits.sort(key=lambda hit: (hit.generations, hit.module, hit.lineno, hit.klass))
        return ScanReport(
            base=target,
            base_path=import_path,
            origin=origin,
            hits=tuple(hits),
            scanned=scanned,
            skipped=tuple(skipped),
            imported=tuple(imported),
        )

    def _declared_hits(self, base: type, imported: list[str]) -> list[FamilyHit]:
        """Classes the already-imported modules hold — the ones source cannot show.

        The manifest's ``import`` lines are what put a home package in memory, so this walk
        costs nothing: it reads namespaces that already exist. Only modules under the root
        are walked — a package the kernel owns is not part of this space, even when a home
        module re-exports from it. The base itself is excluded: the reader asked who inherits
        it, not where it is defined.
        """
        root = self.root.resolve()
        seen: set[str] = set()
        queue: list[ModuleType] = []
        try:
            queue.append(importlib.import_module(self.module))
        except ImportError:
            return []
        found: dict[tuple[str, str], FamilyHit] = {}
        while queue:
            module = queue.pop()
            name = getattr(module, "__name__", "")
            if name in seen:
                continue
            seen.add(name)
            local = 0
            for value in list(vars(module).values()):
                if isinstance(value, ModuleType):
                    file = getattr(value, "__file__", None)
                    if file and Path(file).resolve().is_relative_to(root):
                        queue.append(value)
                    continue
                if not isinstance(value, type) or value is base:
                    continue
                try:
                    inherits_base = issubclass(value, base)
                except TypeError:
                    continue
                if not inherits_base:
                    continue
                key = (value.__module__, value.__qualname__)
                if key in found:
                    continue
                local += 1
                found[key] = _object_hit(value, name, root, via="import")
            if local and name not in imported:
                imported.append(name)
        return list(found.values())



def _hit(parsed: ParsedModule, cls: ClassDef, via: str, generations: int = 1) -> FamilyHit:
    return FamilyHit(
        module=parsed.module,
        file=parsed.file,
        klass=cls.name,
        lineno=cls.lineno,
        bases=cls.bases,
        via=via,
        generations=generations,
        doc=cls.doc,
    )


def _line_of(value: type) -> int:
    """Where a class starts, for a hit that never came from a parsed file."""
    try:
        return inspect.getsourcelines(value)[1]
    except (OSError, TypeError):
        return 0


def _origin_of_object(value: type, root: Path) -> str:
    """Where a class's own file lives: inside the space, or in a package this space uses."""
    module = sys.modules.get(value.__module__)
    file = getattr(module, "__file__", None) if module is not None else None
    if not file:
        return "package"
    try:
        return "space" if Path(file).resolve().is_relative_to(root) else "package"
    except OSError:
        return "package"


def _expand_lineage(
    records: list[tuple[ParsedModule, ClassDef]],
    hits: list[FamilyHit],
    *,
    target: str,
    limit: int | None,
    thorough: bool,
) -> list[FamilyHit]:
    """Grow the family by base name until it stops growing, or ``limit`` generations.

    Nothing is imported: a class joins when one of its bases *carries the name* of an
    already-found member. That is why every grown hit keeps its generation — a
    grandchild matched through a common name should look checkable, not certain.
    """
    # Generation 0 is the base itself. Without this seed a grandchild is unreachable:
    # the intermediate base may live in the manifest or in the framework, neither of
    # which produces hits.
    known: dict[str, int] = {target: 0}
    for hit in hits:
        known[hit.klass] = min(known.get(hit.klass, hit.generations), hit.generations)
    matched = {(hit.module, hit.klass) for hit in hits}
    grown = list(hits)
    changed = True
    while changed:
        changed = False
        for parsed, cls in records:
            key = (parsed.module, cls.name)
            if key in matched:
                continue
            parent = _parent_generation(cls, parsed.aliases, known, thorough=thorough)
            if parent is None:
                continue
            generation = parent + 1
            if limit is not None and generation > limit:
                continue
            grown.append(_hit(parsed, cls, "ast", generation))
            matched.add(key)
            known[cls.name] = min(known.get(cls.name, generation), generation)
            changed = True
    return grown


def _parent_generation(
    cls: ClassDef,
    aliases,
    known: dict[str, int],
    *,
    thorough: bool,
) -> int | None:
    best: int | None = None
    for base in cls.bases:
        names = [base, base.rsplit(".", 1)[-1]]
        resolved = aliases.get(base) if thorough else None
        if resolved:
            names.append(resolved)
        for name in names:
            if name in known:
                best = known[name] if best is None else min(best, known[name])
    return best


def _is_cap(value: type) -> bool:
    from ghoshell_moss.code_as_prompt import CAP

    try:
        return issubclass(value, CAP) and value is not CAP
    except TypeError:
        return False


def _object_hit(value: type, module: str, root: Path, *, via: str, generations: int = 1) -> FamilyHit:
    """A hit read off a live class object — the fallback source can never reach."""
    file = getattr(sys.modules.get(value.__module__), "__file__", None)
    return FamilyHit(
        module=module,
        file=Path(file).resolve() if file else Path(""),
        klass=value.__name__,
        lineno=_line_of(value),
        bases=tuple(item.__name__ for item in value.__bases__),
        via=via,
        generations=generations,
        origin=_origin_of_object(value, root),
        doc=(inspect.getdoc(value) or "").strip(),
    )


def _generate_import_path(cls: type) -> str:
    from ghoshell_common.helpers import generate_import_path

    return generate_import_path(cls)


def _origin_of(base: type) -> Path | None:
    try:
        return Path(inspect.getfile(base)).resolve()
    except TypeError:
        return None


def _import_module(module: str, skipped: list[tuple[str, str]]) -> ModuleType | None:
    try:
        return importlib.import_module(module)
    except Exception as exc:  # any import failure is a skip, never a crash
        skipped.append((module, f"import failed: {exc}"))
        return None


def _is_subclass(module: ModuleType, name: str, base: type) -> bool:
    obj = getattr(module, name, None)
    return isinstance(obj, type) and issubclass(obj, base) and obj is not base

