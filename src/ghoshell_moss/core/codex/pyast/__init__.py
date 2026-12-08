"""Python source parsing — the AST face of a code space.

Nothing here imports the code it reads. Every answer is taken off the source:
which classes a file defines, how their bases are written, and which local names
a from-import binds. Importing is the caller's fallback, not this package's job.

The two things this package refuses to guess:

- **A base it cannot name.** ``class X(get_base())`` has no written base; the
  class is marked ``dynamic`` and the decision is left to whoever can import it.
- **Aliasing.** ``from .base import Cap as C`` binds ``C`` to ``Cap``; only an
  alias map can see that, which is why the map is data and matching is a flag.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ClassDef",
    "ParsedModule",
    "inherits",
    "iter_sources",
    "module_name_of",
    "parse_file",
    "parse_source",
]


@dataclass(frozen=True)
class ClassDef:
    """One module-level ``class`` statement, its bases exactly as written."""

    name: str
    bases: tuple[str, ...]
    lineno: int
    dynamic: bool = False
    """A base is not a name or an attribute — a call, a star, a subscript. Unnameable."""
    doc: str = ""
    """The class docstring, cleaned — empty when it has none. For a CAP this is the
    instruction its caller reads, so an empty one is a defect, not a style choice."""


@dataclass(frozen=True)
class ParsedModule:
    """One module's definition face: the classes it defines and the names it imports."""

    module: str
    file: Path
    classes: tuple[ClassDef, ...]
    aliases: Mapping[str, str]
    """Local name -> imported name. ``from .base import Cap as C`` gives ``C -> Cap``."""


def module_name_of(path: Path, root: Path) -> str:
    """The dotted module a file would be imported as, given the space root."""
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def iter_sources(
    root: Path,
    *,
    max_depth: int | None = None,
    private: bool = False,
) -> Iterator[Path]:
    """Every ``.py`` file under ``root``, in path order.

    ``max_depth`` counts directories below ``root`` (a top-level file is depth 0).

    Only a **directory** starting with ``_`` is private: it is an implementation
    detail nobody publishes. A private *module* is still walked — defining a class
    in ``_base.py`` and exporting it from a public module is the ordinary shape,
    so hiding those files would hide the definitions that matter.
    """
    root = Path(root)
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        if max_depth is not None and len(parts) - 1 > max_depth:
            continue
        if not private and any(part.startswith("_") for part in parts[:-1]):
            continue
        yield path


def parse_source(text: str, *, module: str, file: Path) -> ParsedModule | None:
    """Parse one module's source. ``None`` when it does not parse — a read, never a raise."""
    try:
        tree = ast.parse(text, filename=str(file))
    except (SyntaxError, ValueError):
        return None
    classes: list[ClassDef] = []
    aliases: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(_class_def(node))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                aliases[alias.asname or alias.name] = alias.name
    return ParsedModule(
        module=module,
        file=Path(file),
        classes=tuple(classes),
        aliases=aliases,
    )


def parse_file(path: Path, *, root: Path) -> ParsedModule | None:
    """Read and parse one file, deriving its module name from ``root``."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return parse_source(text, module=module_name_of(Path(path), root), file=Path(path))


def inherits(
    cls: ClassDef,
    target: str,
    aliases: Mapping[str, str] | None = None,
    *,
    thorough: bool = False,
) -> bool:
    """Does ``cls`` name ``target`` among its bases?

    Strict compares what the source says: ``CAP`` or ``x.CAP``. Thorough also
    follows the local alias map, so ``class X(C)`` matches when the file imported
    ``C`` from ``Cap``. Nothing is imported either way.
    """
    for base in cls.bases:
        if base == target or base.endswith("." + target):
            return True
        if thorough and aliases and aliases.get(base) == target:
            return True
    return False


def _class_def(node: ast.ClassDef) -> ClassDef:
    bases: list[str] = []
    dynamic = False
    for base in node.bases:
        written = _dotted(base)
        if written is None:
            dynamic = True
        else:
            bases.append(written)
    return ClassDef(
        name=node.name,
        bases=tuple(bases),
        lineno=node.lineno,
        dynamic=dynamic,
        doc=ast.get_docstring(node, clean=True) or "",
    )


def _dotted(node: ast.expr) -> str | None:
    """The dotted source text of a name or attribute chain; ``None`` for anything else."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None
