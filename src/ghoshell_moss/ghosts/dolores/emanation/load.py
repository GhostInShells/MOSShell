"""Load an emanation kind from the ghost's code space — one spec, one reload, no restart.

This is the runtime half of the same position ``WhenMindflowIdle`` states: MOSS is built for
people who are not programmers, and a boundary such people cannot audit protects nobody. The
real boundaries are ``home/user`` on disk and the hardware; review of dangerous action belongs
to the system bypass watching the runtime from outside, not to a manifest read this process
could always skip. A ghost that can write a kind in its own home should be able to load it;
requiring a restart or a second approval would make the emanation mechanism a developer tool
instead of a capability.

So loading is the moment a change takes effect. The module is reloaded before the declaration
is read, exactly as ``on_idle`` reloads a hook module on install. A kind is a CAP: its class
docstring is the discovery line, and the declaration instance carries the factory.

Spec grammar (the tag's own text, never an attribute)::

    module                      scan the module's module-level declarations
    module:Class(k=v)           instantiate a declaration class with literal kwargs
    module:instance             use a module-level declaration instance as-is

Everything is explicit: a malformed spec raises ``ValueError`` instead of guessing, so a
mistyped class path can never silently become a different kind. The manager owns the
replacement semantics — this module only turns text into declarations.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from ghoshell_common.helpers import import_from_path

from .blueprint import EmanationMeta

__all__ = [
    "EmanationLoadSpec",
    "load_emanation_metas",
    "parse_emanation_load_spec",
]

_MODULE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_ATTR = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


@dataclass(frozen=True)
class EmanationLoadSpec:
    """The parsed form of one `load` body."""

    module: str
    attr: str = ""
    kwargs: dict[str, Any] = field(default_factory=dict)
    scan: bool = False


def parse_emanation_load_spec(text: str) -> EmanationLoadSpec:
    """Parse one `load` body; every form is explicit and a malformed one raises."""
    spec = (text or "").strip()
    if not spec:
        raise ValueError("load needs a module, module:Class, or module:instance spec")
    head, sep, tail = spec.partition(":")
    module = head.strip()
    if not _MODULE.match(module):
        raise ValueError(f"load: {module!r} is not a dotted module path")
    if not sep:
        return EmanationLoadSpec(module=module, scan=True)
    tail = tail.strip()
    if not tail:
        raise ValueError("load: the part after ':' must name a declaration")
    if "(" not in tail:
        if not _ATTR.match(tail):
            raise ValueError(f"load: {tail!r} is not a declaration attribute")
        return EmanationLoadSpec(module=module, attr=tail)
    attr, _, call_tail = tail.partition("(")
    attr = attr.strip()
    if not attr or not _ATTR.match(attr):
        raise ValueError("load: a call needs a declaration name before '('")
    call_tail = call_tail.rstrip()
    if not call_tail.endswith(")"):
        raise ValueError(f"load: call is not closed: {tail!r}")
    kwargs = _parse_kwargs(call_tail[:-1].strip())
    return EmanationLoadSpec(module=module, attr=attr, kwargs=kwargs)


def _parse_kwargs(args: str) -> dict[str, Any]:
    """Only keyword arguments, and only Python literals — the spec is written by hand."""
    if not args:
        return {}
    try:
        call = ast.parse(f"f({args})", mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"load: cannot parse arguments: {exc.msg}") from None
    if not isinstance(call, ast.Call) or call.args:
        raise ValueError("load: only keyword arguments are supported")
    kwargs: dict[str, Any] = {}
    for keyword in call.keywords:
        if keyword.arg is None:
            raise ValueError("load: **kwargs is not supported")
        try:
            kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        except ValueError:
            raise ValueError(f"load: argument {keyword.arg!r} is not a literal") from None
    return kwargs


def load_emanation_metas(spec: EmanationLoadSpec) -> list[EmanationMeta]:
    """Import (or reload) the module and return the declarations the spec names.

    A scan keeps the first declaration per kind: the same instance can be re-exported by two
    modules, and loading it twice would replace it with itself. An explicit attr must be an
    instance or a class; an instance cannot take ``kwargs`` — address its class to build a
    different configuration.
    """
    module = _reload(spec.module)
    if spec.scan:
        metas = _scan_module(module)
        if not metas:
            raise ValueError(f"load: `{spec.module}` declares no EmanationMeta")
        return metas
    value = import_from_path(f"{spec.module}:{spec.attr}")
    if isinstance(value, EmanationMeta):
        if spec.kwargs:
            raise ValueError(
                "load: an emanation instance cannot take kwargs; address its class instead"
            )
        return [value]
    if isinstance(value, type) and issubclass(value, EmanationMeta):
        return [value(**spec.kwargs)]
    raise TypeError(
        f"load: `{spec.module}:{spec.attr}` is not an EmanationMeta instance or subclass"
    )


def _reload(module_name: str) -> ModuleType:
    """Reload an already-imported module — loading is the hot-edit moment, not a cache read."""
    existing = sys.modules.get(module_name)
    if existing is not None:
        return importlib.reload(existing)
    return importlib.import_module(module_name)


def _scan_module(module: ModuleType) -> list[EmanationMeta]:
    """Module-level declarations, first one per kind, in module definition order."""
    found: list[EmanationMeta] = []
    seen: set[str] = set()
    for value in vars(module).values():
        if not isinstance(value, EmanationMeta):
            continue
        kind = value.kind()
        if kind in seen:
            continue
        seen.add(kind)
        found.append(value)
    return found
