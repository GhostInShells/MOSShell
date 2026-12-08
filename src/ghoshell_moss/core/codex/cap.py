"""The cap face — what ``moss codex cap`` puts in front of a reader.

Rendered here rather than in the CLI so every caller gets the same text: the terminal,
a channel, a test. Nothing in this module reads or scans; it only lays out what
:class:`~ghoshell_moss.core.codex.capspace.CodeSpace` already answered.
"""

from __future__ import annotations

import inspect

from .capspace import PROTOCOL_MODULE, CodeSpace, ScanReport

__all__ = ["render_family", "render_space"]


def render_space(space: CodeSpace, *, index: tuple[type, ...], manifest_source: str) -> str:
    """The space: where it is, what its manifest says, which families it declares."""
    lines = [
        f"protocol: {PROTOCOL_MODULE}  (read source for detail)",
        f"manifest: {space.manifest}",
        "",
        "--- manifest ---",
        "```python",
        manifest_source.rstrip(),
        "```",
        "--- CAP ---",
        "",
        f"index — {len(index)} CAP families this space declares",
    ]
    for family in index:
        lines.append(f"  {_import_path(family)}")
        first = (inspect.getdoc(family) or "").splitlines()
        if first:
            lines.append(f"      {first[0]}")
    if not index:
        lines.append("  nothing — the manifest exports no CAP subclass")
    lines += ["", "ask for one family — moss codex cap <module:Class>"]
    return "\n".join(lines)


def _import_path(cls: type) -> str:
    from ghoshell_common.helpers import generate_import_path

    return generate_import_path(cls)


def render_family(report: ScanReport) -> str:
    """One family: where the base came from, who inherits it, what the scan did."""
    lines = ["--- family ---"]
    if report.origin is not None:
        lines.append(f"base: {report.base}  (from {report.origin})")
    else:
        lines.append(f"base: {report.base}")

    if report.hits:
        direct = sum(1 for hit in report.hits if hit.generations == 1)
        lines.append(f"family of {report.base} — {len(report.hits)} found ({direct} direct)")
        for hit in report.hits:
            suffix = "" if hit.generations == 1 else f"  · gen {hit.generations}"
            if hit.via != "ast":
                suffix += "  · by import"
            lines.append(f"  {hit.module}:{hit.klass}{suffix}")
    else:
        lines.append(f"family of {report.base} — nothing found")

    files = "file" if report.scanned == 1 else "files"
    lines.append(
        f"scanned {report.scanned} {files} · skipped {len(report.skipped)}"
        f" · imported {len(report.imported)}"
    )
    for path, reason in report.skipped:
        lines.append(f"  skipped {path}  ({reason})")
    return "\n".join(lines)
