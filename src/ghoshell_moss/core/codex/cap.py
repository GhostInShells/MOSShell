"""The cap face — what ``moss codex cap`` puts in front of a reader.

Rendered here rather than in the CLI so every caller gets the same text: the terminal,
a channel, a test. Nothing in this module reads or scans; it only lays out what
:class:`~ghoshell_moss.core.codex.capspace.CodeSpace` already answered.
"""

from __future__ import annotations

import inspect

from .capspace import PROTOCOL_MODULE, CapSpaceError, CodeSpace, ScanReport

__all__ = ["memory_block", "render_family", "render_space"]

CAP_CLI = "moss codex cap"
"""The command this face is: the handle a reader uses to refresh or go deeper."""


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
            if hit.origin != "space":
                suffix += "  · from the package"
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


def memory_block(space: CodeSpace | None = None) -> str:
    """The same face ``cap`` prints, wrapped as a ``<code_as_prompt>`` memory block.

    One renderer, two consumers: nothing here summarises or reshapes what the command
    says. A missing space renders as an empty string — absence is not worth a line every
    frame — and nothing in here raises, because a code space must not take a session down.
    """
    try:
        space = space or CodeSpace.locate()
        index = space.index()
        source = space.manifest_source()
    except CapSpaceError:
        # Absence is not news. A memory child that says "there is nothing here" on every
        # frame is noise; the command is where a missing space gets reported loudly.
        return ""
    body = _escape(render_space(space, index=index, manifest_source=source))
    return f'<code_as_prompt cli="{CAP_CLI}">\n{body}\n</code_as_prompt>'


def _escape(text: str) -> str:
    """Escape what would read as markup, exactly as the journal does with its prose."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
