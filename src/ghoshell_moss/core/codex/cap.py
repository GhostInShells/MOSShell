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
    lines += [
        "",
        "one family — moss codex cap <module:Class> lists its subclasses;",
        "             moss codex get-source <module:Class> prints its source.",
    ]
    return "\n".join(lines)


def _import_path(cls: type) -> str:
    from ghoshell_common.helpers import generate_import_path

    return generate_import_path(cls)


def render_family(report: ScanReport) -> str:
    """One family: the base's address, then every subclass as address + line + docstring.

    An address is ``module:Class`` — the same string a caller installs by, so nothing here
    repeats a path: the module names the file, and the root names where the module starts.
    The docstring is printed because for a CAP it is not documentation, it is the
    instruction the model reads; a hit without one is marked, not silently passed over.
    """
    lines = ["--- family ---", f"base: {report.base_path}"]
    if report.hits:
        lines.append("")
    for hit in report.hits:
        marks = []
        if hit.generations > 1:
            marks.append(f"gen {hit.generations}")
        if hit.via == "import":
            marks.append("by import")
        if hit.origin != "space":
            marks.append("from the package")
        suffix = f"  · {' · '.join(marks)}" if marks else ""
        line = f"  {hit.module}:{hit.klass}"
        if hit.lineno:
            line += f"  L{hit.lineno}"
        lines.append(line + suffix)
        doc = (hit.doc or "").strip()
        if not doc:
            lines.append("    ⚠ no docstring — a CAP's docstring is the instruction its caller reads")
            continue
        for doc_line in doc.splitlines():
            lines.append(f"    {doc_line}".rstrip())

    lines.append("")
    files = "file" if report.scanned == 1 else "files"
    lines.append(f"scanned {report.scanned} {files}")
    # The manifest is always skipped — that is the design, not a finding. A file that could
    # not be read or parsed is a hole in the answer, so it is the only skip worth a line.
    for path, reason in report.skipped:
        if reason == "the manifest":
            continue
        lines.append(f"  {reason}: {path}")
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
