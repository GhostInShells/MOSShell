"""Export MOSS skills into another harness's skill roots.

A skill is read here only as files: each ``<category>/<name>/SKILL.md`` is copied to the
target root as ``<name>/SKILL.md``, with the frontmatter narrowed to what that harness
validates. Nothing runs, nothing is deleted, and the source tree is never modified.

The target roots are the ones the harnesses themselves document — no moss-specific layout:

- dsh scans ``<project>/.agents/skills``, ``~/.agents/skills`` (and its own ``.dsh`` dirs);
- Claude Code scans ``<project>/.claude/skills``, ``~/.claude/skills``.

Anything else is a directory path, written verbatim, so a harness we have not met yet can
still be served.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import frontmatter

__all__ = [
    "TARGET_ROOTS",
    "ExportResult",
    "export_skills",
    "resolve_target_root",
    "source_root",
]

# Kept in the shape each harness documents. `project` is relative to the project root,
# `user` starts from the home directory.
TARGET_ROOTS: dict[str, dict[str, str]] = {
    "dsh": {"project": ".agents/skills", "user": "~/.agents/skills"},
    "claude": {"project": ".claude/skills", "user": "~/.claude/skills"},
}

# Claude's validator only reads name/description (and a short allow-list); extra keys are
# noise at best. dsh keeps unknown keys in the skill's metadata, so it gets them.
_STRICT_TARGETS = ("claude",)


@dataclass(frozen=True)
class ExportResult:
    """One skill's fate — the plan when ``dry_run``, the outcome when not."""

    skill: str
    source: Path
    target: Path
    action: str  # "write" | "unchanged" | "exists"

    @property
    def written(self) -> bool:
        return self.action == "write"


def source_root() -> Path:
    """The bundled skills — the same tree ``moss skills list`` reads."""
    return Path(__file__).resolve().parent / "skills"


def resolve_target_root(target: str, *, scope: str = "project", cwd: Path | None = None) -> Path:
    """Where a target harness looks for skills.

    ``target`` is a known harness (``dsh`` / ``claude``) or a directory path. A known
    harness needs a valid ``scope``; a path ignores it, because a caller naming a
    directory has already decided where the files go.
    """
    if target in TARGET_ROOTS:
        if scope not in ("project", "user"):
            raise ValueError(f"scope must be 'project' or 'user', not {scope!r}")
        rel = TARGET_ROOTS[target][scope]
        if scope == "user":
            return Path(rel).expanduser().resolve()
        base = (cwd or Path.cwd()).resolve()
        return (base / rel).resolve()
    path = Path(target).expanduser()
    return path.resolve()


def export_skills(
    target: str,
    *,
    root: Path | str | None = None,
    scope: str = "project",
    skills: list[str] | None = None,
    force: bool = False,
    dry_run: bool = True,
    cwd: Path | str | None = None,
) -> list[ExportResult]:
    """Copy skills into ``target``'s root; never deletes and never touches the source.

    ``dry_run`` (the default) computes the whole plan without writing. An existing file
    with identical content is ``unchanged``; one with different content is ``exists``
    unless ``force`` says to replace it — an export must not silently overwrite a copy
    somebody is already maintaining.
    """
    target_root = resolve_target_root(
        target, scope=scope, cwd=Path(cwd) if cwd is not None else None
    )
    base = Path(root).resolve() if root is not None else source_root()
    results: list[ExportResult] = []
    seen: dict[str, Path] = {}

    for source, post in _load(base):
        name = str(post.get("name") or source.parent.name).strip()
        if not name:
            raise ValueError(f"skill without a name: {source}")
        if name in seen:
            raise ValueError(
                f"two skills export to the same name {name!r}: {seen[name]} and {source}"
            )
        seen[name] = source
        if skills is not None and name not in skills:
            continue
        text = _render(post, target=target, source=source)
        destination = target_root / name / "SKILL.md"
        if destination.exists():
            same = destination.read_text(encoding="utf-8") == text
            action = "unchanged" if same else ("write" if force else "exists")
        else:
            action = "write"
        if action == "write" and not dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text, encoding="utf-8")
        results.append(
            ExportResult(skill=name, source=source, target=destination, action=action)
        )
    return results


def _load(base: Path) -> list[tuple[Path, frontmatter.Post]]:
    if not base.is_dir():
        raise FileNotFoundError(f"skills root not found: {base}")
    loaded = []
    for path in sorted(base.rglob("SKILL.md")):
        post = frontmatter.load(str(path))
        if not post.get("name") and not post.get("description"):
            raise ValueError(f"SKILL.md without frontmatter: {path}")
        loaded.append((path, post))
    return loaded


def _render(post: frontmatter.Post, *, target: str, source: Path) -> str:
    metadata: dict = {"name": post.get("name") or source.parent.name}
    description = post.get("description")
    if description is not None:
        metadata["description"] = description
    if target not in _STRICT_TARGETS:
        for key, value in post.metadata.items():
            if key not in metadata:
                metadata[key] = value
    body = post.content if post.content.endswith("\n") else post.content + "\n"
    return frontmatter.dumps(frontmatter.Post(body, **metadata)) + "\n"
