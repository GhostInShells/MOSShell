"""Exporting skills into another harness's root — the plan, the write, the idempotence."""

from __future__ import annotations

from pathlib import Path

import frontmatter
import pytest

from ghoshell_moss.cli.skills_export import export_skills, resolve_target_root


def _skill(root: Path, category: str, name: str, description: str = "Use when testing.") -> Path:
    path = root / category / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        frontmatter.dumps(
            frontmatter.Post(
                "# body\n\nSome experience.\n",
                name=name,
                description=description,
                moss_version="0.1.0b3",
                level="L1",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_export_plans_without_writing_by_default(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _skill(source, "project", "alpha")
    project = tmp_path / "project"
    project.mkdir()

    results = export_skills("dsh", root=source, cwd=project)

    assert [entry.action for entry in results] == ["write"]
    assert results[0].target == project / ".agents" / "skills" / "alpha" / "SKILL.md"
    assert not results[0].target.exists()


def test_export_writes_the_target_root_and_narrows_frontmatter(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _skill(source, "project", "alpha")

    results = export_skills("dsh", root=source, cwd=tmp_path, dry_run=False)
    written = results[0].target
    post = frontmatter.load(str(written))
    assert post["name"] == "alpha"
    assert post["description"] == "Use when testing."
    assert post["level"] == "L1"  # dsh keeps unknown keys as metadata

    claude = export_skills("claude", root=source, cwd=tmp_path, dry_run=False)[0].target
    claude_post = frontmatter.load(str(claude))
    assert claude_post["name"] == "alpha"
    assert "level" not in claude_post.metadata  # claude validates a small allow-list


def test_export_is_idempotent_and_refuses_to_clobber_without_force(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _skill(source, "project", "alpha")

    export_skills("dsh", root=source, cwd=tmp_path, dry_run=False)
    again = export_skills("dsh", root=source, cwd=tmp_path, dry_run=False)
    assert again[0].action == "unchanged"

    target = again[0].target
    target.write_text("---\nname: alpha\n---\n\nedited by hand\n", encoding="utf-8")
    blocked = export_skills("dsh", root=source, cwd=tmp_path, dry_run=False)
    assert blocked[0].action == "exists"
    assert "edited by hand" in target.read_text(encoding="utf-8")

    forced = export_skills("dsh", root=source, cwd=tmp_path, dry_run=False, force=True)
    assert forced[0].action == "write"
    assert "edited by hand" not in target.read_text(encoding="utf-8")


def test_export_accepts_a_directory_path_as_the_target(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _skill(source, "audio", "beta")
    destination = tmp_path / "somewhere"

    results = export_skills(str(destination), root=source, dry_run=False)

    assert results[0].target == destination / "beta" / "SKILL.md"
    assert results[0].target.exists()


def test_two_skills_with_one_name_are_refused(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _skill(source, "project", "alpha")
    _skill(source, "audio", "alpha")

    with pytest.raises(ValueError, match="same name"):
        export_skills("dsh", root=source, cwd=tmp_path)


def test_resolve_target_root_follows_the_harness_conventions(tmp_path: Path) -> None:
    assert resolve_target_root("dsh", cwd=tmp_path) == tmp_path / ".agents" / "skills"
    assert resolve_target_root("claude", cwd=tmp_path) == tmp_path / ".claude" / "skills"
