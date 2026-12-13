"""The workspace ground bucket — a body's place rendered into its epoch.

The bucket is shared by the ego and every emanation, so the tests stay at the helper: no dsh,
no shell. What matters is the boundary (a walk never leaves the home that owns the position),
the empty case (no field is not an error face), and the fact that the face is the full
field-root face at the position, not a second walk.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.ground import (
    render_workspace_ground,
    workspace_ground_boundary,
)


def _ctx(project: Path, ghost: Path) -> DoloresContext:
    async def _refresh() -> None:
        return None

    return DoloresContext(
        project_home=project,
        project_name="moss",
        name="moss",
        mode="default",
        instruction=lambda: "the ghost's face",
        memories=lambda: [],
        refresh_memory=_refresh,
        ghost_home=ghost,
    )


def _ground(path: Path, name: str, body: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "GROUND.md").write_text(
        f"---\nname: {name}\n---\n\n{body}\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_a_workspace_under_the_project_renders_the_project_face(tmp_path: Path):
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    _ground(project, "project", "PROJECT FACE")
    ctx = _ctx(project, ghost)

    messages = await render_workspace_ground(project, ctx)

    assert len(messages) == 1
    assert messages[0].meta.tag == "workspace_ground"
    content = messages[0].to_content_string()
    assert "PROJECT FACE" in content
    assert str(project) in content


@pytest.mark.asyncio
async def test_a_subdirectory_uses_the_nearest_field_above_it(tmp_path: Path):
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    _ground(project, "project", "PROJECT FACE")
    work = project / "packages" / "foo"
    work.mkdir(parents=True)
    ctx = _ctx(project, ghost)

    messages = await render_workspace_ground(work, ctx)

    content = messages[0].to_content_string()
    assert "PROJECT FACE" in content
    assert str(work) in content  # the full face still names the position


@pytest.mark.asyncio
async def test_the_ghost_home_is_the_boundary_when_it_contains_the_workspace(tmp_path: Path):
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    _ground(project, "project", "PROJECT FACE")
    _ground(ghost, "ghost", "GHOST FACE")
    desk = ghost / ".memento" / "explorer" / "branches" / "b1" / "ground"
    desk.mkdir(parents=True)
    ctx = _ctx(project, ghost)

    assert workspace_ground_boundary(desk, ctx) == ghost.resolve()
    messages = await render_workspace_ground(desk, ctx)

    content = messages[0].to_content_string()
    assert "GHOST FACE" in content
    assert "PROJECT FACE" not in content


@pytest.mark.asyncio
async def test_a_workspace_with_no_field_up_to_its_home_has_no_bucket(tmp_path: Path):
    project = tmp_path / "project"
    ghost = project / "ghost"
    project.mkdir()
    work = project / "packages" / "foo"
    work.mkdir(parents=True)
    ctx = _ctx(project, ghost)

    messages = await render_workspace_ground(work, ctx)

    assert messages == []


@pytest.mark.asyncio
async def test_a_workspace_outside_both_homes_has_no_bucket(tmp_path: Path):
    project = tmp_path / "project"
    ghost = tmp_path / "ghost"
    elsewhere = tmp_path / "elsewhere"
    for path in (project, ghost, elsewhere):
        path.mkdir()
    _ground(elsewhere, "elsewhere", "ELSEWHERE FACE")
    ctx = _ctx(project, ghost)

    assert workspace_ground_boundary(elsewhere, ctx) is None
    assert await render_workspace_ground(elsewhere, ctx) == []


def _template(home: Path, name: str, body: str) -> None:
    folder = home / ".grounds"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.md").write_text(
        f"---\nname: {name}\ndescription: a test desk\n---\n\n{body}\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_a_desk_without_own_ground_uses_its_template(tmp_path: Path):
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    _ground(project, "project", "PROJECT FACE")
    _ground(ghost, "ghost", "GHOST FACE")
    _template(ghost, "explorer-desk", "DESK TEMPLATE")
    desk = ghost / ".memento" / "explorer" / "branches" / "b1" / "ground"
    desk.mkdir(parents=True)
    ctx = _ctx(project, ghost)

    messages = await render_workspace_ground(desk, ctx, template="explorer-desk")

    content = messages[0].to_content_string()
    assert "DESK TEMPLATE" in content
    assert "GHOST FACE" not in content
    assert str(desk) in content


@pytest.mark.asyncio
async def test_a_desk_with_own_ground_overrides_the_template(tmp_path: Path):
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    _ground(ghost, "ghost", "GHOST FACE")
    _template(ghost, "explorer-desk", "DESK TEMPLATE")
    desk = ghost / ".memento" / "explorer" / "branches" / "b1" / "ground"
    _ground(desk, "desk", "DESK FACE")
    ctx = _ctx(project, ghost)

    messages = await render_workspace_ground(desk, ctx, template="explorer-desk")

    content = messages[0].to_content_string()
    assert "DESK FACE" in content
    assert "DESK TEMPLATE" not in content
