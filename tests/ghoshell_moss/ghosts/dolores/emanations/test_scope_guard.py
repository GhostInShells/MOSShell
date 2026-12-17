"""The home write guard — a writable scope never gives away a home root."""

from __future__ import annotations

from pathlib import Path

from ghoshell_moss.ghosts.dolores.emanation.scope import home_write_guard


def test_guard_refuses_homes_and_their_ancestors_and_allows_children(tmp_path: Path):
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    pkg = project / "pkg"
    ghost.mkdir(parents=True)
    pkg.mkdir(parents=True)

    project_refused = home_write_guard(project, project, ghost)
    ghost_refused = home_write_guard(ghost, project, ghost)
    ancestor_refused = home_write_guard(tmp_path, project, ghost)
    covering_ghost_refused = home_write_guard(project / ".moss", project, ghost)

    assert project_refused is not None and "project home" in project_refused
    assert ghost_refused is not None and "ghost home" in ghost_refused
    assert ancestor_refused is not None
    assert covering_ghost_refused is not None and "ghost home" in covering_ghost_refused
    assert home_write_guard(pkg, project, ghost) is None
