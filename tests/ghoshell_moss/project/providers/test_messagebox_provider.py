"""ProjectMessageBoxProvider — where the sqlite file lives and how the bus is assembled."""

from __future__ import annotations

import pytest
from ghoshell_container import Container

from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.project.providers.messagebox_provider import ProjectMessageBoxProvider


def _env(tmp_path, ghost: str) -> Environment:
    workspace = tmp_path / "moss"
    workspace.mkdir()
    project = tmp_path / "proj"
    project.mkdir()
    env = Environment(workspace=workspace, project=project, mode="desktop", ghost=ghost)
    env.seal()
    return env


def test_ghost_store_lives_under_ghost_home(tmp_path):
    with Environment.fixture():
        env = _env(tmp_path, "dolores")
        bus = ProjectMessageBoxProvider().factory(Container(name="test/messagebox"))
        try:
            db = env.ghost_home / "runtime" / "messagebox.db"
            assert db.exists()
            box = bus.account()
            assert box.address == "ghost/dolores"
            room = box.room("general")
            room.send("one")
            assert [m.body for m in box.read(room.address)] == ["one"]
        finally:
            bus.close()


def test_ghostless_store_lives_under_workspace_runtime(tmp_path):
    with Environment.fixture():
        env = _env(tmp_path, "none")
        bus = ProjectMessageBoxProvider().factory(Container(name="test/messagebox"))
        try:
            assert (env.workspace_path / "runtime" / "messagebox.db").exists()
            with pytest.raises(RuntimeError):
                bus.account()
            box = bus.account("agent/local/1")
            room = box.room("scratch")
            room.send("one")
        finally:
            bus.close()
