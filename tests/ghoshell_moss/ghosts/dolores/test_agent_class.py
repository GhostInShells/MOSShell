"""Contract tests for the Dolores Agent Class — the base that hides the mechanism."""

from __future__ import annotations

from pathlib import Path

import pytest

from ghoshell_moss.agents.blueprint.agentic_class import (
    AgentCtx,
    AgentRecursionError,
    agent_execution,
)
from ghoshell_moss.ghosts.dolores.agent import DoloresAgentClass


def test_agent_prefix_is_the_op_marker() -> None:
    class Demo(DoloresAgentClass):
        """A demo agent."""

        async def agent_hello(self, who: str) -> str:
            """Say hello."""

        def helper(self) -> int:
            return 1

    instance = Demo()
    ctx = AgentCtx.get(instance)

    assert ctx is not None
    assert ctx.class_name == "Demo"
    assert getattr(Demo.agent_hello, "__agent_method__", False) is True
    assert getattr(Demo.helper, "__agent_method__", False) is False


def test_a_sync_agent_method_is_refused_at_class_creation() -> None:
    with pytest.raises(TypeError):
        class Broken(DoloresAgentClass):
            def agent_x(self) -> None:
                ...


def test_an_agent_cannot_be_constructed_inside_a_call() -> None:
    class Demo(DoloresAgentClass):
        """A demo agent."""

        async def agent_hello(self) -> str:
            """Say hello."""

    with agent_execution():
        with pytest.raises(AgentRecursionError):
            Demo()


def test_class_workspace_cannot_escape_the_project_home(monkeypatch: pytest.MonkeyPatch) -> None:
    from ghoshell_moss.ghosts.dolores.agent import base

    monkeypatch.setattr(base, "_project_home", lambda: Path("/home/project"))

    with pytest.raises(ValueError):
        class Out(DoloresAgentClass):
            workspace = "/tmp/elsewhere"


def test_class_defaults_reach_the_config() -> None:
    class Custom(DoloresAgentClass):
        """A custom agent."""

        preset = "minimal"
        model = "provider/model"
        session_id = "borrowed"
        timeout = 30.0
        max_attempts = 3

        async def agent_x(self) -> str:
            """X."""

    ctx = AgentCtx.get(Custom())

    assert ctx is not None
    assert ctx.config.preset == "minimal"
    assert ctx.config.model == "provider/model"
    assert ctx.config.session_id == "borrowed"
    assert ctx.config.timeout == 30.0
    assert ctx.config.max_attempts == 3


def test_effort_is_validated_at_class_definition() -> None:
    with pytest.raises(ValueError):
        class Bad(DoloresAgentClass):
            effort = "maximum"
