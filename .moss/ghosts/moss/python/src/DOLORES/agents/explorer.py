"""A read-only agent over a directory.

One class, one op: hand it a directory and a question. Which files it reads and which commands
it runs are the agent's business, not this surface's.
"""

from __future__ import annotations

from ghoshell_moss.agents.blueprint.agentic_class import (
    AgentConfig,
    AgentCtx,
    agent_class,
    agent_method,
)
from ghoshell_moss.ghosts.dolores.agentic_class_driver import DoloresAgentClassDriver


@agent_class(AgentConfig(effort="low", readonly=True), driver=DoloresAgentClassDriver)
class Explorer:
    """A read-only agent over a directory."""

    def __init__(self, workspace: str) -> None:
        self.workspace = workspace
        ctx = AgentCtx.get(self)
        assert ctx is not None, "agent_class must bind an AgentCtx to the instance"
        ctx.configure(workspace=workspace)

    @agent_method
    async def ask(self, question: str) -> str:
        """Answer the question, reading the directory as needed."""
