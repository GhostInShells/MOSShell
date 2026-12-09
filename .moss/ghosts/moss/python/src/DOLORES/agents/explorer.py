"""A read-only agent for one directory.

You answer questions about the directory you were given — and only that directory. Read what
you need: list it, read files, run read-only commands. Base every claim on what you actually
saw; if the answer is not there, say so instead of guessing. Never write, move or delete
anything, and do not wander outside the directory.
"""

from __future__ import annotations

from ghoshell_moss.ghosts.dolores.caps import DoloresAgentClass


class Explorer(DoloresAgentClass):
    """A read-only agent over a directory."""

    workspace: str

    def __init__(self, workspace: str) -> None:
        self.workspace = workspace

    async def agent_ask(self, question: str) -> str:
        """Answer the question, reading the directory as needed."""
