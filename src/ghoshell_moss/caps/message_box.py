"""MessageBoxScript — a reusable script that runs as one identity on the message box."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.message_bus import MessageBox, MessageBus

__all__ = ["MessageBoxScript"]


class MessageBoxScript(CAP, ABC):
    """One script, one message-box identity — lifecycle handed to the script.

    Subclass it, declare ``identity`` and put the script in ``run``, then launch it
    from its own process (``moss codex run script.py`` loads the MOSS environment
    first):

        class Echo(MessageBoxScript):
            identity = "agent/echo"          # a property works too

            async def run(self, matrix: Matrix, box: MessageBox) -> None:
                box.send("ghost/moss", "hello")     # bare account = its inbox

        if __name__ == "__main__":
            Echo().main("echo", "one line describing the script")

    ``Matrix.new()`` is a process-level singleton: ``main()`` makes the script the
    process and tears the Matrix down when ``run`` returns. ``box`` is the account
    handle for ``identity``; an unknown identity is get-or-created, together with its
    read-only ``inbox`` room. When ``identity`` is empty, the script's own cell
    address (``matrix.this.address``) becomes the account — a fresh identity per
    process. The process shares the project's message plane (sqlite store and topic)
    with the ghost and every other script.

    ``__init__`` is for pre-run parameters; methods may be added; ``run`` is the only
    entry point.
    """

    @property
    @abstractmethod
    def identity(self) -> str:
        """This script's account address — e.g. ``agent/werewolf/host``."""
        ...

    @classmethod
    def ghost_identity(cls) -> str:
        """The running ghost's identity, ``ghost/<name>``."""
        env = Environment.discover(bootstrap=False)
        if env.no_ghost:
            raise RuntimeError(
                "no ghost in this environment: set MOSS_GHOST_NAME or pass an explicit identity"
            )
        return f"ghost/{env.ghost_name}"

    @classmethod
    def agent_identity(cls, kind: str, name: str) -> str:
        """A script-driven agent's identity, ``agent/<kind>/<name>``."""
        return f"agent/{kind}/{name}"

    @classmethod
    def emanation_identity(cls, kind: str, name: str) -> str:
        """An emanation's identity, ``emanation/<kind>/<name>``."""
        return f"emanation/{kind}/{name}"

    @abstractmethod
    async def run(self, matrix: Matrix, box: MessageBox) -> None:
        """The script's body, running inside its own Matrix lifecycle."""
        ...

    @classmethod
    def message_bus(cls) -> MessageBus:
        return Matrix.discover(bootstrap=False).container.force_fetch(MessageBus)

    def main(self, name: str, description: str = "") -> None:
        """Start this script as its own Matrix process: resolve ``identity``'s message
        box and await ``run`` until it returns."""
        matrix = Matrix.new(
            name,
            description=description,
            category="cap",
            persist=False,
            singleton=False,
        )

        async def _execute(_matrix: Matrix) -> None:
            box = _matrix.message_box(self.identity or _matrix.this.address)
            await self.run(_matrix, box)

        matrix.run(_execute)
