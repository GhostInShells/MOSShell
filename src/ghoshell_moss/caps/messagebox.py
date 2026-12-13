"""The MessageBoxScript CAP — how a script opens the per-ghost message plane.

The class docstring is the manual; the classmethods are the lifecycle. The plane is a Project
provider, not a Matrix-only service: the Project container owns the sqlite store; the Matrix is
the process/cell facade that adds the topic transport and registers its bridge with the Matrix
lifecycle. A script chooses which lifecycle it needs — `run_in_matrix` for the process plane,
`run_in_project` for a local, Matrix-less debug.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.core.blueprint.message_bus import MessageBus
from ghoshell_moss.core.blueprint.message_bus import MessageBox as MessageBoxHandle

if TYPE_CHECKING:
    from ghoshell_moss.core.blueprint.matrix import Matrix

__all__ = ["MessageBoxScript"]


class MessageBoxScript(CAP, ABC):
    """Message box script — open a per-ghost message plane and run a room script.

    The plane is one sqlite store per ghost; the ``MessageBox`` blueprint is the handle and
    the protocol, the global ``messagebox`` channel is the read face, and this CAP is the
    script side: the lifecycle, the account and the room conventions. Read this instead of
    the source.

    ## Two lifecycles, two meanings

    The message bus is a **Project provider** (``ProjectMessageBoxProvider``). The Matrix is a
    **facade over the same project container**: it adds the topic bridge for cross-process
    transport and registers that bridge with the Matrix lifecycle.

    - ``run_in_matrix`` — the process/cell plane. The Matrix resolves the bus from the project
      container and owns the topic bridge. If a host Matrix is already running, the script uses
      it and does not close it; otherwise the script enters the Matrix, runs, and closes it.
      Use this when the conversation must cross cells/processes.
    - ``run_in_project`` — the local plane. ``Project.discover().bootstrap()`` then the
      container's ``MessageBus``: one sqlite store, no topic transport, no Matrix. The script
      owns the bus it creates and closes it at the end. Use this for a standalone debug run.

    Perception is local either way: ``on_update`` / ``views`` / the three-tier notice all read
    the store and the bus; the Matrix only carries remote messages into that store. A channel
    mounted in a shell resolves the same bus from its runtime container — the CAP does not
    touch ``CommandUtil``; the script's lifecycle owns the lookup.

    ## Addresses

        ghost/<name>                 the ghost's account — the bus default account
        emanation/<kind>/<name>      one emanation's account
        agent/<name>                 an agent's account, if it keeps one

    An address is the identity: non-empty ``/``-separated segments, immutable once created. It
    is not a permission; it is how a message says who sent it and how a room says who owns it.

    ## Rooms, views, roles

    A room is ``owner:name``. A **view** is one account's membership in one room: its role
    tags, a cursor, and unread/total counters. The room owner creates the room and adds/removes
    members; a member reads and sends. A message is stored once and is visible to the views
    whose roles intersect its ``audience``; an empty audience is visible to every view, and the
    owner always sees everything. Roles are tags, not definitions: assign them when adding the
    member.

    ## Notice levels

    Every view has one of three levels:

    - ``state`` — the room stays in the persistent state face;
    - ``hint`` — the room speaks only while it has unread messages;
    - ``silent`` — only the aggregate unread count moves.

    A turn sees ``state``/``hint`` on the channel's notice; a parked run wakes only on
    ``state``/``hint`` — ``silent`` never interrupts.

    ## A script

    Subclass this, give the constructor its game/room configuration, and implement ``run``::

        from ghoshell_moss.caps import MessageBoxScript

        class Werewolf(MessageBoxScript):
            def __init__(self, seats: int = 9):
                super().__init__(seats=seats)
                self.seats = seats

            async def run(self, matrix, box):
                room = box.room("werewolf")
                for seat in range(self.seats):
                    room.add(f"emanation/explorer/seat-{seat}", roles=[f"seat-{seat}"])
                box.send(room.address, "everyone wakes", audience=["seat-0"])

        await Werewolf.run_in_matrix()
        # or, local debug:
        await Werewolf.run_in_project()

    ``run`` receives the process ``Matrix`` (or ``None`` in the local path) and the host
    account handle. ``__init__`` is the script's own configuration; the classmethods construct
    the subclass with the keyword arguments they are given, so similar scripts share one base.

    ## Admin

    Rooms and membership are **code**, not channel commands: ``box.room``, ``room.add``,
    ``room.remove``, roles and audience are this script surface. The ``messagebox`` channel is
    the same read/send face for the ego and every emanation — no manager sub-channel to keep in
    sync. The owner-only rule is still the plane's: only the room owner may add/remove views.
    It is a policy, not a wall: the plane is per-ghost sqlite and a script in the same home can
    reach it directly. Do not build a security boundary here; build names and roles that make
    the intended conversation obvious.
    """

    def __init__(self, **config: Any) -> None:
        self.config = dict(config)

    @abstractmethod
    async def run(self, matrix: "Matrix | None", box: MessageBoxHandle) -> Any:
        """The script body. ``box`` is the host account; ``matrix`` is None in the local path."""

    @classmethod
    async def run_in_matrix(
            cls,
            *,
            identity: str | None = None,
            matrix: "Matrix | None" = None,
            **config: Any,
    ) -> Any:
        """Run the script on the process Matrix — use a running host, else own the lifecycle.

        :param identity: the account address; None = the bus's default ghost account.
        :param matrix: an explicit Matrix (tests / composition); None = ``Matrix.discover()``.
        :param config: keyword arguments for the subclass constructor.
        """
        if matrix is None:
            from ghoshell_moss.core.blueprint.matrix import Matrix

            matrix = Matrix.discover()
        script = cls(**config)
        if matrix.is_running():
            # A host already owns the process/cell; closing it here would kill the host.
            return await script.run(matrix, matrix.message_box(identity))
        async with matrix:
            return await script.run(matrix, matrix.message_box(identity))

    @classmethod
    async def run_in_project(
            cls,
            *,
            identity: str | None = None,
            bus: MessageBus | None = None,
            **config: Any,
    ) -> Any:
        """Run the script on the local project plane — no Matrix, no topic transport.

        The bus is the Project provider: one sqlite store, the same account convention. When
        ``bus`` is given (a test, or a caller that already owns the plane) it is used and left
        open; otherwise the script discovers/bootstraps the Project, fetches the bus, and closes
        it at the end.

        :param identity: the account address; None = the bus's default ghost account.
        :param bus: an explicit MessageBus; None = the Project container's provider.
        :param config: keyword arguments for the subclass constructor.
        """
        own = bus is None
        if bus is None:
            from ghoshell_moss.core.blueprint.project import Project

            project = Project.discover()
            project.bootstrap()
            bus = project.container.force_fetch(MessageBus)
        try:
            return await cls(**config).run(None, bus.account(identity))
        finally:
            if own:
                bus.close()

    @classmethod
    def account(cls, bus: MessageBus, address: str = "") -> MessageBoxHandle:
        """Resolve one account from a bus you already hold — no ambient service lookup."""
        return bus.account(address or None)

    @classmethod
    def ghost_address(cls, name: str) -> str:
        """The ghost account's address."""
        return f"ghost/{name}"

    @classmethod
    def emanation_address(cls, kind: str, name: str) -> str:
        """One emanation account's address."""
        return f"emanation/{kind}/{name}"
