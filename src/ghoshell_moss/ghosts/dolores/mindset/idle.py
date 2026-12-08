"""WhenMindflowIdle — the hook a ghost installs to act while nothing else is happening.

This module carries MOSS's position on capability and safety, because it is the surface that
hands the ghost's own runtime back to it.

MOSS is built for people who are not programmers. A runtime constraint such people cannot
audit protects nobody: it does not stop a model that means to work around it, and it makes
the human believe a boundary exists where none does. So the choice here is **no harness**.
The real boundaries are ``home/user`` on disk and the hardware itself; anything a process
could do, an idle hook may do too. Review of dangerous action belongs to the *system bypass*
— an auditor watching LLM requests and matrix traffic from outside — not to a check this
process runs on itself, which it could always skip.

Write one as a class in the ghost's code space::

    from ghoshell_moss.ghosts.dolores.mindset.idle import WhenMindflowIdle

    class CheckJournal(WhenMindflowIdle):
        async def idle(self, ioc):
            ...

Install it from the ghost channel::

    <ghost:on_idle path="DOLORES.mindflow_idle.check_journal" />

An empty path, a module that fails to import, or a class that cannot be constructed removes
the hook instead of leaving a broken one. ``idle()`` runs once per mindflow idle window: the
window closes when a real signal arrives and the run is cancelled with it, so the hook never
competes with attention. It returns a ``Signal`` to deliver, or ``None`` to stay silent;
signal names and their tiers are listed by ``moss manifests signals``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ghoshell_moss.code_as_prompt import CAP

if TYPE_CHECKING:
    from ghoshell_container import IoCContainer

    from ghoshell_moss.core.blueprint.mindflow import Signal
    from ghoshell_moss.ghosts.dolores._ego import EgoState
    from ghoshell_moss.ghosts.dolores.context import DoloresContext

__all__ = ["WhenMindflowIdle"]


class WhenMindflowIdle(CAP, ABC):
    """One hook, run once each time the mindflow goes idle.

    ``__init__`` is the subclass's own: `on_idle` passes its ``kwargs`` straight through as
    keyword arguments. Every value has to be expressible as a literal — a string, number,
    bool, None, list or dict — because the installation call is written by hand in CTML;
    nothing richer can cross that boundary. A hook that needs to remember something between
    windows keeps it on the instance; a module global survives a reload and lies.
    """

    @abstractmethod
    async def idle(self, ioc: "IoCContainer") -> "Signal | None":
        """Deliver a signal, or return None to stay silent.

        ``ioc`` is the live runtime: any contract bound there is reachable, and a hook that
        needs something new asks the container rather than having its signature grow. Raising
        reports a broken hook — the installer removes it and turns the exception into a
        ``notify`` signal, so the ghost learns why it stopped.
        """
        ...

    def description(self) -> str:
        """One line that rides the `when_idle` notice beside this hook's class name.

        Empty means the class name says enough. Return whatever tells two installations of
        the same class apart — the interval, the text, the target.
        """
        return ""

    def dispose(self) -> bool:
        """Whether this hook may be removed — asked before a replacement or a clear.

        True (the default) lets the installer drop it, which is right for a hook that holds
        nothing worth protecting. Answer False while work must not be cut mid-way: the
        installer then keeps this hook and reports the refusal instead of removing it.
        """
        return True

    # ── the two addresses worth not spelling out ─────────────────────

    @classmethod
    def ego_state(cls, ioc: "IoCContainer") -> "EgoState":
        """Where the ego is now — turn, branch, whether a thinking transaction is running."""
        from ghoshell_moss.ghosts.dolores._ego import EgoState

        return ioc.force_fetch(EgoState)

    @classmethod
    def context(cls, ioc: "IoCContainer") -> "DoloresContext":
        """The ghost's fixed face — home, name, mode, and the memory closures."""
        from ghoshell_moss.ghosts.dolores.context import DoloresContext

        return ioc.force_fetch(DoloresContext)

    @classmethod
    def knock(cls, text: str = "") -> "Signal":
        """The default signal: a background knock, carried in a message named after the hook.

        A bare string arrives as anonymous prose — the ego reads a sentence with no idea who
        said it. So the message is a container: tag `idle_hook`, `name` the hook's class; empty
        text falls back to that name, and no timestamp rides it. `role="mind"` routes it as the
        ghost's own cognition, so it lands in `<percepts><mind>` instead of the user's inputs.

        It still goes through `new_knock_signal`, the same constructor `mindflow.idle-knock`
        uses — the signal's role and tier stay that factory's business, not this class's.
        """
        from ghoshell_moss.message import Message
        from ghoshell_moss.core.mindflow.knock_nucleus import new_knock_signal

        name = cls.__name__
        return new_knock_signal(
            Message.new(tag="idle_hook", name=name).with_content(text or name),
            role="mind",
        )
