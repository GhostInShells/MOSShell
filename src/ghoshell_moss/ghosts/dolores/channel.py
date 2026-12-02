"""Dolores' ghost root channel — the thin reflexive surface.

The root owns three things: its name, its instruction, and the gate that keeps on-demand
children closed. It does **not** build its organs: each one is built where the resource behind
it lives (``memento_channel``, ``channels.journal_channel``, ``model_channel``, the beside factory), and
the runtime mounts them at ``Dolores.channel()``.

That split is the point. A builder that takes one parameter per organ turns every new organ into
a new parameter, a new branch inside it, and a new cascade under it — the mounting decision
belongs where the resource is, not in a function that has to be taught about it.
"""

from __future__ import annotations

from collections.abc import Callable

from ghoshell_moss.core.blueprint.states_channel import PrimeChannel, new_prime_channel

__all__ = ["GHOST_CHANNEL_INSTRUCTION", "new_ghost_channel"]

GHOST_CHANNEL_INSTRUCTION = (
    "## Ghost (reflexive)\n"
    "Your own control surface — the sub-channels are your organs, not external tools. "
    "Their state refreshes with your cognitive field."
)

_DESCRIPTION = "Dolores' reflexive control surface — its sub-channels are its own organs."


def new_ghost_channel(
        name: str = "ghost",
        description: str = _DESCRIPTION,
        notices: Callable[[], dict[str, str | None]] | None = None,
) -> PrimeChannel:
    """Build the empty root.

    ``gate=True``: a virtual child is declared here but not mounted — it reaches the ego through
    the catalog and is opened on request. The identity is stable (``dolores:ghost``), so a root
    rebuilt for any reason is still the same organ to the runtime.
    """
    channel = new_prime_channel(
        name=name,
        description=description,
        gate=True,
        uid=f"dolores:{name}",
    )
    channel.build.instruction(GHOST_CHANNEL_INSTRUCTION)
    if notices is not None:
        # The root's warm state face belongs to whoever owns the organs it summarizes; the
        # builder only knows it exists.
        channel.build.named_notices(notices)
    return channel
