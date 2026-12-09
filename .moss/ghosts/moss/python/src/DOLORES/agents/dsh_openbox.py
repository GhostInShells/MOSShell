"""The dsh built-in agent presets, as ready-made DoloresAgents.

One class per mode. Instantiate to open a session, ``steer`` to drive one turn; the class
docstring is the preset's description.
"""

from __future__ import annotations

from ghoshell_moss.ghosts.dolores.caps import DoloresAgent


class StandardAgent(DoloresAgent):
    """The standard dsh agent: tools, planning, skills and web. Start here for daily work."""

    preset = "standard"


class CreatorAgent(DoloresAgent):
    """Creator mode (preset ``ptc``): standard tools plus runtime inspection and plugin authoring."""

    preset = "ptc"


class MinimalAgent(DoloresAgent):
    """Minimal mode: one persistent shell and a fixed system prompt, for controlled comparisons."""

    preset = "minimal"
