"""Features node — a features directory as a channel + a Dyson-shell view.

The channel is the model's control surface over one features directory (verbs
mirror the `moss features` CLI, backed by ``ghoshell_moss.core.codex.features``).
The web surface is the human's view of the same directory.
"""

from .channel import build_features_channel, snapshot
from .surface import FeaturesSurface

__all__ = ["build_features_channel", "snapshot", "FeaturesSurface"]
