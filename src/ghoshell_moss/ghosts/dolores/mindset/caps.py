"""The mindset's CAP surface — one import for the ghost's code space.

A ghost-home manifest imports this module instead of each mechanism separately: the set of
mindset capabilities grows here, and the manifest stays one line.
"""

from .idle import WhenMindflowIdle
from .plan import Plan

__all__ = ["WhenMindflowIdle", "Plan"]
