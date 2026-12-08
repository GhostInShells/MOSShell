"""Idle hooks this ghost installs on its own mindflow.

Convention (not mechanism): one module per hook here, addressable as
`DOLORES.mindflow_idle.<module>`. `on_idle` takes any import path; this is the one a
new hook should default to.
"""

from .say_later import SayLater

__all__ = ["SayLater"]
