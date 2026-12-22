"""Nexus — a local, scope-isolated MOSS runtime served over HTTP.

A nexus runs a CTML shell (main channel = ``matrix``: mesh + nodes) inside its own temp
network scope, and is addressed from outside by name through the workspace registry
(``runtime/cache/nexus/<name>.json``). See :mod:`ghoshell_moss.nexus.server` and
:mod:`ghoshell_moss.nexus.registry`; the CLI lives at ``moss nexus``.
"""

from ghoshell_moss.nexus.registry import NexusRegistry
from ghoshell_moss.nexus.server import NexusServer, messages_to_text

__all__ = ["NexusRegistry", "NexusServer", "messages_to_text"]
