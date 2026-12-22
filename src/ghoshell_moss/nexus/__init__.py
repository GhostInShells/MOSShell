"""Nexus — a local, scope-isolated MOSS runtime addressed by name.

A nexus runs a CTML shell (main channel = ``matrix``: mesh + nodes) plus its own mindflow
inside a network scope derived from the parent's (``<parent_scope>--<name>``), and is
addressed from outside by name through the workspace registry
(``runtime/cache/nexus/<name>.json``). See :mod:`ghoshell_moss.nexus.runtime`,
:mod:`ghoshell_moss.nexus.bridge`, and :mod:`ghoshell_moss.nexus.registry`; the CLI lives
at ``moss nexus``.
"""

from ghoshell_moss.nexus.registry import NexusRegistry

__all__ = ["NexusRegistry"]
