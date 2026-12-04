"""deepseek_harness — the protocol layer and the process layer of a dsh connection.

Consumed by the two integration paths that fuse with dsh (the gui-managed agent and the
dolores ghost). This is the minimal surface exported upward; the concrete types each
submodule re-exports are listed in that module's own __all__.
"""

from ghoshell_dsh.v0_2_0.launcher import (
    DshConnection,
    DshConnectionConfig,
    DshExit,
    DshLauncher,
    DshLauncherConfig,
)

# The dsh version this hand-written protocol client is aligned to. dsh is a developer
# preview whose serverInfo.version is always 0.0.1 (no interface stability promised), so
# this constant moves by hand: bump it, then re-check the core inspection surface (the list
# lives in the dsh-fusion workstream FEATURE.md, section "dsh version declaration"). It is a
# documentation claim, not a runtime gate — compatibility comes from capability probing, so a
# 0.2.1 that starts cleanly is not distinguished from 0.2.0 anywhere in this code (the
# decision framework is in dsh-version-tracking).
DSH_VERSION = "0.2.0-rc.2"

__all__ = [
    "DSH_VERSION",
    "DshConnection",
    "DshConnectionConfig",
    "DshExit",
    "DshLauncher",
    "DshLauncherConfig",
]
