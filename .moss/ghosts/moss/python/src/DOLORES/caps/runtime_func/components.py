"""Runtime component probe — check the core contracts the ghost stands on are bound.

Invoke through the runtime channel:

    <runtime:runtime_func>DOLORES.caps.runtime_func.components:CheckComponents</runtime:runtime_func>

Each line names one component and what the live IoC container resolved for it.
A missing component is reported as ``MISSING`` instead of raising — the probe's
job is to answer "is the runtime wired", not to stop the shell.
"""

from __future__ import annotations

from ghoshell_moss.caps import RuntimeFunc

__all__ = ["CheckComponents"]


class CheckComponents(RuntimeFunc):
    """Check Matrix / MOSShell / Session / MessageBus / Mindflow exist in the live runtime."""

    async def run(self, con) -> str:
        from ghoshell_moss.core.blueprint.matrix import Matrix
        from ghoshell_moss.core.blueprint.message_bus import MessageBus
        from ghoshell_moss.core.blueprint.mindflow import Mindflow
        from ghoshell_moss.core.blueprint.session import Session
        from ghoshell_moss.core.concepts.shell import MOSShell

        lines: list[str] = []
        for name, contract in (
            ("Matrix", Matrix),
            ("MOSShell", MOSShell),
            ("Session", Session),
            ("MessageBus", MessageBus),
            ("Mindflow", Mindflow),
        ):
            if not con.bound(contract):
                lines.append(f"{name}: MISSING")
                continue
            try:
                obj = con.get(contract)
            except Exception as exc:
                lines.append(f"{name}: bound, fetch failed — {type(exc).__name__}: {exc}")
                continue
            lines.append(
                f"{name}: ok ({type(obj).__name__})" if obj is not None
                else f"{name}: bound but resolved to None"
            )
        return "\n".join(lines)
