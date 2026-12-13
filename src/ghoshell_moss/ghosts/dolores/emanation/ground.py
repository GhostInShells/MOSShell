"""Workspace ground — the field a body stands in, rendered once per epoch.

The session's workspace is its cwd; the ground at that position (or the nearest GROUND.md above
it, up to the home that contains it) is the face the model wakes up in. It is a cold read at the
epoch boundary: one face, cached for the session, refreshed when a new epoch opens. The helper is
shared by the ego and every emanation so the same workspace cannot produce two different faces.

The workspace must be inside one of the ghost's two homes — the project or the ghost home. A
position outside both is not a cognitive scope this ghost can render, so the bucket is simply
absent; an unreadable field is logged and skipped for the same reason a broken pin must not take
the session down with it.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ghoshell_moss.ground._render import find_ground, render_position
from ghoshell_moss.message import Message

from ..context import DoloresContext

__all__ = ["render_workspace_ground", "workspace_ground_boundary"]


def workspace_ground_boundary(
        workspace: str | Path,
        ctx: DoloresContext,
) -> Path | None:
    """The deepest home that contains the workspace — the walk never leaves it.

    The ghost home is normally inside the project; when the workspace is under both, the walk
    must stop at the ghost home, because that is the field the desk belongs to. Sorting by depth
    is enough: both homes are absolute and resolved, and the deeper one is the narrower face.
    """
    position = Path(workspace).expanduser().resolve()
    roots = {
        Path(ctx.ghost_home).expanduser().resolve(),
        Path(ctx.project_home).expanduser().resolve(),
    }
    for root in sorted(roots, key=lambda path: len(path.parts), reverse=True):
        if position.is_relative_to(root):
            return root
    return None


async def render_workspace_ground(
        workspace: str | Path,
        ctx: DoloresContext,
        *,
        template: str | None = None,
        logger: logging.Logger | None = None,
) -> list[Message]:
    """Render the workspace's field as one epoch message; empty when there is no field.

    A position with its own GROUND.md renders itself. Without one, a caller-supplied template
    is the face — the desk's default; a position that merely sits under an ancestor ground still
    renders that field's face. Nothing to render means no bucket, never an empty container: an
    empty face would teach the model that a field exists where it does not.
    """
    position = Path(workspace).expanduser().resolve()
    boundary = workspace_ground_boundary(position, ctx)
    if boundary is None:
        return []
    try:
        own = find_ground(position, boundary)
        if own == position:
            face = await render_position(position, boundary=boundary, full=True)
        elif template:
            face = await render_position(
                position, boundary=boundary, full=True, template=template,
            )
        elif own is not None:
            face = await render_position(position, boundary=boundary, full=True)
        else:
            return []
    except Exception:
        (logger or logging.getLogger("moss.ground")).exception(
            "workspace ground: cannot render %s", position,
        )
        return []
    if not face.strip():
        return []
    return [
        Message.new(
            tag="workspace_ground",
            attributes={"path": str(position), "root": str(boundary)},
        ).with_content(face),
    ]
