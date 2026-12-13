"""Render one branch's own field — the branch ground, or nothing.

The branch ground is a Dolores convention, not a memento contract: memento stores the
trajectory, while this renderer is told where branch grounds live. A caller that does not
want a branch ground passes ``ground_dir=None``; one that does gets the branch directory
touched (created if missing) and either its ``GROUND.md``, a template, or nothing.

The convention is one directory per branch under ``ground_dir``:
``<ground_dir>/<branch_id>/GROUND.md``. ``ground_dir`` is not the memento root — the caller
decides whether a branch ground exists and where it lives.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ghoshell_moss.ground import DefaultGroundSet
from ghoshell_moss.memento.abcd import BranchView
from ghoshell_moss.message import Message

__all__ = ["render_branch_ground"]


async def render_branch_ground(
        view: BranchView,
        *,
        ground_dir: str | Path | None = None,
        template: str | None = None,
        boundary: str | Path | None = None,
        logger: logging.Logger | None = None,
) -> Message | None:
    """Render one branch's field; ``None`` means "this view has no ground child".

    ``ground_dir`` is the root under which one directory per branch lives
    (``<ground_dir>/<branch_id>/GROUND.md``). When provided, the branch directory is
    touched (created if missing); the view then uses:

    - ``GROUND.md`` when it exists;
    - ``template`` when the file is absent and a template is given;
    - nothing when both are absent.

    ``template`` is a render table: a name resolved under the branch directory's
    ``.grounds/`` or a ``.md`` path inside ``boundary``. The boundary defaults to
    ``ground_dir``; a template outside it is an error face, never a silent read.
    """
    if ground_dir is None:
        return None
    root = Path(ground_dir).expanduser().resolve()
    branch_dir = root / view.branch_id
    path = branch_dir / "GROUND.md"
    edge = Path(boundary).expanduser().resolve() if boundary is not None else root
    try:
        # Touch first: a branch without a ground still gets the place to write one.
        branch_dir.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            grounds = DefaultGroundSet(root=root, boundary=edge)
            face = await grounds.render(branch_dir, full=True)
            return Message.new(tag="").with_content(face)
        if template:
            grounds = DefaultGroundSet(root=root, boundary=edge)
            face = await grounds.render(branch_dir, template=template, full=True)
            return Message.new(tag="").with_content(face)
        return None
    except Exception as exc:  # memory must survive a broken field
        if logger is not None:
            logger.exception("branch ground render failed for #%s", view.index)
        attributes = {"path": str(path), "error": str(exc)[:200]}
        return Message.new(tag="ground", attributes=attributes)
