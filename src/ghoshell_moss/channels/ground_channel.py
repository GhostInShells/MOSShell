"""Reflects a GROUND.md cognitive field as a render surface | integration | beta

One home, one channel. The channel holds a root and a boundary, and answers one
question: *render this position*. That is the only thing it can honestly add to
a shell — a render pushed into the ghost's live context. Everything else the old
channel did (open/close, pin editing, stats, template previews, a tree of gated
child channels) is either a file operation or a render, and both already have
owners.

The face itself is decided by the position (SPEC §6.1): a directory with its own
GROUND.md renders as itself; otherwise the nearest GROUND.md up to the boundary
renders it as a walk face. Children named by `inline` render recursively — an
unlisted child is never drawn.

Example:
    from ghoshell_moss import new_shell_main_channel
    from ghoshell_moss.channels.ground_channel import new_ground_channel
    main = new_shell_main_channel()
    main.import_channels(new_ground_channel("/path/to/home", name="project_ground"))
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ghoshell_moss.core.blueprint.channel_builder import MutableChannel, new_channel
from ghoshell_moss.ground import RenderLimits, render_position

__all__ = ["new_ground_channel"]

_GROUND_ID_PREFIX = "ground:"
"""The channel id is the permission boundary: one home, one channel in a shell's tree."""


def _ground_uid(root: Path) -> str:
    """A stable id from the resolved home — same root dedups, different roots coexist.

    The channel tree dedups by id inside one shell. The id must therefore name the boundary
    itself, not the object: two mounts of the same home (a mode's and the ghost's) are one
    channel, while the project home and the ghost home are two scopes that must both exist.
    The digest keeps the id opaque and free of path separators; ``resolve()`` makes symlinked
    spellings of one home agree.
    """
    digest = hashlib.sha1(str(root).encode("utf-8")).hexdigest()
    return f"{_GROUND_ID_PREFIX}{digest}"


def new_ground_channel(
    root: str | Path,
    *,
    boundary: str | Path | None = None,
    name: str = "ground",
    description: str | None = None,
    instruction: str | None = None,
    limits: RenderLimits | None = None,
    template: str | None = None,
) -> MutableChannel:
    """装配一个 ground channel — 一个 home, 一条命令.

    :param root: 场根 (也是默认边界). 相对路径按 cwd 解析.
    :param boundary: 向上探索的边界. None = root 本身, 永不越出这个 home.
    :param instruction: 覆盖默认说明 (None = 机制 prose, "" = 整段不出现).
    :param limits: 默认渲染预算 (字节 / 墙钟). None = SPEC 的默认值.
    :param template: 默认渲染表 (模板名或 `.md` 路径). 只在位置自己没有 GROUND.md 时使用;
        写了 GROUND.md 的位置永远渲染自己的面.
    """
    base = Path(root).expanduser().resolve()
    edge = Path(boundary).expanduser().resolve() if boundary is not None else base

    if description is None:
        description = (
            "Ground — a cognitive field: a directory marked by GROUND.md whose content "
            "survives compaction. `render` draws the face of a position."
        )

    # The id names the boundary, not the build: a mode's mount and the ghost's fallback for the
    # same root become one channel, while two homes stay two channels with their own reach.
    chan = new_channel(name=name, description=description, uid=_ground_uid(base))

    @chan.build.instruction
    async def _instruction() -> str:
        if instruction is not None:
            return instruction
        return (
            "## Ground (cognitive field)\n"
            f"Rooted at `{base}`. `render` draws the face of a position: a directory with its "
            "own GROUND.md renders as itself, one without it renders through the nearest "
            "GROUND.md up to this root — the walk face carries `<cwd>` and no body. With "
            "`full=True` the same position renders the full field-root face instead (body, every "
            "pin and imports); `<cwd>` still names the position when it is not the ground root. Children "
            "named by `inline` are drawn inside the parent; unlisted ones are not drawn at "
            "all. There is no open/close/pin command: edit GROUND.md with your file tools, "
            "and a render is always a cold read."
        )

    default_template = template

    @chan.build.command(name="render", always_observe=True)
    async def render(path: str = "", template: str = "", full: bool = False) -> str:
        """Draw the face of a position under this home.

        The position decides the face, and a render is a cold read — it re-reads
        GROUND.md and re-runs exec pins every time.

        :param path: A directory relative to this home. Empty = the home root.
        :param template: Draw through a render table instead of the ground's own:
            a template name from `<ground>/.grounds/`, or a `.md` file path.
            The channel's default template is used when the position has no own
            GROUND.md; an own GROUND.md always wins. A template is a face: it is
            always rendered full, body included.
        :param full: Render the full field-root face at the position (body, every
            pin and imports) instead of the walk face. With a template this is
            implied; without one, ``$GROUND`` stays the ground root and ``$CWD`` is
            the position, and no ground or template is still ``status="empty"``.
        """
        target = Path(path).expanduser()
        position = target if target.is_absolute() else (base / target)
        chosen = template
        if not chosen and default_template and not (position / "GROUND.md").is_file():
            chosen = default_template
        return await render_position(
            position,
            boundary=edge,
            template=chosen or None,
            limits=limits,
            full=full or bool(chosen),
        )

    return chan
