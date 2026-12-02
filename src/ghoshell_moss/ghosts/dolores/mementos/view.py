"""The ``<memento>`` face — one branch rendered as the model reads it.

This is the reference renderer: it depends on the memento contract and the message shape
only, never on the ego or on emanations. ``_ego_memento.py`` keeps its own copy until the
second step; when that step lands, both sides read through this module.
"""

from __future__ import annotations

import itertools
import logging
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from pydantic import BaseModel

from ghoshell_moss.ground import DefaultGroundSet
from ghoshell_moss.memento.abcd import BranchView, CommitView
from ghoshell_moss.memento.aio import AioMemento
from ghoshell_moss.message import Message, format_zone

__all__ = [
    "MementoViewConfig",
    "render_memento",
    "stamp",
    "stamp_clock",
    "stamp_day",
    "stamp_zone",
]


class MementoViewConfig(BaseModel):
    """How much of a branch one view draws.

    ``view_limit`` is the detail window; ``digest_titles`` is the whole budget of the folded
    past. They are rendering decisions, not memento limits — the writer is asked to stay
    within budgets, the renderer only projects.
    """

    view_limit: int = 6
    digest_titles: int = 20


def _local(created: datetime) -> datetime:
    """The record's instant on the body's clock — the OS zone, read at render time."""
    return created.astimezone()


def stamp_zone(created: datetime) -> str:
    """``+8`` / ``-5`` / ``+5:30`` — the offset of the clock being displayed; empty when naive."""
    return format_zone(created)


def stamp_day(created: datetime) -> str:
    """``2026-11-13+8`` — the calendar day on the body's clock, zone attached."""
    local = _local(created)
    return f"{local.strftime('%Y-%m-%d')}{stamp_zone(local)}"


def stamp_clock(created: datetime) -> str:
    """``15:09`` — time of day on the body's clock; the day above already carries the zone."""
    return _local(created).strftime("%H:%M")


def stamp(created: datetime) -> str:
    """``2026-11-13 15:09+8`` — the whole stamp, for things that sit outside a ``<day>``."""
    local = _local(created)
    return f"{local.strftime('%Y-%m-%d %H:%M')}{stamp_zone(local)}"


async def render_memento(
        memento: AioMemento,
        view: BranchView,
        *,
        config: MementoViewConfig | None = None,
        seed_ground: Path | None = None,
        logger: logging.Logger | None = None,
) -> Message:
    """Render one branch view into the ``<memento>`` container.

    The container carries the owner root once; every path inside is relative to it. The
    branch nests its own field first, then the fork pointer, the folded past and the detail
    window — the same order the ego's renderer uses.
    """
    config = config or MementoViewConfig()
    container = Message.new(
        tag="memento",
        attributes={"root": str(memento.root)},
    )
    branch = Message.new(
        tag="branch",
        attributes={
            "name": view.name,
            "index": str(view.index),
            "total": str(view.commits_total),
        },
    )
    children: list[Message] = [await _render_branch_ground(memento, view, seed_ground, logger)]
    fork = await _render_fork(memento, view)
    if fork is not None:
        children.append(fork)
    if view.history is not None:
        children.append(_render_digest(view))
    children.extend(_render_days(view.latest, memento))
    return container.with_messages(branch.with_messages(*children))


async def _render_branch_ground(
        memento: AioMemento,
        view: BranchView,
        seed_ground: Path | None,
        logger: logging.Logger | None,
) -> Message:
    """The current line's own field, or the seed's text until it grows one."""
    branch_dir = memento.root / "branches" / view.branch_id
    path = branch_dir / "GROUND.md"
    try:
        if path.is_file():
            grounds = DefaultGroundSet(root=memento.root / "branches")
            face = await grounds.render(branch_dir)
            return Message.new(tag="").with_content(face)
        attributes = {"path": str(path), "default": "true"}
        seed_text = ""
        if seed_ground is not None:
            seed_file = seed_ground / "GROUND.md"
            if seed_file.is_file():
                seed_text = seed_file.read_text(encoding="utf-8").strip()
        face = seed_text or "(no ground yet — write one at the path above)"
        return Message.new(tag="ground", attributes=attributes).with_content(face)
    except Exception as exc:  # memory must survive a broken field
        if logger is not None:
            logger.exception("branch ground render failed for #%s", view.index)
        attributes = {"path": str(path), "error": str(exc)[:200]}
        return Message.new(tag="ground", attributes=attributes)


async def _render_fork(memento: AioMemento, view: BranchView) -> Message | None:
    """The parent line's pointer — a coordinate, not a copy of the parent."""
    parent = view.previous
    if parent is None:
        return None
    attributes = {
        "from": parent.name,
        "index": str(parent.index),
        "total": str(parent.commits_total),
    }
    if view.fork_coord:
        attributes["coord"] = view.fork_coord
        title = await _fork_point_title(memento, parent, view.fork_coord)
        if title:
            attributes["title"] = title
    if (memento.root / "branches" / parent.branch_id / "GROUND.md").is_file():
        attributes["ground"] = "1"
    return Message.new(tag="fork", attributes=attributes)


async def _fork_point_title(memento: AioMemento, parent: BranchView, coord: str) -> str:
    """The parent's note title at the fork point — immutable history, never stale."""
    try:
        seq = int(coord.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return ""
    branch = await memento.aget_branch_by_index(parent.index)
    if branch is None:
        return ""
    commit = await branch.aget_commit(seq)
    if commit is None:
        return ""
    return commit.title.strip()[:120]


def _render_days(latest: list[CommitView], memento: AioMemento) -> list[Message]:
    """The detail window, grouped by the day each commit was written on."""
    days: list[Message] = []
    for day, group in itertools.groupby(latest, key=lambda cv: _local(cv.created).date()):
        entries = list(group)
        days.append(
            Message.new(
                tag="day",
                attributes={"date": f"{day.isoformat()}{stamp_zone(_local(entries[0].created))}"},
            ).with_messages(*(_render_commit(cv, memento) for cv in entries))
        )
    return days


def _render_digest(view: BranchView) -> Message:
    """The folded past: how much, which slice, and the titles nearest the light."""
    history = view.history
    assert history is not None  # the caller guards
    body = "\n".join(
        f"· {cv.coord}  {escape(cv.title)}"
        for cv in history.titles
    )
    return Message.new(
        tag="earlier",
        attributes={
            "count": str(history.total),
            "errors": str(history.errors),
            "first": history.first,
            "last": history.last,
            "titles": str(len(history.titles)),
            "since": stamp_day(history.since) if history.since is not None else "",
            "until": stamp_day(history.until) if history.until is not None else "",
        },
    ).with_content(body)


def _render_commit(cv: CommitView, memento: AioMemento) -> Message:
    attributes = {"seq": cv.coord, "at": stamp_clock(cv.created)}
    if cv.is_broken:
        attributes["error"] = "1"
    if cv.memento is not None:
        attributes["memento"] = str(cv.memento_file(memento.root).relative_to(memento.root))
    container = Message.new(tag="commit", attributes=attributes)
    relations = _render_relations(cv)
    if relations:
        container.with_messages(*relations)
        container.with_content("\n")
    return container.with_content(escape(cv.message))


def _render_relations(cv: CommitView) -> list[Message]:
    """Incoming and outgoing references — the only shape of a cross-line write."""
    out: list[Message] = []
    for incoming in cv.confluences:
        attributes = {
            "branch": incoming.branch.branch_name,
            "index": str(incoming.branch.branch_index),
        }
        if incoming.coord:
            attributes["coord"] = incoming.coord
        out.append(Message.new(tag="from", attributes=attributes).with_content(escape(incoming.title)))
    for child in cv.children:
        out.append(Message.new(tag="to", attributes={
            "branch": child.branch.branch_name,
            "index": str(child.branch.branch_index),
            "at": stamp(child.created),
        }))
    return out
