"""Memento control channel — one bound owner + current branch as a CTML surface.

The channel is a projection of :class:`MementoControl`: every command calls the control, and
the control decides whose trajectory is read. The builder is deliberately parameterized:

- ``cross_owner`` adds the ``owner`` argument to read commands and an ``owners`` command;
- ``commit`` mounts ``commit`` only when the control has an anchor hook;
- ``chat`` mounts ``chat`` only when the control has an off-record caller;
- ``branch_admin`` mounts ``fork`` / ``archive``.

The ego keeps its own channel in ``memento_channel.py`` until it adopts this one; this module
never imports the ego or an emanation.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

from ghoshell_moss.core.blueprint.channel_builder import CommandUtil, MutableChannel, new_channel
from ghoshell_moss.core.blueprint.mindflow import Signal
from ghoshell_moss.core.mindflow.mind_delivery_nucleus import new_mind_delivery_signal
from ghoshell_moss.ghosts.dolores.mementos.control import MementoControl
from ghoshell_moss.memento import MAIN

__all__ = ["build_memento_control_channel"]


def _instruction_text() -> str:
    """Mechanism, not a command list: what memento is, how places are addressed, how to recall."""
    return "\n".join([
        "## Memento (control)",
        "",
        "Memento is a git-like trajectory controller. A commit anchors one span of a session: a",
        "note of what happened, and a ref back to the raw conversation. Anchors outlive the",
        "session — readable, chat-able, recallable.",
        "",
        "The trajectory forks into branches, and branches carry confluents — references received",
        "from other lines. Locate a place by its coordinate `{branch}-{seq}`, e.g. `1-27`; an",
        "anchor coordinate names the owner too — `{owner}/{coord}`, e.g. `ego/1-27` — and the",
        "`chat` command takes such an anchor. An anchor may own a directory for the mementos",
        "tied to that moment.",
        "",
        "Recall by walking the topology: branch → anchor → its content, its conversation, or its",
        "directory.",
    ])


def _zone(tz: str | None) -> tzinfo:
    """``tz`` → tzinfo. Empty = the machine's clock; ``+08:00`` = a fixed offset; else IANA."""
    text = (tz or "").strip()
    if not text:
        return datetime.now().astimezone().tzinfo
    if text[0] in "+-":
        sign = 1 if text[0] == "+" else -1
        hours, _, minutes = text[1:].partition(":")
        return timezone(sign * timedelta(hours=int(hours), minutes=int(minutes or 0)))
    return ZoneInfo(text)


def _parse_date(value: str | None, field: str, tz: str | None = None) -> datetime | None:
    """ISO 时间串 → aware datetime; 空 = None. 解析不了抛 ValueError (命令侧转成文本提示)."""
    if value is None or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(
            f"{field} is not an ISO timestamp: {value!r} "
            "(e.g. 2026-09-01 or 2026-09-01T10:00:00+08:00)"
        ) from None
    if parsed.tzinfo is not None:
        return parsed
    try:
        zone = _zone(tz)
    except Exception:
        raise ValueError(f"tz is not a timezone: {tz!r} (an IANA name or an offset like `+08:00`)") from None
    return parsed.replace(tzinfo=zone)


async def _branches_text(control: MementoControl, *, latest_title: bool = False) -> str:
    """notice — the bound owner's branch list; only the current branch carries stats."""
    entries = await control.list_branches()
    if not entries:
        return "[memento] no branch yet."
    current = control.current_branch
    total, latest = await control.branch_stats(current)
    title = ""
    if latest_title and latest:
        try:
            view = await control.resolve(latest)
            if view is not None:
                title = f" · {view.title}"
        except Exception:
            title = ""
    lines = ["[memento] branches:"]
    for index, ref in entries:
        about = f" — {ref.description}" if ref.description else ""
        declared = f" [{ref.status}]" if ref.status else ""
        if ref.name == current:
            stats = f"  commits={total} latest={latest or '(empty)'}{title}"
            lines.append(f"  {ref.name} #{index}{declared}{about}{stats} <- you are here")
        else:
            lines.append(f"  {ref.name} #{index}{declared}{about}")
    return "\n".join(lines)


async def _view(
        control: MementoControl,
        branch: str | None,
        limit: int | None,
        coord: str | None,
        owner: str | None,
) -> str:
    if coord:
        hit = await control.resolve(coord, owner=owner)
        if hit is None:
            return f"[memento] no commit at `{coord}`"
        index = await control.branch_index(branch, owner=owner)
        if index is not None and hit.branch_index != index:
            return (
                f"[memento] `{coord}` lives on branch #{hit.branch_index}; "
                "a cursor only scrolls the line it belongs to"
            )
    message = await control.aview(branch, n=limit, until=coord, owner=owner)
    if message is None:
        return f"[memento] no branch `{branch}`"
    return message.to_content_string()


async def _branches(
        control: MementoControl,
        offset: int,
        limit: int,
        owner: str | None,
) -> str:
    total, page = await control.branch_catalog(offset, limit, owner=owner)
    if not page:
        return f"[memento] no branches at offset {offset} (total {total})"
    current = control.current_branch if owner is None else ""
    lines = [f"[memento] branches {offset + 1}-{offset + len(page)} of {total}:"]
    for index, ref, active in page:
        about = f" — {ref.description}" if ref.description else ""
        declared = f" [{ref.status}]" if ref.status else ""
        status = "" if active else " (archived)"
        here = " <- you are here" if ref.name == current else ""
        lines.append(f"  {ref.name} #{index}{declared}{about}{status}{here}")
    return "\n".join(lines)


async def _read_commit(control: MementoControl, coord: str, owner: str | None) -> str:
    try:
        text = await control.read(coord, owner=owner)
    except KeyError:
        return f"[memento] no commit at `{coord}`"
    except RuntimeError as exc:
        return f"[memento] {exc}"
    return text or f"[memento] nothing was said in that span ({coord})"


async def _history(
        control: MementoControl,
        branch: str | None,
        from_date: str | None,
        until_date: str | None,
        tz: str,
        owner: str | None,
) -> str:
    try:
        start = _parse_date(from_date, "from_date", tz)
        end = _parse_date(until_date, "until_date", tz)
    except ValueError as error:
        return f"[memento] {error}"
    try:
        digests = await control.list_commits(branch, from_date=start, until_date=end, owner=owner)
    except LookupError:
        return f"[memento] no branch `{branch}`"
    if not digests:
        line = branch or (control.current_branch if owner is None else MAIN)
        return f"[memento] no commits in {line} for that range"
    lines: list[str] = []
    for digest in digests:
        broken = " (broken placeholder, chat unavailable)" if digest.broken else ""
        lines.append(f"{digest.coord} {digest.title}{broken}")
        if digest.body:
            lines.extend(f"    {line}" for line in digest.body.splitlines())
    return "\n".join(lines)


async def _memento_dir(control: MementoControl, coord: str, owner: str | None) -> str:
    try:
        return await control.memento_dir(coord, owner=owner)
    except KeyError:
        return f"[memento] no commit at `{coord}`"


async def _owners(control: MementoControl) -> str:
    names = control.owners()
    if not names:
        return "[memento] no owners yet."
    lines = ["[memento] owners:"]
    lines.extend(f"  {name}" for name in names)
    return "\n".join(lines)


async def _start_chat(
        control: MementoControl,
        anchor: str,
        prompt: str,
        owner: str | None,
        running: set[object],
) -> str:
    view = await control.resolve_anchor(anchor, owner=owner)
    if view is None:
        return f"[memento] no commit at `{anchor}`"
    if view.is_broken:
        return f"[memento] `{anchor}` has no context to talk to; read it instead"

    logger = CommandUtil.logger()

    async def _answer() -> Signal:
        token = object()
        running.add(token)
        started_at = time.monotonic()
        outcome = "aborted"
        try:
            try:
                text = await control.chat(anchor, prompt, owner=owner)
            except asyncio.CancelledError:
                outcome = "cancelled"
                raise
            except Exception as exc:
                outcome = f"failed: {exc}"
                return new_mind_delivery_signal(
                    f"[memento] chat with {anchor} failed: {exc}",
                    kind="memento.chat",
                    description=f"chat with {anchor} failed",
                )
            outcome = "ok"
            return new_mind_delivery_signal(
                text,
                kind="memento.chat",
                description=f"answer from {anchor}",
            )
        finally:
            running.discard(token)
            logger.info(
                "[memento] chat with %s finished: %s in %.1fs, %d still running",
                anchor, outcome, time.monotonic() - started_at, len(running),
            )

    await CommandUtil.create_signal_task(closure=_answer)
    return f"[memento] asking {anchor} — the answer will arrive as a signal"


def build_memento_control_channel(
        control: MementoControl,
        *,
        cross_owner: bool = False,
        commit: bool = True,
        chat: bool = True,
        branch_admin: bool = False,
        name: str = "memento",
        description: str | None = None,
        latest_title: bool = False,
) -> MutableChannel:
    """Build the control's CTML surface.

    ``cross_owner`` widens reads (never writes); ``commit``/``chat`` mount only when the
    control has the matching hook; ``branch_admin`` mounts the branch lifecycle writes — fork,
    archive, and `document`, which changes a line's own claim about itself.
    """
    if description is None:
        description = (
            "Your own trajectory — commits as anchors, lines as directions, and a directory "
            "per anchor."
        )
    chan = new_channel(name=name, description=description)
    running_chats: set[object] = set()

    @chan.build.instruction
    async def _instruction() -> str:
        return _instruction_text()

    @chan.build.notice
    async def _branches_notice() -> str:
        return await _branches_text(control, latest_title=latest_title)

    # ── read commands ────────────────────────────────────────────────────────

    if cross_owner:

        @chan.build.command(name="view", always_observe=True)
        async def view(
                branch: str | None = None,
                limit: int | None = None,
                coord: str | None = None,
                owner: str | None = None,
        ) -> str:
            """Look at one line's view — the window at the tip, or one scrolled back by coordinate.

            :param branch: branch name. None = the line you are on.
            :param limit: at most how many commits, counted back from the window's end.
            :param coord: cursor — render the trajectory *before* this commit, e.g. `1-700`.
            :param owner: another memento owner to read; None = your own trajectory.
            """
            return await _view(control, branch, limit, coord, owner)

        @chan.build.command(name="branches", always_observe=True)
        async def branches(offset: int = 0, limit: int = 20, owner: str | None = None) -> str:
            """List every branch — closed lines included — one page at a time.

            :param offset: start at this 0-based branch position; `total` in the answer says how to page.
            :param limit: rows in this page, 20 by default.
            :param owner: another memento owner to read; None = your own trajectory.
            """
            return await _branches(control, offset, limit, owner)

        @chan.build.command(name="read", always_observe=True)
        async def read(coord: str, owner: str | None = None) -> str:
            """Read a span's raw conversation.

            :param coord: commit coordinate, e.g. `1-27`.
            :param owner: another memento owner to read; None = your own trajectory.
            """
            return await _read_commit(control, coord, owner)

        @chan.build.command(name="history", always_observe=True)
        async def history(
                branch: str | None = None,
                from_date: str | None = None,
                until_date: str | None = None,
                tz: str = "",
                owner: str | None = None,
        ) -> str:
            """List one line's commits over a time range — like `git log --oneline`, with detail.

            :param branch: None = the line you are on.
            :param from_date: start of the range, inclusive; ISO.
            :param until_date: end of the range, inclusive; ISO.
            :param tz: an IANA name or an offset like `+08:00`; empty = this machine's clock.
            :param owner: another memento owner to read; None = your own trajectory.
            """
            return await _history(control, branch, from_date, until_date, tz, owner)

        @chan.build.command(name="memento_dir", always_observe=True)
        async def memento_dir(coord: str, owner: str | None = None) -> str:
            """The directory this commit owns — only the address, never created here.

            :param coord: commit coordinate, e.g. `1-27`.
            :param owner: another memento owner's anchor; None = your own trajectory.
            """
            return await _memento_dir(control, coord, owner)

        @chan.build.command(name="owners", always_observe=True)
        async def owners() -> str:
            """List every memento owner in this ghost home."""
            return await _owners(control)

    else:

        @chan.build.command(name="view", always_observe=True)
        async def view(
                branch: str | None = None,
                limit: int | None = None,
                coord: str | None = None,
        ) -> str:
            """Look at one line's view — the window at the tip, or one scrolled back by coordinate.

            :param branch: branch name. None = the line you are on.
            :param limit: at most how many commits, counted back from the window's end.
            :param coord: cursor — render the trajectory *before* this commit, e.g. `1-700`.
            """
            return await _view(control, branch, limit, coord, None)

        @chan.build.command(name="branches", always_observe=True)
        async def branches(offset: int = 0, limit: int = 20) -> str:
            """List every branch — closed lines included — one page at a time.

            :param offset: start at this 0-based branch position; `total` in the answer says how to page.
            :param limit: rows in this page, 20 by default.
            """
            return await _branches(control, offset, limit, None)

        @chan.build.command(name="read", always_observe=True)
        async def read(coord: str) -> str:
            """Read a span's raw conversation.

            :param coord: commit coordinate, e.g. `1-27`.
            """
            return await _read_commit(control, coord, None)

        @chan.build.command(name="history", always_observe=True)
        async def history(
                branch: str | None = None,
                from_date: str | None = None,
                until_date: str | None = None,
                tz: str = "",
        ) -> str:
            """List one line's commits over a time range — like `git log --oneline`, with detail.

            :param branch: None = the line you are on.
            :param from_date: start of the range, inclusive; ISO.
            :param until_date: end of the range, inclusive; ISO.
            :param tz: an IANA name or an offset like `+08:00`; empty = this machine's clock.
            """
            return await _history(control, branch, from_date, until_date, tz, None)

        @chan.build.command(name="memento_dir", always_observe=True)
        async def memento_dir(coord: str) -> str:
            """The directory this commit owns — only the address, never created here.

            :param coord: commit coordinate, e.g. `1-27`.
            """
            return await _memento_dir(control, coord, None)

    # ── chat ─────────────────────────────────────────────────────────────────

    if chat and control.can_chat:

        @chan.build.named_notices
        async def _chat_tasks() -> dict[str, str | None]:
            count = len(running_chats)
            return {"chat": "none" if count == 0 else f"{count} running"}

        if cross_owner:

            @chan.build.command(name="chat", always_observe=True)
            async def chat(anchor: str, prompt: str, owner: str | None = None) -> str:
                """Talk one round with the context of a memento anchor — the answer arrives later.

                :param anchor: an anchor coordinate — `{owner}/{coord}` (e.g. `ego/1-27`,
                    `explorer/9-3`), or a bare `{branch}-{seq}` on the owner below.
                :param prompt: what you want to ask.
                :param owner: the owner for a bare `anchor`; None = your own trajectory.
                """
                return await _start_chat(control, anchor, prompt, owner, running_chats)

        else:

            @chan.build.command(name="chat", always_observe=True)
            async def chat(anchor: str, prompt: str) -> str:
                """Talk one round with the context of a memento anchor — the answer arrives later.

                :param anchor: an anchor coordinate — `{owner}/{coord}` or `{branch}-{seq}`.
                :param prompt: what you want to ask.
                """
                return await _start_chat(control, anchor, prompt, None, running_chats)

    # ── commit ───────────────────────────────────────────────────────────────

    if commit and control.can_commit:

        @chan.build.command(name="commit", always_observe=True)
        async def commit(text__: str = "", op: str = "") -> str:
            """Write an anchor at the current position.

            The note is the whole message: write it yourself — this control has no background
            summarizer. An ``op`` prefixes the first line (e.g. ``replan``); an op needs a note.
            """
            try:
                async with control:
                    ref = await control.commit(text__, op)
            except (ValueError, RuntimeError) as exc:
                return f"[memento] {exc}"
            if ref is None:
                return "[memento] nothing new since the last anchor — not committed"
            index = await control.branch_index(control.current_branch)
            coord = f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"
            return f"[memento] committed {coord}"

    # ── branch lifecycle ─────────────────────────────────────────────────────

    if branch_admin:

        @chan.build.command(name="fork")
        async def fork(name: str, description: str = "", coord: str = "") -> str:
            """Open a new line from this one — at the tip, or from a past coordinate on it.

            :param name: the new line's name — unique, no path separators.
            :param description: one line on what this line is for; it rides the branch list.
            :param coord: fork from this commit (`{index}-{seq}`) instead of the tip.
            """
            try:
                async with control:
                    branch = await control.fork(name, description, coord)
            except (ValueError, LookupError) as error:
                return f"[memento] {error}"
            anchor = coord or "the tip"
            return f"[memento] forked `{branch.ref.name}` #{branch.index} from {anchor}"

        @chan.build.command(name="archive")
        async def archive(name: str) -> str:
            """Close a line and every line forked from it.

            Not deletion: the trajectory stays readable by index, the name is just released.
            The current line cannot be archived.

            :param name: the branch to close.
            """
            try:
                async with control:
                    closed = await control.archive(name)
            except (ValueError, NameError, FileNotFoundError) as error:
                return f"[memento] {error}"
            if not closed:
                return f"[memento] `{name}` was already closed; nothing to archive"
            names = ", ".join(f"{addr.branch_name} #{addr.branch_index}" for addr in closed)
            return f"[memento] archived {len(closed)} line(s), deepest first: {names}"

        if control.can_commit:

            @chan.build.command(name="document")
            async def document(branch: str = "", description: str = "", status: str = "") -> str:
                """Change a line's label or its declared status — and record the change on that line.

                A label that changes silently makes the line claim a purpose it never recorded,
                so the write lands twice: the meta now, an `op=describe` anchor on that line at
                once. Mounted only when this control can write an anchor — a face that could
                change the label but not record it would be telling half the story.

                :param branch: the line; empty = the one you are on.
                :param description: the new one-line label; empty = leave it.
                :param status: `active`, `parked` or `done`; empty = leave it.
                """
                try:
                    async with control:
                        return await control.document(
                            branch or None,
                            description=description or None,
                            status=status or None,
                        )
                except (ValueError, LookupError) as error:
                    return f"[memento] {error}"

    return chan
