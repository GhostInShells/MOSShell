"""MementoControl — one owner and one current branch, projected as view and channel.

This is the branch-scoped control the manager hands out. It knows nothing about the ego or
about emanations: it opens an owner, keeps a current branch, reads and renders the branch,
and writes anchors through hooks the caller supplies. The ego keeps its own governance in
``_ego_memento.py``; this class is the reference implementation that governance can adopt
later.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionRef
from ghoshell_moss.memento import MAIN
from ghoshell_moss.memento.abcd import BranchMeta, BranchRef, CommitMessage, CommitRef, CommitView
from ghoshell_moss.memento.aio import AioBranch, AioMemento
from ghoshell_moss.message import Message

from .anchor import CommitAnchor, parse_anchor
from .view import MementoViewConfig, render_memento

if TYPE_CHECKING:
    from ghoshell_moss.core.blueprint.channel_builder import MutableChannel

    from .manager import DoloresMementoManager

__all__ = ["CommitDigest", "MementoControl"]

_FORBIDDEN_BRANCH_NAMES = {".", ".."}

ReadCommit = Callable[[CommitView], Awaitable[str]]
ChatAtCommit = Callable[[CommitView, str], Awaitable[str]]
CommitAnchorHook = Callable[[], Awaitable[DshSessionRef | None]]


def _validate_branch_name(name: str, *, reserved: set[str] | None = None) -> str:
    """Keep a branch name safe as a file stem and out of the reserved words."""
    cleaned = (name or "").strip()
    if not cleaned:
        raise ValueError("branch name must not be empty")
    if cleaned in _FORBIDDEN_BRANCH_NAMES or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise ValueError(f"branch name '{name}' is not a safe file name")
    if cleaned.startswith("."):
        raise ValueError(f"branch name '{name}' must not start with '.'")
    if reserved and cleaned in reserved:
        raise ValueError(f"branch name '{name}' is reserved")
    return cleaned


@dataclass(frozen=True)
class CommitDigest:
    """One row of a branch's history — ``git log --oneline`` plus its body."""

    coord: str
    seq: int
    title: str
    body: str
    created: datetime
    broken: bool = False


class MementoControl:
    """The read/write/control surface of one owner + one current branch.

    ``ground_dir``/``template``/``boundary`` are the caller's branch-ground convention;
    ``ground_dir=None`` means the rendered view has no branch ground child.

    The owner handle is held strongly: the manager only keeps weak references. Enter the
    control only when the caller does **not** already hold the owner's write block; reads
    never need it. A write must run inside the block.
    """

    def __init__(
            self,
            mementos: DoloresMementoManager,
            memento: AioMemento,
            branch: str,
            *,
            config: MementoViewConfig | None = None,
            ground_dir: str | Path | None = None,
            template: str | None = None,
            boundary: str | Path | None = None,
            read: ReadCommit | None = None,
            chat: ChatAtCommit | None = None,
            commit_anchor: CommitAnchorHook | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        self._mementos = mementos
        self._memento = memento
        self._branch = _validate_branch_name(branch)
        self._config = config or MementoViewConfig()
        self._ground_dir = Path(ground_dir) if ground_dir is not None else None
        self._template = template
        self._boundary = Path(boundary) if boundary is not None else None
        self._read = read
        self._chat = chat
        self._commit_anchor = commit_anchor
        self._logger = logger or logging.getLogger("moss.mementos")
        self._channel: MutableChannel | None = None
        self._channel_flags: tuple | None = None

    # ── identity ─────────────────────────────────────────────────────────────

    @property
    def owner(self) -> str:
        return self._memento.owner

    @property
    def current_branch(self) -> str:
        return self._branch

    @property
    def config(self) -> MementoViewConfig:
        return self._config

    @property
    def can_read(self) -> bool:
        return self._read is not None

    @property
    def can_chat(self) -> bool:
        return self._chat is not None

    @property
    def can_commit(self) -> bool:
        return self._commit_anchor is not None

    def owners(self) -> list[str]:
        """Every owner under the memento home — the cross-owner read surface."""
        return self._mementos.owners()

    def switch_branch(self, name: str) -> None:
        """Move the control's identity onto another line — reads and writes follow it."""
        self._branch = _validate_branch_name(name)

    # ── scope ────────────────────────────────────────────────────────────────

    def _scoped(self, owner: str | None) -> AioMemento:
        if owner is None:
            return self._memento
        return self._mementos.get(owner)

    def _default_branch(self, owner: str | None, name: str | None) -> str:
        if name:
            return name
        return self._branch if owner is None else MAIN

    async def _branch_handle(self, name: str | None = None, *, owner: str | None = None) -> AioBranch:
        target = self._default_branch(owner, name)
        branch = await self._scoped(owner).aget_branch(target)
        if branch is None:
            raise LookupError(f"memento branch '{target}' not found")
        return branch

    async def ensure_branch(
            self,
            name: str | None = None,
            description: str = "",
            *,
            metatype: str = "",
            metadata: dict | None = None,
    ) -> AioBranch:
        """Create the branch when absent; the write block must be held.

        "Absent" means no **active** pointer. An archived line is readable by name, but that is
        not the line being ensured: the name was released, and a new task on the same scope must
        create it again rather than write into the archived one.

        ``metatype`` / ``metadata`` are branch-creation facts: a caller that owns a line (a
        worker owning a scope, say) records what the line is *about* here, so a cold read of
        ``branches.jsonl`` + ``meta.json`` never has to parse a description back into data.
        """
        target = _validate_branch_name(name or self._branch)
        branch = await self._memento.aget_branch(target, archived=False)
        if branch is None:
            branch = await self._memento.acreate_branch(
                target,
                description,
                metatype=metatype,
                metadata=metadata,
            )
        self._branch = target
        return branch

    async def branch_meta(self) -> BranchMeta:
        """The current line's creation metadata — public-internal for the line's owner.

        A worker reads its own branch metadata (scope root, workspace) without reaching into the
        memento's private handles. Read-only; the write block is not required.
        """
        branch = await self._branch_handle()
        return branch.meta()

    async def branch_path(self) -> Path:
        """The current line's directory — where its own cognitive face may live.

        Public-internal for the same reason as :meth:`branch_meta`: the owner of a line may
        keep a ``GROUND.md`` beside its commits without learning the storage layout.
        """
        branch = await self._branch_handle()
        return branch.path

    # ── reads ────────────────────────────────────────────────────────────────

    async def list_branches(self, *, owner: str | None = None) -> list[tuple[int, BranchRef]]:
        return await self._scoped(owner).alist_branch_entries()

    async def branch_index(self, name: str | None = None, *, owner: str | None = None) -> int | None:
        target = self._default_branch(owner, name)
        for index, ref in await self.list_branches(owner=owner):
            if ref.name == target:
                return index
        return None

    async def branch_stats(self, name: str | None = None) -> tuple[int, str]:
        """``(commits_total, latest_coord)`` for the branch this control lives on."""
        branch = await self._memento.aget_branch(name or self._branch)
        if branch is None:
            return 0, ""
        commits = await branch.acommits()
        if not commits:
            return 0, ""
        return len(commits), f"{branch.index}-{commits[-1].seq}"

    async def document(
            self,
            name: str | None = None,
            *,
            description: str | None = None,
            status: str | None = None,
            owner: str | None = None,
    ) -> str:
        """Change a line's label and its declared status — and record the change on that line.

        A label that changes silently makes the trajectory claim a purpose it never recorded, so
        the write lands twice: meta (and its ref mirror) now, an ``op=describe`` anchor at the
        current position if this control can write one.
        """
        if description is None and status is None:
            return "[memento] nothing to change"
        branch = await self._branch_handle(name, owner=owner)
        meta = await branch.adocument(description=description, status=status)
        changed: list[str] = []
        if description is not None:
            changed.append(f"description {meta.description!r}")
        if status is not None:
            changed.append(f"status {meta.status!r}")
        line = branch.ref.name
        receipt = f"[memento] {line} — " + ", ".join(changed)
        if not self.can_commit:
            return receipt + " (not recorded: this control cannot write an anchor)"
        ref = await self.commit(
            f"describe {line}: " + ", ".join(changed),
            op="describe",
            branch=line,
        )
        if ref is None:
            return receipt + " (no anchor: nothing new to record)"
        return receipt + " · recorded"

    async def branch_catalog(
            self,
            offset: int = 0,
            limit: int = 20,
            *,
            owner: str | None = None,
    ) -> tuple[int, list[tuple[int, BranchRef, bool]]]:
        return await self._scoped(owner).alist_branch_catalog(offset=offset, limit=limit)

    async def list_commits(
            self,
            name: str | None = None,
            *,
            from_date: datetime | None = None,
            until_date: datetime | None = None,
            owner: str | None = None,
    ) -> list[CommitDigest]:
        branch = await self._branch_handle(name, owner=owner)
        digests: list[CommitDigest] = []
        for ref in await branch.aquery_commits(from_date=from_date, until_date=until_date):
            view = await branch.aget_commit(ref.seq)
            if view is None:
                continue
            digests.append(CommitDigest(
                coord=view.coord,
                seq=view.seq,
                title=view.title,
                body=view.body,
                created=view.created,
                broken=view.is_broken,
            ))
        return digests

    async def resolve(self, coord: str, *, owner: str | None = None) -> CommitView | None:
        return await self._scoped(owner).aresolve_commit(coord)

    async def resolve_anchor(self, anchor: str, *, owner: str | None = None) -> CommitView | None:
        """Anchor coordinate (``owner/coord`` or bare ``coord``) → CommitView; bad/missing → None."""
        try:
            parsed_owner, coord = parse_anchor(anchor)
        except ValueError:
            return None
        return await self.resolve(coord, owner=parsed_owner or owner)

    async def aview(
            self,
            name: str | None = None,
            *,
            n: int | None = None,
            until: str | None = None,
            owner: str | None = None,
    ) -> Message | None:
        """Render a branch view into the ``<memento>`` block — the epoch face."""
        memento = self._scoped(owner)
        branch = await memento.aget_branch(self._default_branch(owner, name))
        if branch is None:
            return None
        view = await branch.aview(
            n=n if n is not None else self._config.view_limit,
            until=await self._seq_before(branch, until, memento),
            titles=self._config.digest_titles,
        )
        return await render_memento(
            memento, view,
            config=self._config,
            # A branch ground belongs to the owner whose line it is. A cross-owner read is a
            # read of someone else's line; rendering the caller's ground_dir against their
            # branch id would touch a directory that is not this line's face (or create a
            # stray one). The path is the interface for another owner's desk.
            ground_dir=self._ground_dir if owner is None else None,
            template=self._template if owner is None else None,
            boundary=self._boundary if owner is None else None,
            logger=self._logger,
        )

    async def _seq_before(
            self,
            branch: AioBranch,
            coord: str | None,
            memento: AioMemento,
    ) -> int | None:
        if not coord:
            return None
        view = await memento.aresolve_commit(coord)
        if view is None or view.branch_index != branch.index:
            return None
        return view.seq

    async def read(self, coord: str, *, owner: str | None = None) -> str:
        """Read a span's raw conversation through the injected reader."""
        view = await self._require_commit(coord, owner=owner)
        if self._read is None:
            raise RuntimeError("no memento read source is bound")
        return await self._read(view)

    async def chat(self, anchor: str, prompt: str, *, owner: str | None = None) -> str:
        """Ask the self at an anchor one off-record question through the injected caller."""
        view = await self.resolve_anchor(anchor, owner=owner)
        if view is None:
            raise KeyError(f"memento commit {anchor} not found")
        if view.is_broken:
            raise ValueError(f"commit {view.coord} has no context to talk to; read it instead")
        if self._chat is None:
            raise RuntimeError("no memento chat caller is bound")
        return await self._chat(view, prompt)

    async def memento_dir(self, coord: str, *, owner: str | None = None) -> str:
        """The commit's memento directory address — never created here."""
        view = await self._require_commit(coord, owner=owner)
        return str(view.memento_file(self._scoped(owner).root).parent)

    async def _require_commit(self, coord: str, *, owner: str | None = None) -> CommitView:
        view = await self.resolve(coord, owner=owner)
        if view is None:
            raise KeyError(f"memento commit {coord} not found")
        return view

    # ── writes ───────────────────────────────────────────────────────────────

    async def commit(
            self,
            note: str = "",
            op: str = "",
            *,
            target: str = "",
            branch: str | None = None,
            metadata: dict | None = None,
            anchor: DshSessionRef | None = None,
    ) -> CommitRef | None:
        """Write one anchor at the caller-supplied anchor; empty span means no commit.

        ``metadata`` is the caller's replay convention: an emanation records the fork anchor,
        the task and its scope there, so (anchor, note) is enough to run the same case again.
        The two coordinate keys always come from this control and cannot be overwritten — they
        are what every reader resolves the commit by.

        ``anchor`` overrides the bound hook for one call. A branch's ask belongs to the *ego's*
        turn — the span that proposed the task — while its answer belongs to the worker's own
        session; the same line therefore carries both kinds of anchors. An explicit anchor is
        written as given (the caller has already decided its span).

        ``target`` is the op line's parenthesised target: ``op(target): content`` — e.g. a
        commune work's commit writes ``work(<name>): <title>`` onto the commune branch.
        """
        if anchor is None:
            if self._commit_anchor is None:
                raise RuntimeError("no memento commit anchor is bound")
            anchor = await self._commit_anchor()
        if anchor is None:
            return None
        message = self._message(note, op, target)
        handle = await self._branch_handle(branch)
        payload = dict(metadata or {})
        CommitAnchor(ref=anchor).put(payload)
        return await handle.acommit(
            message=message,
            metatype="session",
            metadata=payload,
        )

    @staticmethod
    def _message(note: str, op: str, target: str = "") -> str:
        if not op:
            return note
        note = note.strip()
        if not note:
            raise ValueError(
                f"op `{op}` needs a note — write the restart point yourself",
            )
        first, _, rest = note.partition("\n")
        return CommitMessage(
            op=op, target=target, content=first.strip(), body=rest,
        ).to_str()

    async def fork(self, name: str, description: str = "", coord: str = "") -> AioBranch:
        """Open a new line from this one, at the tip or from a coordinate on it."""
        name = _validate_branch_name(name, reserved={self._branch})
        branch = await self._branch_handle()
        commit_id = ""
        if coord:
            view = await self.resolve(coord)
            if view is None:
                raise ValueError(f"coordinate '{coord}' does not resolve")
            if view.branch_index != branch.index:
                raise ValueError(
                    f"coordinate '{coord}' is on branch #{view.branch_index}; "
                    "a line can only be forked from the one you are on",
                )
            commit_id = view.ref.id
        return await branch.afork(name, description, commit_id=commit_id)

    async def archive(self, name: str) -> list:
        """Close a line and its descendants; this control's own line is protected."""
        if name == self._branch:
            raise ValueError(f"branch '{name}' is your current line; it cannot be archived")
        return await self._memento.async_archive_branch(name)

    # ── channel projection ───────────────────────────────────────────────────

    def as_channel(
            self,
            *,
            cross_owner: bool = False,
            commit: bool = True,
            chat: bool = True,
            branch_admin: bool = False,
            name: str = "memento",
            description: str | None = None,
            latest_title: bool = False,
    ) -> MutableChannel:
        """Project this control as a CTML channel; built once, then cached."""
        flags = (cross_owner, commit, chat, branch_admin, name, description, latest_title)
        if self._channel is not None and self._channel_flags == flags:
            return self._channel
        from ghoshell_moss.ghosts.dolores.channels.memento_channel import (
            build_memento_control_channel,
        )

        self._channel = build_memento_control_channel(
            self,
            cross_owner=cross_owner,
            commit=commit,
            chat=chat,
            branch_admin=branch_admin,
            name=name,
            description=description,
            latest_title=latest_title,
        )
        self._channel_flags = flags
        return self._channel

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def __aenter__(self) -> MementoControl:
        await self._memento.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self._memento.__aexit__(exc_type, exc_val, exc_tb)
