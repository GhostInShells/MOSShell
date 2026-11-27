"""Memento's minimal filesystem implementation — the Branch / Memento contract in ``abcd.py``.

Storage binds to one local path (the owner root):

    {owner}/
      .lock                                 # owner gate: held by the one writable process
      branches.jsonl                        # branch log, append-only
      {branch_name}.ref.json                # the current pointer (BranchRef)
      branches/{branch_id}/
        meta.json                           # BranchMeta
        commits.jsonl                       # append-only CommitRef, in order (authoritative)
        commit_notes.jsonl                  # bypass Notes (last-wins, droppable, rebuildable)
        confluences.jsonl                   # inbox: references received from other branches
        children.jsonl                      # outbox: branches created from this one
      commits/{YYYY}/{MM}/cmt_{coord}/       # the commit's node space (a convention, lazy)
        MEMENTO.md                          # the node's index file, self-explaining entry

Identity (this implementation's convention — the contract only promises an opaque,
owner-unique string):
- a branch id is ``b{index}``: the position in the append-only branch log, so it never repeats;
- a commit id is its coordinate ``{index}-{seq}``: the seq is frozen when the commit is written.
Both are derived from positions the logs already guarantee, so a separate allocator would only
add a second name for the same object. Branches and commits written before this convention carry
ULIDs; an id is opaque to every reader, so the two forms coexist without migration.

Discipline:
- An owner is opened **writable or read-only, once for the life of the process**. Writable =
  this process holds ``<root>/.lock`` and keeps it; read-only = every write raises
  ``MementoReadonlyError``. Exactly one writable process per root is the host's guarantee;
  memento does not arbitrate between processes and has no per-write lock or retry.
- A write is an ordered append or an atomic replace. A reader takes nothing, creates nothing,
  and skips a torn trailing line.
- A sync read is the cached fast path; an ``a``-prefixed method re-reads through aiofiles (IO-costly).
- The node space is an **unmanaged asset area**: memento only reports whether ``MEMENTO.md``
  exists — one walk per branch view, one stat per single read — and never reads or cleans it.
  A directory appears only when something is put there: ``ensure_memento``, or a writer
  putting a file in. The read path never creates one.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import aiofiles

from ghoshell_moss.contracts.workspace import FileLocker
from ghoshell_moss.memento.abcd import (
    COMMIT_MEMENTO_FILE,
    Branch,
    BranchMeta,
    BranchRef,
    BranchAddr,
    BranchEvent,
    BranchHistory,
    BranchView,
    Child,
    CommitRef,
    Confluence,
    CommitView,
    ForkRef,
    Memento,
    MementoReadonlyError,
    Note,
)

__all__ = ["FsBranch", 'FsMemento', 'new_local_memento', 'new_local_memento_from_root', 'owner_dir_for']

logger = logging.getLogger(__name__)

_MEMENTO_TEMPLATE = """# MEMENTO — {coord}

This directory belongs to commit `{coord}` (created {created}).

Nothing here is managed: memento does not version it, sync it, or clean it up. What
this place holds, and how it is governed, is yours to write down.

This template text is still here, which means nothing has been written yet. Replace
it with the index of this place — what this commit produced, what a reader should
look at first.
"""


def _now_utc() -> datetime:
    """The record's instant — UTC, one axis for every row.

    The stored value is an absolute point; which clock a reader sees is a render-time
    question (the body's OS zone), never something the record freezes.
    """
    return datetime.now(timezone.utc)


def _ensure_aware(t: datetime) -> datetime:
    if t.tzinfo is None:
        return t.replace(tzinfo=timezone.utc)
    return t


# ── filesystem helpers ─────────────────────────────────────────────────────────


JsonRow = dict[str, Any] | str
"""A parsed row, or the raw line that could not be parsed.

Readers never raise on a bad line: they hand it back as text and let the caller decide. A
trajectory that refuses to advance because one line is unreadable is worse than one that
records what it lost.
"""


def _parse_lenient(raw: str) -> list[JsonRow]:
    """Split jsonl without raising. Positions are preserved: a bad line keeps its slot."""
    if not raw.strip():
        return []
    rows: list[JsonRow] = []
    for line in raw.rstrip("\n").split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            rows.append(stripped)
            continue
        rows.append(parsed if isinstance(parsed, dict) else stripped)
    return rows


def _read_jsonl(path: Path) -> list[JsonRow]:
    """Read jsonl leniently — a bad line is returned as text, not raised."""
    if not path.exists():
        return []
    return _parse_lenient(path.read_text(encoding="utf-8"))


async def _aread_jsonl(path: Path) -> list[JsonRow]:
    """The aiofiles variant (IO-costly). Same lenient semantics."""
    if not path.exists():
        return []
    async with aiofiles.open(path, "r", encoding="utf-8") as f:
        return _parse_lenient(await f.read())


def _parse_commits(rows: list[JsonRow]) -> list[CommitRef]:
    """The authoritative timeline, with positions preserved as the coordinates depend on them.

    A row that cannot be read becomes a **corrupt placeholder** at its own position: the
    coordinate space stays intact, ``len(commits) + 1`` still yields the next seq, and the loss
    is visible on the anchor instead of being buried in a log.
    """
    refs: list[CommitRef] = []
    for position, row in enumerate(rows, start=1):
        if isinstance(row, str):
            logger.error("corrupt commit row at %s:%d", "commits.jsonl", position)
            refs.append(CommitRef(seq=position, metatype="corrupt",
                                  metadata={"error": f"unreadable row: {row[:120]}"}))
            continue
        try:
            ref = CommitRef(**row)
        except Exception as error:  # noqa: BLE001 — a corrupt row must not wedge the branch
            logger.exception("invalid commit row at position %d", position)
            refs.append(CommitRef(seq=position, metatype="corrupt",
                                  metadata={"error": f"invalid row: {type(error).__name__}"}))
            continue
        if ref.seq != position:
            logger.error("commit seq mismatch at position %d: row says %d", position, ref.seq)
            refs.append(CommitRef(seq=position, metatype="corrupt",
                                  metadata={"error": f"seq mismatch: row says {ref.seq}"}))
            continue
        refs.append(ref)
    return refs


def _parse_notes(rows: list[JsonRow]) -> dict[str, Note]:
    """Notes are a side channel the contract allows to be lost: an unreadable row is dropped."""
    result: dict[str, Note] = {}
    for row in rows:
        if isinstance(row, str):
            logger.warning("dropping unreadable note row: %r", row[:80])
            continue
        try:
            note = Note(**row)
        except Exception:  # noqa: BLE001 — a droppable channel never blocks a read
            logger.warning("dropping invalid note row", exc_info=True)
            continue
        result[note.commit_id] = note
    return result


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Append single-line JSON rows with O_APPEND; POSIX keeps a sub-PIPE_BUF line atomic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def _write_text(path: Path, text: str) -> None:
    """Write one text file through tmp + fsync + atomic rename (the parent directory is created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.")
    try:
        os.write(fd, text.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rename(tmp_name, str(path))


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    """Write one JSON file through tmp + fsync + atomic rename."""
    _write_text(path, json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    return json.loads(raw)


# ── FsBranch ───────────────────────────────────────────────────────────────────


class FsBranch(Branch):
    """A branch object pointing at one directory."""

    def __init__(
            self,
            memento: "FsMemento",
            branch_id: str,
            name: str,
            description: str,
            created: datetime,
            *,
            index: int | None = None,
            parent_id: str = "",
    ):
        self._memento = memento
        self._branch_id = branch_id
        self._name = name
        self._description = description
        self._created = created
        self._index = index
        self._parent_id = parent_id
        self._meta_cache: BranchMeta | None = None
        self._commits_cache: list[CommitRef] | None = None
        self._notes_cache: dict[str, Note] | None = None

    # ── paths ──
    def _dir(self) -> Path:
        return self._memento.root / "branches" / self._branch_id

    def _commits_path(self) -> Path:
        return self._dir() / "commits.jsonl"

    def _notes_path(self) -> Path:
        return self._dir() / "commit_notes.jsonl"

    def _meta_path(self) -> Path:
        return self._dir() / "meta.json"

    def _inbox_path(self) -> Path:
        return self._dir() / "confluences.jsonl"

    def _claimed_path(self) -> Path:
        return self._dir() / ".confluences.jsonl"

    def _children_inbox_path(self) -> Path:
        return self._dir() / "children.jsonl"

    def _claimed_children_path(self) -> Path:
        return self._dir() / ".children.jsonl"

    # ── construction-time facts ──
    @property
    def ref(self) -> BranchRef:
        return BranchRef(name=self._name, description=self._description, branch_id=self._branch_id,
                         parent_id=self._parent_id, created=self._created)

    def address(self) -> BranchAddr:
        """Who this branch is, in the shape a record stores — the input to every event."""
        return BranchAddr(branch_id=self._branch_id, branch_name=self._name, branch_index=self.index)

    @property
    def path(self) -> Path:
        return self._dir()

    def meta(self) -> BranchMeta:
        if self._meta_cache is None:
            data = _read_json(self._meta_path())
            if data is None:
                raise FileNotFoundError(f"branch meta missing: {self._meta_path()}")
            self._meta_cache = BranchMeta(**data)
        return self._meta_cache

    @property
    def index(self) -> int:
        if self._index is None:  # one meta read per branch object, then memory
            self._index = self.meta().index
        return self._index

    @property
    def owner(self) -> str:
        return self._memento.owner

    # ── reads (cached fast path) ──
    def commits(self) -> list[CommitRef]:
        """The branch's anchors in order — the cached list itself; callers treat it read-only."""
        if self._commits_cache is None:
            self._commits_cache = _parse_commits(_read_jsonl(self._commits_path()))
        return self._commits_cache

    def notes(self) -> dict[str, Note]:
        """``commit_id -> Note`` — the cached map itself; callers treat it read-only."""
        if self._notes_cache is None:
            self._notes_cache = _parse_notes(_read_jsonl(self._notes_path()))
        return self._notes_cache

    # ── reads (aiofiles, IO-costly) ──
    async def acommits(self) -> list[CommitRef]:
        self._commits_cache = _parse_commits(await _aread_jsonl(self._commits_path()))
        return self._commits_cache

    async def anotes(self) -> dict[str, Note]:
        self._notes_cache = _parse_notes(await _aread_jsonl(self._notes_path()))
        return self._notes_cache

    # ── writes ──
    def commit(
            self,
            *,
            message: str = "",
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            recipients: list[BranchAddr] | None = None,
    ) -> CommitRef:
        self._memento._require_writable()
        confluences, rejected_confluences = self._absorb_confluences()
        children, rejected_children = self._absorb_children()
        seq = len(self.commits()) + 1
        ref = CommitRef(
            id=f"{self.index}-{seq}",
            seq=seq,
            metatype=metatype,
            metadata=metadata or {},
            confluences=confluences,
            children=children,
            rejected=[*rejected_confluences, *rejected_children],
        )
        _append_jsonl(self._commits_path(), [ref.model_dump(mode="json")])
        # ``seq`` was derived from the cached list, so it is loaded; keep it in step with disk
        # instead of dropping it (a drop would force the next read to re-parse the whole file).
        if self._commits_cache is not None:
            self._commits_cache.append(ref)
        # The anchor is durable, so the claimed batches now belong to it: drop the files. A
        # crash before this point leaves them behind, and the next commit re-reads and de-dupes.
        for claimed in (self._claimed_path(), self._claimed_children_path()):
            if not claimed.exists():
                continue
            try:
                claimed.unlink()
            except OSError:  # the commit is durable; a leftover file is re-read and de-duped
                logger.warning("could not clear claimed staging file %s", claimed, exc_info=True)
        self._memento._emit("commit", self.address(), coord=f"{self.index}-{ref.seq}")
        if message:
            self.note(ref.id, message, recipients=recipients)
        return ref

    # ── staging: both directions, one shape ──
    @staticmethod
    def _claim(inbox: Path, claimed: Path) -> list[JsonRow]:
        """Take a staging file atomically, and leave it where a crash can still find it.

        ``os.replace`` rather than copy + delete: a same-directory rename has no "two copies"
        and no "no copy" in between. Rows arriving after the claim land in a fresh file and
        belong to the next commit.
        """
        rows: list[JsonRow] = []
        if claimed.exists():  # a previous attempt died before it could absorb or unlink
            rows.extend(_read_jsonl(claimed))
        if inbox.exists():
            os.replace(inbox, claimed)
            rows.extend(_read_jsonl(claimed))
        return rows

    def _quarantine(self, kind: str, raw: str, reason: str) -> None:
        """Keep a row we could not read, instead of dropping it. The commit carries the fact."""
        _append_jsonl(self._dir() / f"{kind}.rejected.jsonl", [{
            "raw": raw[:4000],
            "reason": reason,
            "at": datetime.now(timezone.utc).isoformat(),
        }])

    @staticmethod
    def _parse_staged(row: JsonRow, model: type) -> tuple[Any, str]:
        """Parse one staged row. Returns (item, "") on success, (None, reason) on failure."""
        if isinstance(row, str):
            return None, f"unreadable row: {row[:60]!r}"
        try:
            return model(**row), ""
        except Exception as error:  # noqa: BLE001 — a bad row must never wedge the branch
            return None, f"invalid row: {type(error).__name__}: {error}"[:200]

    def _absorb_confluences(self) -> tuple[list[Confluence], list[str]]:
        """Absorb the claimed inbox, de-duplicating on the source coordinate.

        A row that cannot be read is quarantined and reported on the commit — the branch keeps
        moving, and nothing is silently dropped.
        """
        incoming = self._claim(self._inbox_path(), self._claimed_path())
        if not incoming:
            return [], []
        taken: set[tuple[str, int]] = set()
        commits = self.commits()
        if commits:  # crash after append, before unlink: the last anchor already holds them
            for received in commits[-1].confluences:
                taken.add((received.branch.branch_id, received.commit_seq))
        absorbed: list[Confluence] = []
        rejected: list[str] = []
        for row in incoming:
            item, reason = self._parse_staged(row, Confluence)
            if item is None:
                self._quarantine("confluences", row if isinstance(row, str) else json.dumps(row), reason)
                rejected.append(reason)
                continue
            key = (item.branch.branch_id, item.commit_seq)
            if key in taken:
                continue
            taken.add(key)
            absorbed.append(item)
        return absorbed, rejected

    def _absorb_children(self) -> tuple[list[Child], list[str]]:
        """The outgoing mirror: branches created since the last commit, de-duplicated by identity."""
        incoming = self._claim(self._children_inbox_path(), self._claimed_children_path())
        if not incoming:
            return [], []
        taken: set[str] = set()
        commits = self.commits()
        if commits:
            taken.update(c.branch.branch_id for c in commits[-1].children)
        absorbed: list[Child] = []
        rejected: list[str] = []
        for row in incoming:
            item, reason = self._parse_staged(row, Child)
            if item is None:
                self._quarantine("children", row if isinstance(row, str) else json.dumps(row), reason)
                rejected.append(reason)
                continue
            if item.branch.branch_id in taken:
                continue
            taken.add(item.branch.branch_id)
            absorbed.append(item)
        return absorbed, rejected

    def _read_staged_view(self, path: Path, model: type, kind: str) -> list[Any]:
        """Read a staging file for observation: unreadable rows are skipped and logged.

        Quarantine happens at commit time; a read only reports what is readable.
        """
        items: list[Any] = []
        for row in _read_jsonl(path):
            item, reason = self._parse_staged(row, model)
            if item is None:
                logger.warning("skipping %s row on branch %r: %s", kind, self._name, reason)
                continue
            items.append(item)
        return items

    def confluences(self) -> list[Confluence]:
        """The inbox: what arrived and has not been absorbed into a commit yet."""
        return self._read_staged_view(self._inbox_path(), Confluence, "confluences")

    async def aconfluences(self) -> list[Confluence]:
        """IO-costly: re-read the inbox from disk."""
        items: list[Confluence] = []
        for row in await _aread_jsonl(self._inbox_path()):
            item, reason = self._parse_staged(row, Confluence)
            if item is None:
                logger.warning("skipping confluences row on branch %r: %s", self._name, reason)
                continue
            items.append(item)
        return items

    def confluence(self, confluence: Confluence) -> None:
        """Deliver one reference into this branch's inbox — the only cross-branch write."""
        self._memento._require_writable()
        key = (confluence.branch.branch_id, confluence.commit_seq)
        if any((c.branch.branch_id, c.commit_seq) == key for c in self.confluences()):
            return  # already waiting in the inbox
        if any(
            (r.branch.branch_id, r.commit_seq) == key
            for commit in self.commits() for r in commit.confluences
        ):
            return  # already absorbed by an earlier commit
        _append_jsonl(self._inbox_path(), [confluence.model_dump(mode="json")])
        self._memento._emit("confluence", self.address(), coord=confluence.coord)

    def pending_children(self) -> list[Child]:
        """Branches created from this one that the next commit has not absorbed yet."""
        return self._read_staged_view(self._children_inbox_path(), Child, "children")

    async def apending_children(self) -> list[Child]:
        """IO-costly: re-read the pending children from disk."""
        items: list[Child] = []
        for row in await _aread_jsonl(self._children_inbox_path()):
            item, reason = self._parse_staged(row, Child)
            if item is None:
                logger.warning("skipping children row on branch %r: %s", self._name, reason)
                continue
            items.append(item)
        return items

    def add_child(self, child: Child) -> None:
        """Record a branch created from this one — written by the parent, absorbed at commit."""
        self._memento._require_writable()
        key = child.branch.branch_id
        if any(c.branch.branch_id == key for c in self.pending_children()):
            return
        _append_jsonl(self._children_inbox_path(), [child.model_dump(mode="json")])

    def note(
            self,
            commit_id: str,
            message: str,
            error: str = "",
            *,
            recipients: list[BranchAddr] | None = None,
    ) -> Note:
        self._memento._require_writable()
        # ``recipients`` is the one field that is not last-wins: a rewrite must not re-address
        # a message a summarizer merely restated.
        previous = self.notes().get(commit_id)
        if recipients is None:
            recipients = previous.recipients if previous is not None else []
        note = Note(commit_id=commit_id, message=message, error=error, recipients=list(recipients))
        _append_jsonl(self._notes_path(), [note.model_dump(mode="json")])
        # ``notes()`` above loaded the map; update that one entry instead of dropping the map.
        self._notes_cache[commit_id] = note
        # Delivery happens once, on the first note: the address is part of the message, and a
        # rewrite is only a restatement.
        if previous is None and recipients:
            self._deliver(note)
        return note

    def _deliver(self, note: Note) -> None:
        """Write one ``Confluence`` into every recipient's inbox.

        A failure raises: the note is already durable, and the caller can retry — the receiver
        de-duplicates on the source coordinate, so a retry is free. Nothing records a delivery
        receipt: the trajectory holds the declaration only.
        """
        ref = next((c for c in self.commits() if c.id == note.commit_id), None)
        if ref is None:
            raise KeyError(f"cannot deliver note: no commit {note.commit_id} in branch '{self._name}'")
        title = note.message.split("\n", 1)[0]
        source = self.address()
        for recipient in note.recipients:
            target = self._resolve(recipient)
            target.confluence(Confluence(branch=source, commit_seq=ref.seq, title=title))

    def _resolve(self, address: BranchAddr) -> "FsBranch":
        """Find a branch from an address — by position first, by name as a fallback.

        Position is the stable half: the branch log is append-only, so an index survives archive.
        The name is only a fallback, and the id is checked whenever it is present — a reused
        name must never silently point at a different branch.
        """
        target: FsBranch | None = None
        if address.branch_index > 0:
            candidate = self._memento.get_branch_by_index(address.branch_index)
            if candidate is not None and (
                not address.branch_id or candidate.ref.branch_id == address.branch_id
            ):
                target = candidate
        if target is None and address.branch_name:
            candidate = self._memento.get_branch(address.branch_name)
            if candidate is not None and (
                not address.branch_id or candidate.ref.branch_id == address.branch_id
            ):
                target = candidate
        if target is None:
            raise NameError(
                f"confluence target not resolvable: name='{address.branch_name}' "
                f"index={address.branch_index} id='{address.branch_id}'"
            )
        return target

    def fork(self, name: str, description: str = "", *, commit_id: str = "") -> "Branch":
        self._memento._require_writable()
        # A closed line is frozen: forking it would write a child row into a trajectory that
        # already left the active set, and leave the child pointing at a parent nobody can see.
        # ``archived=False`` is the active-set question — with the read default the archived
        # line would resolve by name and this check would never fire.
        active = self._memento.get_branch(self._name, archived=False)
        if active is None or active.ref.branch_id != self._branch_id:
            raise RuntimeError(f"cannot fork from branch '{self._name}': it left the active set")
        commits = self.commits()
        if commit_id:
            # A fork point must be a position *on this branch*: an id from another line would
            # record a fork_from that splices the wrong history into the child's read.
            if not any(ref.id == commit_id for ref in commits):
                raise ValueError(f"commit '{commit_id}' is not on branch '{self._name}'")
            tip = commit_id
        else:
            tip = commits[-1].id if commits else ""
        fork_from = ForkRef(branch_id=self._branch_id, commit_id=tip)
        branch = self._memento._create_branch(
            name, description, metatype="", metadata=None, fork_from=fork_from
        )
        # Two sides of one relation, each written by its own owner: the child records where it
        # came from (its meta), the parent records that it exists (this row). Nobody writes into
        # the other's trajectory, and the parent's record only becomes history at its next commit.
        self.add_child(Child(branch=branch.address()))
        self._memento._emit("child", self.address())
        return branch

    async def acommit(
            self,
            *,
            message: str = "",
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            recipients: list[BranchAddr] | None = None,
    ) -> CommitRef:
        """The async write, taken under the branch's coroutine lock.

        The lock covers the whole read-modify-write: deriving ``seq`` from the current tip,
        appending the anchor, and seeding the note. Two coroutines may await this together;
        each commit gets its own seq, and a caller never schedules writers itself.
        """
        self._memento._require_writable()
        async with self._memento._write_lock_for(self._branch_id):
            return self.commit(
                message=message, metatype=metatype, metadata=metadata, recipients=recipients
            )

    async def anote(
            self,
            commit_id: str,
            message: str,
            error: str = "",
            *,
            recipients: list[BranchAddr] | None = None,
    ) -> Note:
        # No write permission: a note is one appended line, and a duplicated decision is
        # idempotent downstream. Taking the branch lock here would only make a delivery
        # queue behind an unrelated commit.
        return self.note(commit_id, message, error, recipients=recipients)

    async def afork(self, name: str, description: str = "", *, commit_id: str = "") -> "Branch":
        """Locked fork: the same branch-local lock as ``acommit``, held across the multi-file
        creation (directory + meta + ref + the parent's child row)."""
        self._memento._require_writable()
        async with self._memento._write_lock_for(self._branch_id):
            return self.fork(name, description, commit_id=commit_id)

    def ensure_memento(self, seq: int) -> Path:
        self._memento._require_writable()
        commits = self.commits()
        if seq < 1 or seq > len(commits):
            raise KeyError(f"branch '{self._name}' has no commit at seq {seq}")
        # The node address needs the anchor only — opening a node must not pull the note map.
        view = CommitView(branch_index=self.index, ref=commits[seq - 1])
        path = view.memento_path(self._memento.root)
        if not path.exists():  # never overwrite an existing file — that content is the writer's
            _write_text(path, _MEMENTO_TEMPLATE.format(coord=view.coord, created=view.created.isoformat()))
        if self._memento._node_paths is not None:
            self._memento._node_paths.add(path)  # a loaded set stays in step with this writer
        if self._memento._node_seqs is not None:
            self._memento._node_seqs.setdefault(self.index, set()).add(seq)
        return path

    # ── read-side projection ──
    def _commit_view(self, commit: CommitRef, notes: dict[str, Note], branch_index: int) -> CommitView:
        return CommitView(branch_index=branch_index, ref=commit, note=notes.get(commit.id))

    def _node_index(self) -> set[Path]:
        """The owner's node set — one walk, shared by every branch view."""
        return self._memento._node_index()

    def _probe_memento(self, view: CommitView, nodes: set[Path] | None = None) -> CommitView:
        """Fill the node field: one stat for a single read, one collected set for a whole view."""
        path = view.memento_path(self._memento.root)
        if nodes is None:
            view.memento = path if path.is_file() else None
        else:
            view.memento = path if path in nodes else None
        return view

    def view(self, *, n: int = 10, until: int | None = None, titles: int = 8) -> BranchView:
        return self._build_view(self.commits(), self.notes(), n, until, titles)

    async def aview(self, *, n: int = 10, until: int | None = None, titles: int = 8) -> BranchView:
        commits = await self.acommits()
        notes = await self.anotes()
        return self._build_view(commits, notes, n, until, titles)

    def _fork_of(self, meta: BranchMeta) -> tuple["BranchView | None", str]:
        """The parent as a pointer, plus the coordinate on it where this branch left.

        ``parent.view(n=n)`` used to rebuild the whole parent — recursively, one level per
        fork — and no renderer ever read it. What a reader needs is who the parent is, how
        big it is, and where the split happened; the content is one coordinate away.
        """
        fork = meta.fork_from
        if fork is None:
            return None, ""
        parent = self._memento._branch_by_id(fork.branch_id)
        if parent is None:
            return None, ""
        parent_meta = parent.meta()
        commits = parent.commits()
        seq = next((c.seq for c in commits if c.id == fork.commit_id), 0)
        pointer = BranchView(
            name=parent_meta.name,
            description=parent_meta.description,
            branch_id=parent_meta.branch_id,
            index=parent_meta.index,
            created=parent_meta.created,
            commit_id="",
            previous=None,
            history=None,
            latest=[],
            commits_total=len(commits),
        )
        return pointer, (f"{parent_meta.index}-{seq}" if seq else "")

    @staticmethod
    def _collapsed_refs(commits: list[CommitRef], notes: dict[str, Note]) -> list[CommitRef]:
        """Drop every broken commit that follows another broken one — on refs, not objects.

        The fold has to run over the whole line to keep the window boundary identical to the
        materialized view; it costs one note lookup per commit and builds nothing.
        """
        collapsed: list[CommitRef] = []
        previous_broken = False
        for ref in commits:
            note = notes.get(ref.id)
            broken = bool(note.error) if note is not None else False
            if broken and previous_broken:
                continue
            collapsed.append(ref)
            previous_broken = broken
        return collapsed

    def _build_view(
            self,
            commits: list[CommitRef],
            notes: dict[str, Note],
            n: int,
            until: int | None = None,
            titles: int = 8,
    ) -> BranchView:
        """Project the branch, optionally **as it stood before ``until``**.

        ``until`` is the compact cut: the commit at ``until`` keeps its raw span in the
        surface, so a snapshot rendered during compaction must stop just before it. Without
        this, the re-rendered memory would summarise a span that is still verbatim above it —
        and the summary and the span would disagree the moment the note is written late.

        Cost is O(window + titles): the folded past is carried as facts (counts, range, the
        few nearest titles), never as one object per commit. The rendered face is unchanged.
        """
        meta = self.meta()
        if until is not None:
            commits = [c for c in commits if c.seq < until]
        collapsed = self._collapsed_refs(commits, notes)
        latest_refs = collapsed[-n:] if n > 0 else []
        history_refs = collapsed[:-n] if n > 0 else collapsed
        # Counts are over raw commits, not collapsed entries: ``count`` next to a first/last
        # range means "this many commits", and broken ones are still commits.
        boundary = latest_refs[0].seq if latest_refs else (commits[-1].seq + 1 if commits else 1)
        history_raw = [c for c in commits if c.seq < boundary]
        history_errors = sum(
            1 for c in history_raw
            if (note := notes.get(c.id)) is not None and bool(note.error)
        )
        nodes = self._node_index()
        latest = [
            self._probe_memento(self._commit_view(c, notes, meta.index), nodes)
            for c in latest_refs
        ]
        title_views = [
            self._probe_memento(self._commit_view(c, notes, meta.index), nodes)
            for c in (history_refs[-titles:] if titles > 0 else [])
        ]
        node_seqs = self._memento._node_seqs_for(meta.index)
        history_nodes = sum(1 for c in history_refs if c.seq in node_seqs)
        history: BranchHistory | None = None
        if history_refs:
            history = BranchHistory(
                total=len(history_raw),
                errors=history_errors,
                first=f"{meta.index}-{history_refs[0].seq}",
                last=f"{meta.index}-{history_refs[-1].seq}",
                since=history_refs[0].created,
                until=history_refs[-1].created,
                titles=title_views,
                nodes=history_nodes,
            )
        previous, fork_coord = self._fork_of(meta)
        tip = commits[-1].id if commits else ""
        return BranchView(
            name=self._name,
            description=self._description,
            branch_id=self._branch_id,
            index=meta.index,
            created=self._created,
            commit_id=tip,
            previous=previous,
            fork_coord=fork_coord,
            history=history,
            latest=latest,
            commits_total=len(commits),
        )

    def get_commit(self, seq: int) -> CommitView | None:
        if seq < 1:
            return None
        commits = self.commits()
        if seq > len(commits):
            return None
        return self._probe_memento(self._commit_view(commits[seq - 1], self.notes(), self.index))

    async def aget_commit(self, seq: int) -> CommitView | None:
        if seq < 1:
            return None
        commits = await self.acommits()
        if seq > len(commits):
            return None
        notes = await self.anotes()
        return self._probe_memento(self._commit_view(commits[seq - 1], notes, self.index))

    # ── queries ──
    def query_commits(
            self,
            *,
            from_date: datetime | None = None,
            until_date: datetime | None = None,
    ) -> list[CommitRef]:
        result = self.commits()
        if from_date is not None:
            lo = _ensure_aware(from_date)
            result = [c for c in result if c.created >= lo]
        if until_date is not None:
            hi = _ensure_aware(until_date)
            result = [c for c in result if c.created <= hi]
        return result

    async def aquery_commits(
            self,
            *,
            from_date: datetime | None = None,
            until_date: datetime | None = None,
    ) -> list[CommitRef]:
        result = await self.acommits()
        if from_date is not None:
            lo = _ensure_aware(from_date)
            result = [c for c in result if c.created >= lo]
        if until_date is not None:
            hi = _ensure_aware(until_date)
            result = [c for c in result if c.created <= hi]
        return result

    # ── write gating (owner mode) ──
    async def __aenter__(self) -> "FsBranch":
        self._memento._require_writable()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


# ── FsMemento ──────────────────────────────────────────────────────────────────


def _safe_branch_name(name: str) -> bool:
    """A branch name becomes a file stem under the owner root — keep it path-safe."""
    if not name or name in (".", ".."):
        return False
    if name.startswith("."):
        return False
    return "/" not in name and "\\" not in name and "\x00" not in name


class FsMemento(Memento):
    """The owner-level filesystem memento. ``root`` is the owner directory.

    ``writable`` is the owner's mode for this process, not a per-write flag: writable takes
    ``<root>/.lock`` once and keeps it; read-only refuses every write. The host guarantees
    one writable process per root — memento does not arbitrate.
    """

    def __init__(self, root: Path, *, owner: str = "", writable: bool = False):
        self._root = Path(root)
        # An owner is one directory, so its name defaults to that directory's last segment.
        # Openers that nest owners under a home pass the name explicitly.
        self._owner = owner or self._root.name
        self._hooks: list[Callable[[BranchEvent], None]] = []
        self._branch_rows_cache: list[dict[str, Any]] | None = None
        # One live branch instance per branch_id: caches live there, and a caller that holds a
        # branch keeps its caches warm. Weak, so an unused branch (and its caches) is collected
        # instead of pinning every branch the process ever read.
        self._branches: "weakref.WeakValueDictionary[str, FsBranch]" = weakref.WeakValueDictionary()
        # One coroutine lock per branch_id: the async write pair (acommit / afork) derives the
        # next slot from what it reads, so two concurrent writers must not see the same tip.
        # Kept on the owner, not the branch object, so every FsBranch instance standing for the
        # same line shares one lock.
        self._write_locks: dict[str, asyncio.Lock] = {}
        # The node space is a convention, not a managed index: one walk builds this set, and
        # writers add their own path. A view probes the set instead of walking per render.
        self._node_paths: set[Path] | None = None
        # The same set keyed by (branch index -> commit seqs): counting nodes in a folded
        # history must not build one Path per commit.
        self._node_seqs: dict[int, set[int]] | None = None
        self._writable = False
        self._gate: FileLocker | None = None
        if writable:
            self.open_for_write()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def writable(self) -> bool:
        """Whether this process holds the owner gate (i.e. writes are allowed)."""
        return self._writable

    def open_for_write(self) -> None:
        """Take the owner gate once, for the life of this instance.

        The gate is this process's write permission, not a per-write lock: whoever holds it
        is the owner's only writer. A second process cannot take it, so it stays read-only
        (or refuses to start — that is the host's call, not memento's).
        """
        if self._writable:
            return
        gate = FileLocker(self._root / ".lock")
        if not gate.acquire():  # fast fail; one writable process per owner root
            raise BlockingIOError(
                f"memento owner {self._root} is already open for writing in another process"
            )
        self._gate = gate
        self._writable = True

    def _require_writable(self) -> None:
        if not self._writable:
            raise MementoReadonlyError(
                f"memento owner {self._root} is read-only; open it with writable=True to write"
            )

    def _write_lock_for(self, branch_id: str) -> asyncio.Lock:
        """The branch-local coroutine lock guarding its read-modify-write writes.

        ``acommit`` derives the next seq from the current tip and ``afork`` appends the
        parent's child row, so two callers running at once must not both act on the same
        pre-write state. One lock per branch id is the in-process half of the one-writer
        promise; the owner gate (``.lock``) is the cross-process half, and the two do not
        overlap.
        """
        lock = self._write_locks.get(branch_id)
        if lock is None:
            lock = asyncio.Lock()
            self._write_locks[branch_id] = lock
        return lock

    def close(self) -> None:
        gate = self._gate
        self._gate = None
        self._writable = False
        if gate is not None:
            gate.release()

    def _branches_jsonl(self) -> Path:
        return self._root / "branches.jsonl"

    def _ref_path(self, name: str) -> Path:
        # The contract only states uniqueness, so safety is enforced here instead of trusted
        # from callers: a name with a separator would read — or unlink — outside the owner.
        if not _safe_branch_name(name):
            raise ValueError(f"branch name '{name}' is not a safe file stem")
        return self._root / f"{name}.ref.json"

    def _branch_dir(self, branch_id: str) -> Path:
        return self._root / "branches" / branch_id

    def _node_index(self) -> set[Path]:
        """Every node index file, collected once and kept in step by ``ensure_memento``.

        The node space is an unmanaged asset area, so this is the only walk: a view probes the
        set, and a writer inside this process adds its own path. A node created by another
        process is picked up on the next open (read-only owners are short-lived).
        """
        if self._node_paths is None:
            root = self._root / "commits"
            paths = set(root.rglob(COMMIT_MEMENTO_FILE)) if root.is_dir() else set()
            self._node_paths = paths
            seqs: dict[int, set[int]] = {}
            for path in paths:
                name = path.parent.name  # cmt_{branch_index}-{seq}
                if not name.startswith("cmt_"):
                    continue
                try:
                    index_text, seq_text = name[4:].split("-", 1)
                    seqs.setdefault(int(index_text), set()).add(int(seq_text))
                except ValueError:
                    continue
            self._node_seqs = seqs
        return self._node_paths

    def _node_seqs_for(self, branch_index: int) -> set[int]:
        """Which commit seqs of one branch own a node — a set lookup, not a path build."""
        self._node_index()
        assert self._node_seqs is not None
        return self._node_seqs.get(branch_index, set())

    def create_branch(
            self,
            name: str,
            description: str = "",
            *,
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
    ) -> Branch:
        self._require_writable()
        return self._create_branch(name, description, metatype=metatype, metadata=metadata, fork_from=None)

    def _create_branch(
            self,
            name: str,
            description: str,
            *,
            metatype: str,
            metadata: dict[str, Any] | None,
            fork_from: ForkRef | None,
    ) -> FsBranch:
        """public-internal: the single creation path shared by create_branch and Branch.fork."""
        self._require_writable()
        # One gate for every creation path: a duplicate name would overwrite the live pointer
        # and append a second branch log row, silently re-pointing a branch that is still in use.
        if self._ref_path(name).exists():
            raise NameError(f"branch '{name}' already exists")
        index = len(_read_jsonl(self._branches_jsonl())) + 1
        # The id is the log position: the log is append-only, so a position never repeats.
        branch_id = f"b{index}"
        created = _now_utc()
        meta = BranchMeta(
            branch_id=branch_id,
            index=index,
            name=name,
            description=description,
            metatype=metatype,
            metadata=metadata or {},
            fork_from=fork_from,
            created=created,
        )
        ref = BranchRef(
            name=name,
            description=description,
            branch_id=branch_id,
            parent_id=fork_from.branch_id if fork_from else "",
            created=created,
        )

        self._branch_dir(branch_id).mkdir(parents=True, exist_ok=True)
        _write_json(self._branch_dir(branch_id) / "meta.json", meta.model_dump(mode="json"))
        _write_json(self._ref_path(name), ref.model_dump(mode="json"))
        _append_jsonl(self._branches_jsonl(), [ref.model_dump(mode="json")])
        self._branch_rows_cache = None
        branch = FsBranch(self, branch_id, name, description, created, index=index,
                          parent_id=fork_from.branch_id if fork_from else "")
        branch._meta_cache = meta
        self._branches[branch_id] = branch
        # Every creation path (fork, CLI, hive, boot) goes through here, so a subscriber that
        # materializes something per branch never misses one. Announced after the writes are
        # durable, at the new branch's own address — the parent hears ``child`` separately.
        self._emit("created", branch.address())
        return branch

    def _branch_by_id(self, branch_id: str) -> FsBranch | None:
        existing = self._branches.get(branch_id)
        if existing is not None:
            return existing
        data = _read_json(self._branch_dir(branch_id) / "meta.json")
        if data is None:
            return None
        meta = BranchMeta(**data)
        branch = FsBranch(self, meta.branch_id, meta.name, meta.description, meta.created,
                          index=meta.index,
                          parent_id=meta.fork_from.branch_id if meta.fork_from else "")
        branch._meta_cache = meta
        self._branches[branch_id] = branch
        return branch

    def get_branch(self, name: str, *, archived: bool = True) -> Branch | None:
        data = _read_json(self._ref_path(name))
        if data is None:
            # Archive removes the name pointer, not the line. A reader asking for that name
            # still gets the last row carrying it — otherwise "archived" means "unreadable",
            # which the contract explicitly denies.
            return self._archived_branch(name) if archived else None
        ref = BranchRef(**data)
        existing = self._branches.get(ref.branch_id)
        if existing is not None:
            return existing
        branch = FsBranch(self, ref.branch_id, ref.name, ref.description, ref.created,
                          parent_id=ref.parent_id)
        self._branches[ref.branch_id] = branch
        return branch

    def _archived_branch(self, name: str) -> "Branch | None":
        """The latest archived line that carried ``name`` — read-only by convention.

        Only rows whose pointer is gone count: a row with a live pointer is the active line,
        and that is what ``get_branch`` returns first. Name reuse therefore resolves to the
        active line; the archived one stays reachable by index in the branch log.
        """
        for position, row in enumerate(self._branch_rows(), start=1):
            if (row.get("name") or "") != name:
                continue
            try:
                ref = BranchRef(**row)
            except Exception:  # noqa: BLE001 — a corrupt row is not a branch to read
                continue
            if not ref.branch_id:
                continue
            branch = self._branches.get(ref.branch_id)
            if branch is not None:
                return branch
            branch = FsBranch(
                self, ref.branch_id, ref.name, ref.description, ref.created,
                index=position, parent_id=ref.parent_id,
            )
            self._branches[ref.branch_id] = branch
            return branch
        return None

    def list_branches(self) -> list[BranchRef]:
        return [ref for _, ref in self.list_branch_entries()]

    def list_branch_entries(self) -> list[tuple[int, BranchRef]]:
        """Active branches with their branch log ordinal — owner data only.

        The branch log supplies the ordinal (its row position, which survives archive and name
        reuse); a branch whose ref pointer is gone is archived and therefore absent. Nothing
        here reads a branch's commits or notes.
        """
        index_by_name: dict[str, int] = {}
        for position, row in enumerate(self._branch_rows(), start=1):
            name = row.get("name") or ""
            if name:
                index_by_name[name] = position
        entries: list[tuple[int, BranchRef]] = []
        for path in sorted(self._root.glob("*.ref.json")):
            data = _read_json(path)
            if data is None:
                continue
            try:
                ref = BranchRef(**data)
            except Exception:  # noqa: BLE001 — a broken pointer is not a branch to list
                logger.warning("skipping invalid branch pointer %s", path, exc_info=True)
                continue
            entries.append((index_by_name.get(ref.name, 0), ref))
        entries.sort(key=lambda item: (item[0], item[1].name))
        return entries

    def list_branch_catalog(
            self,
            *,
            offset: int = 0,
            limit: int | None = None,
    ) -> tuple[int, list[tuple[int, BranchRef, bool]]]:
        """A page of the branch log, archived included — the owner's whole history of lines.

        ``active`` is a storage fact (the name still points at this identity), so one ref glob
        answers it for a whole page. Corrupt rows keep their slot and are skipped here.
        """
        active = {ref.branch_id for ref in self.list_branches()}
        rows = self._branch_rows()
        start = max(0, offset)
        end = len(rows) if limit is None or limit <= 0 else start + limit
        page: list[tuple[int, BranchRef, bool]] = []
        for position, row in enumerate(rows[start:end], start=start + 1):
            try:
                ref = BranchRef(**row)
            except Exception:  # noqa: BLE001 — a corrupt slot has no branch behind it
                continue
            if not ref.name:
                continue
            page.append((position, ref, ref.branch_id in active))
        return len(rows), page

    def get_branch_by_index(self, index: int) -> "FsBranch | None":
        if index < 1:
            return None
        rows = self._branch_rows()
        if index > len(rows):
            return None
        try:
            ref = BranchRef(**rows[index - 1])
        except Exception:  # a corrupt slot has no branch behind it
            return None
        return self._branch_by_id(ref.branch_id)

    def _branch_rows(self) -> list[dict[str, Any]]:
        """``branches.jsonl`` in memory, with positions preserved even if a row is corrupt.

        Index is the first half of every coordinate, so a bad row keeps its slot as a
        placeholder rather than shifting everyone after it.
        """
        if self._branch_rows_cache is None:
            rows: list[dict[str, Any]] = []
            for position, row in enumerate(_read_jsonl(self._branches_jsonl()), start=1):
                if isinstance(row, str):
                    logger.error("corrupt branch log row at position %d", position)
                    rows.append({"branch_id": f"__corrupt_{position}", "name": "", "parent_id": ""})
                    continue
                rows.append(row)
            self._branch_rows_cache = rows
        return self._branch_rows_cache

    def children_of(self, name: str) -> list[BranchAddr]:
        """The parent-child tree, read off branch data — never off a trajectory.

        A branch log row carries ``parent_id`` (written once, at creation), so the tree is a filter
        over one cached list: no meta read, no commit scan. Complete from the moment a child
        exists — including children whose parent never commits again. What it cannot say is
        *when in the trajectory* the child appeared; that is ``CommitRef.children``.
        """
        parent = self.get_branch(name)
        if parent is None:
            raise FileNotFoundError(f"branch '{name}' not found")
        parent_id = parent.ref.branch_id
        return [
            BranchAddr(branch_id=row["branch_id"], branch_name=row["name"], branch_index=index)
            for index, row in enumerate(self._branch_rows(), start=1)
            if (row.get("parent_id") or "") == parent_id
        ]

    def resolve_commit(self, coord: str) -> CommitView | None:
        parts = coord.split("-", 1)
        if len(parts) != 2:
            return None
        try:
            branch_index, seq = int(parts[0]), int(parts[1])
        except ValueError:
            return None
        branch = self.get_branch_by_index(branch_index)
        if branch is None:
            return None
        return branch.get_commit(seq)

    def archive_branch(self, name: str) -> list[BranchAddr]:
        """Archive this branch and its subtree, deepest first. The pointer goes; the data stays."""
        self._require_writable()
        branch = self.get_branch(name)
        if branch is None:
            raise FileNotFoundError(f"branch '{name}' not found")

        children: dict[str, list[BranchAddr]] = {}
        for index, row in enumerate(self._branch_rows(), start=1):
            parent_id = row.get("parent_id") or ""
            if parent_id:
                children.setdefault(parent_id, []).append(
                    BranchAddr(branch_id=row["branch_id"], branch_name=row["name"], branch_index=index)
                )

        order: list[BranchAddr] = []

        def walk(address: BranchAddr) -> None:
            for child in children.get(address.branch_id, []):
                walk(child)
            order.append(address)

        walk(branch.address())

        archived: list[BranchAddr] = []
        for address in order:
            ref = self._ref_path(address.branch_name)
            if not ref.exists():
                # Already archived, e.g. a child archived on its own before its parent. Not a
                # failure and not a silent omission: the return value is "what this call
                # archived", so a branch that was already out of the active set is not in it.
                continue
            ref.unlink()
            archived.append(address)
            self._emit("archived", address)
        self._branch_rows_cache = None
        return archived

    def on_event(self, callback: Callable[[BranchEvent], None]) -> Callable[[], None]:
        self._hooks.append(callback)

        def _off() -> None:
            try:
                self._hooks.remove(callback)
            except ValueError:
                pass

        return _off

    def _emit(self, kind: str, branch: BranchAddr, coord: str = "") -> None:
        """Tell whoever is watching. A failing subscriber never turns a write into a failure."""
        if not self._hooks:
            return
        event = BranchEvent(kind=kind, branch=branch, coord=coord)
        for callback in list(self._hooks):
            try:
                callback(event)
            except Exception:  # noqa: BLE001 — the write already happened
                logger.exception("branch event hook failed: %s", kind)


_OWNERS: "weakref.WeakValueDictionary[str, FsMemento]" = weakref.WeakValueDictionary()
"""One owner instance per resolved root in this process.

The write gate is process-global: two instances on the same root would both try to hold the
same file lock. This registry hands the same instance back while a caller holds it; it is
weak, so an owner nobody uses (and its caches) is collected instead of accumulating.
"""


def _check_owner(owner: str) -> str:
    """An owner names a directory under the memento home, so it may not leave it."""
    path = Path(owner)
    if not owner or path.is_absolute() or any(part in ("..", "") for part in path.parts):
        raise ValueError(f"memento owner must be a relative path beneath the root, got {owner!r}")
    return owner


def new_local_memento(owner_dir: Path, *, owner: str = "", writable: bool = False) -> FsMemento:
    """Open (or reuse) the owner whose directory is ``owner_dir``.

    ``owner`` names it; empty falls back to the directory's last segment. Re-opening the same
    directory under a different name is refused — one directory is one identity.

    ``writable`` is the owner's mode for this process: writable takes the owner gate once and
    keeps it; read-only refuses every write. Opening writable while another process holds the
    gate raises ``BlockingIOError`` — one writable process per root is the host's guarantee.
    """
    key = str(Path(owner_dir).resolve())
    existing = _OWNERS.get(key)
    if existing is not None:
        if owner and existing.owner != owner:
            raise ValueError(
                f"memento owner {key} is already open as {existing.owner!r}, not {owner!r}"
            )
        if writable:
            existing.open_for_write()
        return existing
    opened = FsMemento(owner_dir, owner=owner, writable=writable)
    _OWNERS[key] = opened
    return opened


def owner_dir_for(memento_path: Path, owner: str) -> Path:
    """The directory an owner name resolves to beneath a memento home.

    The name may be nested (``dreamers/journal``) but may never leave the home, lexically or
    after resolving symlinks.
    """
    home = Path(memento_path)
    _check_owner(owner)
    owner_dir = home / owner
    home_resolved = home.resolve()
    resolved = owner_dir.resolve()
    if resolved != home_resolved and home_resolved not in resolved.parents:
        raise ValueError(f"memento owner {owner!r} resolves outside {home}")
    return owner_dir


def new_local_memento_from_root(memento_path: Path, owner: str, *, writable: bool = False) -> FsMemento:
    """Open the owner ``owner`` beneath the memento home ``memento_path``.

    The name and the directory come from one input, so a nested owner (``dreamers/journal``)
    keeps its full name instead of being reduced to its last segment.
    """
    return new_local_memento(owner_dir_for(memento_path, owner), owner=owner, writable=writable)
