"""Memento's minimal filesystem implementation — the Branch / Memento contract in ``abcd.py``.

Storage binds to one local path (the owner root):

    {owner}/
      .lock                                 # the owner write gate, held only inside ``with owner:``
      branches.jsonl                        # branch log, append-only
      {branch_name}.ref.json                # the current pointer (BranchRef)
      branches/{branch_id}/
        meta.json                           # BranchMeta
        commits.jsonl                       # append-only CommitRef, in order (authoritative)
        commit_notes.jsonl                  # bypass Notes (last-wins, droppable, rebuildable)
        confluences.jsonl                   # inbox: references received from other branches
        children.jsonl                      # outbox: branches created from this one
      commits/{YYYY}/{MM}/cmt_{coord}/       # a commit's memento directory (a convention, lazy)
        MEMENTO.md                          # its index file, self-explaining entry

Identity (this implementation's convention — the contract only promises an opaque,
owner-unique string):
- a branch id is ``b{index}``: the position in the append-only branch log, so it never repeats;
- a commit id is its coordinate ``{index}-{seq}``: the seq is frozen when the commit is written.
Both are derived from positions the logs already guarantee, so a separate allocator would only
add a second name for the same object. Branches and commits written before this convention carry
ULIDs; an id is opaque to every reader, so the two forms coexist without migration.

Discipline:
- **Write permission is the write block.** A caller holds the owner's write gate only while
  inside ``with owner:`` or ``async with owner:`` — entering takes ``<root>/.lock``, leaving
  releases it, and every write attempted outside the block raises ``MementoReadonlyError``.
  Exactly one writable process per root is the host's guarantee; memento does not arbitrate
  between processes.
- **The block is not re-entrant.** One owner has exactly one block holder: a nested or second
  entry — another task, another thread, or the same one — raises ``RuntimeError``. Re-entry is
  not a convenience worth having: it is how a second writer appears behind the caller's back.
- **One block holder, one writer, one queue.** Opening the block starts the owner's writer — a
  single thread that applies whatever is put on its queue, in arrival order. Writes, and the
  reads that have to publish a cache, are submitted to it; the caller waits on the future it
  gets back, so a returned write is a durable one. A write whose caller stops waiting is still
  applied: it is already a fact, the caller merely stopped listening.
- **The two language surfaces are adapters, not mechanisms.** The sync method submits and
  blocks on the future; the async method submits and awaits it. Both are the same write, in the
  same order, on the same writer — so a caller that uses both is not mixing two systems.
- A write is an ordered append or an atomic replace. A reader takes nothing, creates nothing,
  and skips a torn trailing line. A read is served from a cache built on first access; a
  published cache object is **never mutated** — a write republishes a new list/dict — so a read
  on the loop and a write on the writer can never observe each other halfway.
- The owner name and the logger are injected by the opener; the two factory functions below are
  the unit-test entry points. The business-lifecycle wiring (a manager over owners) lives
  elsewhere.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import queue
import re
import shutil
import tempfile
import threading
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ghoshell_moss.contracts.workspace import FileLocker
from ghoshell_moss.memento.abcd import (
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
    Note, BranchReader,
    StagedFile,
)
from ghoshell_moss.memento.aio import AioBranch, AioMemento

__all__ = ["FsBranch", 'FsMemento', 'new_local_memento', 'new_local_memento_from_root', 'owner_dir_for']

_MEMENTO_TEMPLATE = """# MEMENTO — {coord}

This directory belongs to commit `{coord}` (created {created}).

Nothing here is managed: memento does not version it, sync it, or clean it up. What
this place holds, and how it is governed, is yours to write down.

Write the index of this place below — what this commit produced, what a reader
should look at first. Staged files append their links here.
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


# ── the writer's unit of work ──────────────────────────────────────────────────
#
# One owner has one writer: a plain thread with a blocking queue. It is the only thing that
# touches the owner's files. A caller puts a callable on the queue and waits on the future it
# comes back with, so "the call returned" and "the effect is durable" are the same instant.


class _Work:
    """One callable, the name it is logged under, and the caller's future."""

    __slots__ = ("name", "fn", "future")

    def __init__(self, name: str, fn: Callable[[], Any], future: concurrent.futures.Future) -> None:
        self.name = name
        self.fn = fn
        self.future = future


class _Writer:
    """The owner's single writer thread — started with the write block, stopped with it."""

    def __init__(self, owner: str, logger: logging.Logger) -> None:
        self._owner = owner
        self._logger = logger
        self._queue: "queue.Queue[_Work | None]" = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name=f"memento-writer[{owner}]", daemon=True,
        )
        self._ident: int | None = None
        # Closing the queue and putting the stop sentinel are one step, so nothing can be
        # enqueued behind the sentinel and wait for a thread that will never look again.
        self._lock = threading.Lock()
        self._closed = False

    @property
    def ident(self) -> int | None:
        """The thread that applies writes — None until it starts running."""
        return self._ident

    def start(self) -> None:
        self._thread.start()

    def submit(self, name: str, fn: Callable[[], Any]) -> concurrent.futures.Future:
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    f"memento writer of {self._owner!r} was closed; this call has no writer"
                )
            future: concurrent.futures.Future = concurrent.futures.Future()
            self._queue.put(_Work(name, fn, future))
            return future

    def run_here(self, fn: Callable[[], Any]) -> concurrent.futures.Future:
        """A call issued from the writer itself — a write inside a write — runs in place."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        try:
            future.set_result(fn())
        except BaseException as error:  # noqa: BLE001 — the caller reads it off the future
            future.set_exception(error)
        return future

    def stop(self) -> None:
        """Apply everything already queued, then end the thread."""
        with self._lock:
            self._closed = True
            self._queue.put(None)
        if self._thread is not threading.current_thread() and self._thread.is_alive():
            self._thread.join()

    def _run(self) -> None:
        self._ident = threading.get_ident()
        while True:
            work = self._queue.get()
            if work is None:
                return
            self._apply(work)
            # Drop the item before blocking on the next one: its callable and result can
            # reference the owner, and holding them would keep the owner (and its gate) alive
            # for as long as the thread waits for work.
            work = None

    def _apply(self, work: _Work) -> None:
        """Run one item and hand its outcome to the caller. Locals die with this frame."""
        try:
            value = work.fn()
        except BaseException as error:  # noqa: BLE001 — one failure is one caller's
            self._logger.exception("memento write %r failed", work.name)
            if not work.future.done():
                work.future.set_exception(error)
        else:
            if not work.future.done():
                work.future.set_result(value)


# ── FsBranch ───────────────────────────────────────────────────────────────────


class FsBranch(AioBranch, Branch):
    """A branch object pointing at one directory — both the sync and async contracts.

    The async twins (``acommit`` / ``anotes`` / …) live on this same object, so a caller
    holding an :class:`AioBranch` and one holding a :class:`Branch` see one branch and its
    one set of caches. A warm cache read stays on the loop; everything else — writes and the
    reads that touch disk — runs on the owner's writer, in submission order.
    """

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
            logger: logging.Logger,
    ):
        self._memento: "FsMemento" = memento
        self._branch_id = branch_id
        self._name = name
        self._description = description
        self._created = created
        self._index = index
        self._parent_id = parent_id
        self._meta_cache: BranchMeta | None = None
        self._commits_cache: list[CommitRef] | None = None
        self._notes_cache: dict[str, Note] | None = None
        self._logger = logger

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

    def _staging_dir(self) -> Path:
        return self._dir() / "staging"

    def _staging_index_path(self) -> Path:
        return self._staging_dir() / "index.jsonl"

    def _claimed_staging_path(self) -> Path:
        return self._dir() / ".staging.jsonl"

    # ── construction-time facts ──
    @property
    def ref(self) -> BranchRef:
        return BranchRef(name=self._name, description=self._description, branch_id=self._branch_id,
                         parent_id=self._parent_id, created=self._created)

    def address(self) -> BranchAddr:
        """Who this branch is, in the shape a record stores — the input to every event."""
        return BranchAddr(
            branch_id=self._branch_id, branch_name=self._name, branch_index=self.index,
            owner=self.owner,
        )

    @property
    def path(self) -> Path:
        return self._dir()

    def meta(self) -> BranchMeta:
        if self._meta_cache is None:
            self._meta_cache = self._memento._serialized("meta", self._read_meta)
        return self._meta_cache

    def _read_meta(self) -> BranchMeta:
        data = _read_json(self._meta_path())
        if data is None:
            raise FileNotFoundError(f"branch meta missing: {self._meta_path()}")
        return BranchMeta(**data)

    @property
    def index(self) -> int:
        if self._index is None:  # one meta read per branch object, then memory
            self._index = self.meta().index
        return self._index

    @property
    def owner(self) -> str:
        return self._memento.owner

    # ── reads (cached fast path) ──

    def _parse_commits(self, rows: list[JsonRow]) -> list[CommitRef]:
        """The authoritative timeline, with positions preserved as the coordinates depend on them.

        A row that cannot be read becomes a **corrupt placeholder** at its own position: the
        coordinate space stays intact, ``len(commits) + 1`` still yields the next seq, and the loss
        is visible on the anchor instead of being buried in a log.
        """
        refs: list[CommitRef] = []
        for position, row in enumerate(rows, start=1):
            if isinstance(row, str):
                self._logger.error("corrupt commit row at %s:%d", "commits.jsonl", position)
                refs.append(CommitRef(seq=position, metatype="corrupt",
                                      metadata={"error": f"unreadable row: {row[:120]}"}))
                continue
            try:
                ref = CommitRef(**row)
            except Exception as error:  # noqa: BLE001 — a corrupt row must not wedge the branch
                self._logger.exception("invalid commit row at position %d", position)
                refs.append(CommitRef(seq=position, metatype="corrupt",
                                      metadata={"error": f"invalid row: {type(error).__name__}"}))
                continue
            if ref.seq != position:
                self._logger.error("commit seq mismatch at position %d: row says %d", position, ref.seq)
                refs.append(CommitRef(seq=position, metatype="corrupt",
                                      metadata={"error": f"seq mismatch: row says {ref.seq}"}))
                continue
            refs.append(ref)
        return refs

    def commits(self) -> list[CommitRef]:
        """The branch's anchors in order — the cached list itself; callers treat it read-only."""
        if self._commits_cache is None:
            self._commits_cache = self._memento._serialized("commits", self._read_commits)
        return self._commits_cache

    def _read_commits(self) -> list[CommitRef]:
        return self._parse_commits(_read_jsonl(self._commits_path()))

    def _parse_notes(self, rows: list[JsonRow]) -> dict[str, Note]:
        """Notes are a side channel the contract allows to be lost: an unreadable row is dropped."""
        result: dict[str, Note] = {}
        for row in rows:
            if isinstance(row, str):
                self._logger.warning("dropping unreadable note row: %r", row[:80])
                continue
            try:
                note = Note(**row)
            except Exception:  # noqa: BLE001 — a droppable channel never blocks a read
                self._logger.warning("dropping invalid note row", exc_info=True)
                continue
            result[note.commit_id] = note
        return result

    def notes(self) -> dict[str, Note]:
        """``commit_id -> Note`` — the cached map itself; callers treat it read-only."""
        if self._notes_cache is None:
            self._notes_cache = self._memento._serialized("notes", self._read_notes)
        return self._notes_cache

    def _read_notes(self) -> dict[str, Note]:
        return self._parse_notes(_read_jsonl(self._notes_path()))

    # ── writes ──
    def commit(
            self,
            *,
            message: str = "",
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            recipients: list[BranchAddr] | None = None,
    ) -> CommitRef:
        """Synchronous surface: submit the commit to the owner's writer and wait for it."""
        return self._memento._wait(self._memento._submit("commit", lambda: self._do_commit(
            message=message, metatype=metatype, metadata=metadata, recipients=recipients,
        )))

    def _do_commit(
            self,
            *,
            message: str = "",
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            recipients: list[BranchAddr] | None = None,
    ) -> CommitRef:
        # No lock is taken: ``seq`` derives from the tip, and this body runs on the owner's
        # single writer. Two writers cannot stand here at once, so the read-modify-write is
        # already a critical section.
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
        # ``seq`` was derived from the cached list, so it is loaded; republish instead of
        # mutating — a reader on the loop may be holding the list we published earlier.
        if self._commits_cache is not None:
            self._commits_cache = [*self._commits_cache, ref]
        # The anchor is durable, so the claimed batches now belong to it: drop the files. A
        # crash before this point leaves them behind, and the next commit re-reads and de-dupes.
        for claimed in (self._claimed_path(), self._claimed_children_path()):
            if not claimed.exists():
                continue
            try:
                claimed.unlink()
            except OSError:  # the commit is durable; a leftover file is re-read and de-duped
                self._logger.warning("could not clear claimed staging file %s", claimed, exc_info=True)
        # The anchor is durable before any file moves: a crash here leaves the claimed index
        # for the next commit to retry, never a file in a directory that has no anchor.
        try:
            self._absorb_staged(ref)
        except Exception:  # noqa: BLE001 — the commit must not be undone by a file move
            self._logger.exception(
                "branch %r: staged files were not absorbed; the next commit retries", self._name,
            )
        self._memento.emit("commit", self.address(), coord=f"{self.index}-{ref.seq}")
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
                self._logger.warning("skipping %s row on branch %r: %s", kind, self._name, reason)
                continue
            items.append(item)
        return items

    def confluences(self) -> list[Confluence]:
        """The inbox: what arrived and has not been absorbed into a commit yet."""
        return self._read_staged_view(self._inbox_path(), Confluence, "confluences")

    def confluence(self, confluence: Confluence) -> None:
        """Synchronous surface: submit the reference to the owner's writer and wait for it."""
        self._memento._wait(
            self._memento._submit("confluence", lambda: self._do_confluence(confluence)),
        )

    def _do_confluence(self, confluence: Confluence) -> None:
        """Deliver one reference into this branch's inbox — the only cross-branch write."""
        key = (confluence.branch.branch_id, confluence.commit_seq)
        if any((c.branch.branch_id, c.commit_seq) == key for c in self.confluences()):
            return  # already waiting in the inbox
        if any(
                (r.branch.branch_id, r.commit_seq) == key
                for commit in self.commits() for r in commit.confluences
        ):
            return  # already absorbed by an earlier commit
        _append_jsonl(self._inbox_path(), [confluence.model_dump(mode="json")])
        self._memento.emit("confluence", self.address(), coord=confluence.coord)

    def pending_children(self) -> list[Child]:
        """Branches created from this one that the next commit has not absorbed yet."""
        return self._read_staged_view(self._children_inbox_path(), Child, "children")

    def search(self, pattern: str, *, limit: int = 50) -> list[CommitView]:
        """Regex over notes, newest first. See ``BranchReader.search``."""
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"bad regex: {exc}") from None
        if limit <= 0:
            return []
        notes = self.notes()
        hits: list[CommitView] = []
        for ref in reversed(self.commits()):
            note = notes.get(ref.id)
            if note is None or note.error:
                continue
            if regex.search(note.message):
                hits.append(self._commit_view(ref, notes, self.index))
                if len(hits) >= limit:
                    break
        return hits

    def staged(self) -> list[StagedFile]:
        """Files waiting in ``staging/`` for the next commit to absorb."""
        return self._read_staged_view(self._staging_index_path(), StagedFile, "staging")

    def add_child(self, child: Child) -> None:
        """Synchronous surface: submit the child row to the owner's writer and wait for it."""
        self._memento._wait(self._memento._submit("add_child", lambda: self._do_add_child(child)))

    def _do_add_child(self, child: Child) -> None:
        """Record a branch created from this one — written by the parent, absorbed at commit."""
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
        """Synchronous surface: submit the note to the owner's writer and wait for it."""
        return self._memento._wait(self._memento._submit("note", lambda: self._do_note(
            commit_id, message, error, recipients=recipients,
        )))

    def _do_note(
            self,
            commit_id: str,
            message: str,
            error: str = "",
            *,
            recipients: list[BranchAddr] | None = None,
    ) -> Note:
        # ``recipients`` is the one field that is not last-wins: a rewrite must not re-address
        # a message a summarizer merely restated.
        previous = self.notes().get(commit_id)
        if recipients is None:
            recipients = previous.recipients if previous is not None else []
        note = Note(commit_id=commit_id, message=message, error=error, recipients=list(recipients))
        _append_jsonl(self._notes_path(), [note.model_dump(mode="json")])
        # ``notes()`` above loaded the map; republish a new one with the entry replaced instead
        # of mutating a map a reader on the loop may be holding.
        self._notes_cache = {**self._notes_cache, commit_id: note}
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
        """Synchronous surface: submit the fork to the owner's writer and wait for it."""
        return self._memento._wait(self._memento._submit(
            "fork", lambda: self._do_fork(name, description, commit_id=commit_id),
        ))

    def _do_fork(self, name: str, description: str = "", *, commit_id: str = "") -> "Branch":
        # Serialization comes from the owner's writer, not a lock here — that writer applies
        # the child row and the parent's child record in submission order.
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
        branch = self._memento.create_branch(
            name, description, metatype="", metadata=None, fork_from=fork_from
        )
        # Two sides of one relation, each written by its own owner: the child records where it
        # came from (its meta), the parent records that it exists (this row). Nobody writes into
        # the other's trajectory, and the parent's record only becomes history at its next commit.
        self.add_child(Child(branch=branch.address()))
        self._memento.emit("child", self.address())
        return branch

    # ── the mutable half of meta ──────────────────────────────────────────

    async def adocument(
            self,
            *,
            description: str | None = None,
            status: str | None = None,
    ) -> BranchMeta:
        """Async twin of :meth:`document` — submitted to the owner's writer, in order.

        The same queue ``acommit`` uses, awaited the same way: the loop hands the write over and
        awaits its future. Routing through the sync twin in a worker thread would spend a second
        thread waiting for the first, and the write would still be the writer's.
        """
        return await self._memento._await(self._memento._submit(
            "document", lambda: self._do_document(description, status),
        ))

    def document(
            self,
            *,
            description: str | None = None,
            status: str | None = None,
    ) -> BranchMeta:
        """Rewrite the label and the declared status. Creation facts stay frozen.

        Both files carry a description and they are not the same file: ``meta.json`` is the
        branch's own record, ``{name}.ref.json`` is what the catalog reads. Writing one and not
        the other is how a line ends up listed under a name it no longer claims.
        """
        return self._memento._wait(
            self._memento._submit("document", lambda: self._do_document(description, status)),
        )

    def _do_document(
            self,
            description: str | None,
            status: str | None,
    ) -> BranchMeta:
        meta = self.meta()
        update: dict[str, Any] = {}
        if description is not None:
            update["description"] = description
        if status is not None:
            update["status"] = status
        if not update:
            return meta
        meta = meta.model_copy(update=update)
        _write_json(self._meta_path(), meta.model_dump(mode="json"))
        ref_path = self._memento._ref_path(self._name)
        data = _read_json(ref_path)
        if data is not None:
            try:
                ref = BranchRef(**data)
            except Exception:
                ref = None
            if ref is not None:
                _write_json(
                    ref_path,
                    ref.model_copy(
                        update={"description": meta.description, "status": meta.status},
                    ).model_dump(mode="json"),
                )
        self._meta_cache = meta
        self._description = meta.description
        self._memento._branch_rows_cache = None
        return meta

    def ensure_memento(self, seq: int) -> Path:
        """Synchronous surface: submit the memento creation to the owner's writer and wait."""
        return self._memento._wait(
            self._memento._submit("ensure_memento", lambda: self._do_ensure_memento(seq)),
        )

    def _do_ensure_memento(self, seq: int) -> Path:
        commits = self.commits()
        if seq < 1 or seq > len(commits):
            raise KeyError(f"branch '{self._name}' has no commit at seq {seq}")
        # The memento address needs the anchor only — opening it must not pull the note map.
        view = CommitView(branch_index=self.index, ref=commits[seq - 1])
        path = view.memento_file(self._memento.root)
        if not path.exists():  # never overwrite an existing file — that content is the writer's
            _write_text(path, _MEMENTO_TEMPLATE.format(coord=view.coord, created=view.created.isoformat()))
        return path

    def stage(self, title: str, path: str | Path, *, to: str = "", mv: bool = True) -> StagedFile:
        """Synchronous surface: submit the staged file to the owner's writer and wait."""
        return self._memento._wait(self._memento._submit(
            "stage", lambda: self._do_stage(title, path, to=to, mv=mv),
        ))

    def _do_stage(self, title: str, path: str | Path, *, to: str = "", mv: bool = True) -> StagedFile:
        title = title.strip()
        if not title or "\n" in title:
            raise ValueError("stage needs a one-line title")
        source = Path(path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"stage source is not a file: {source}")
        staging = self._staging_dir()
        if source.resolve().is_relative_to(staging.resolve()):
            raise ValueError("stage source is already inside this branch's staging directory")
        relative = (to or source.name).strip().replace("\\", "/")
        if not relative or relative.startswith("/") or ".." in Path(relative).parts:
            raise ValueError(f"stage destination must stay inside the commit directory: {to!r}")
        staging.mkdir(parents=True, exist_ok=True)
        filename = source.name
        if (staging / filename).exists():
            stem, suffix = source.stem, source.suffix
            counter = 2
            while (staging / f"{stem}-{counter}{suffix}").exists():
                counter += 1
            filename = f"{stem}-{counter}{suffix}"
        target = staging / filename
        if mv:
            shutil.move(str(source), str(target))
        else:
            shutil.copy2(source, target)
        row = StagedFile(title=title, filename=filename, relative_path=relative, mv=mv)
        _append_jsonl(self._staging_index_path(), [row.model_dump(mode="json")])
        return row

    def _absorb_staged(self, ref: CommitRef) -> None:
        """Move the claimed staging rows into this commit's memento, then index each one.

        The link is written only after the file has landed: a link to a missing file would be
        a lie. A row that cannot be absorbed is quarantined and the commit still lands — the
        branch must never need file-level repair to move again.
        """
        rows = self._claim(self._staging_index_path(), self._claimed_staging_path())
        if not rows:
            return
        memento_file = self._do_ensure_memento(ref.seq)
        commit_dir = memento_file.parent
        for row in rows:
            item, reason = self._parse_staged(row, StagedFile)
            if item is None:
                self._quarantine("staging", row if isinstance(row, str) else json.dumps(row), reason)
                continue
            relative = item.relative_path or item.filename
            staged = self._staging_dir() / item.filename
            if not staged.is_file():
                self._quarantine("staging", json.dumps(row), f"staged file is missing: {item.filename}")
                continue
            destination = commit_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, destination)
            with memento_file.open("a", encoding="utf-8") as fh:
                fh.write(f"- [{item.title}]({relative})\n")
        try:
            self._claimed_staging_path().unlink()
        except FileNotFoundError:
            pass
        except OSError:
            self._logger.warning("could not clear claimed staging index", exc_info=True)

    # ── read-side projection ──
    def _commit_view(self, commit: CommitRef, notes: dict[str, Note], branch_index: int) -> CommitView:
        return CommitView(branch_index=branch_index, ref=commit, note=notes.get(commit.id))

    def _probe_memento(self, view: CommitView) -> CommitView:
        """Fill the memento field: one stat — does the commit's MEMENTO.md exist."""
        path = view.memento_file(self._memento.root)
        view.memento = path if path.is_file() else None
        return view

    def view(self, *, n: int = 10, until: int | None = None, titles: int = 8) -> BranchView:
        return self._build_view(self.commits(), self.notes(), n, until, titles)

    def _fork_of(self, meta: BranchMeta) -> tuple["BranchView | None", str]:
        """The parent as a pointer, plus the coordinate on it where this branch left.

        ``parent.view(n=n)`` used to rebuild the whole parent — recursively, one level per
        fork — and no renderer ever read it. What a reader needs is who the parent is, how
        big it is, and where the split happened; the content is one coordinate away.
        """
        fork = meta.fork_from
        if fork is None:
            return None, ""
        parent = self._memento.branch_by_id(fork.branch_id)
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
        latest = [
            self._probe_memento(self._commit_view(c, notes, meta.index))
            for c in latest_refs
        ]
        title_views = [
            self._probe_memento(self._commit_view(c, notes, meta.index))
            for c in (history_refs[-titles:] if titles > 0 else [])
        ]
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

    # ── async twins (AioBranchReader + AioBranch) ────────────────────────────
    #
    # The same operations as the sync surface, waited on instead of blocked on. Both surfaces
    # submit to the one writer, so they are the same write in two syntaxes — there is nothing
    # to reconcile when a caller mixes them.

    async def acommits(self) -> list[CommitRef]:
        if self._commits_cache is None:
            self._commits_cache = await self._memento._aserialized("commits", self.commits)
        return self._commits_cache

    async def anotes(self) -> dict[str, Note]:
        if self._notes_cache is None:
            self._notes_cache = await self._memento._aserialized("notes", self.notes)
        return self._notes_cache

    async def _ameta(self) -> BranchMeta:
        """``meta`` 缓存的 async 短路 — 热时不读 meta.json.

        ``meta()`` 在契约里是 sync fact (无 ``ameta``), 但它的冷读会读 meta.json; 这条私有
        短路让 ``aget_commit`` 的 ``index`` 派生不用在事件循环上冷读阻塞.
        """
        if self._meta_cache is None:
            self._meta_cache = await self._memento._aserialized("meta", self.meta)
        return self._meta_cache

    async def aget_commit(self, seq: int) -> CommitView | None:
        if seq < 1:
            return None
        commits = await self.acommits()
        if seq > len(commits):
            return None
        notes = await self.anotes()
        meta = await self._ameta()
        # The memento observation is one stat per commit: it belongs off the loop, not inline
        # in the task that renders a memory frame.
        return await asyncio.to_thread(
            lambda: self._probe_memento(self._commit_view(commits[seq - 1], notes, meta.index)),
        )

    async def aconfluences(self) -> list[Confluence]:
        return await asyncio.to_thread(self.confluences)

    async def apending_children(self) -> list[Child]:
        return await asyncio.to_thread(self.pending_children)

    async def asearch(self, pattern: str, *, limit: int = 50) -> list[CommitView]:
        await self.acommits()
        await self.anotes()
        return await asyncio.to_thread(self.search, pattern, limit=limit)

    async def astaged(self) -> list[StagedFile]:
        return await asyncio.to_thread(self.staged)

    async def aview(self, *, n: int = 10, until: int | None = None, titles: int = 8) -> BranchView:
        commits = await self.acommits()
        notes = await self.anotes()
        return await asyncio.to_thread(self._build_view, commits, notes, n, until, titles)

    async def aquery_commits(
            self,
            *,
            from_date: datetime | None = None,
            until_date: datetime | None = None,
    ) -> list[CommitRef]:
        # Pure in-memory filtering over the cached list: nothing here touches the disk.
        await self.acommits()
        return self.query_commits(from_date=from_date, until_date=until_date)

    async def acommit(
            self,
            *,
            message: str = "",
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            recipients: list[BranchAddr] | None = None,
    ) -> CommitRef:
        return await self._memento._await(self._memento._submit("commit", lambda: self._do_commit(
            message=message, metatype=metatype, metadata=metadata, recipients=recipients,
        )))

    async def anote(
            self,
            commit_id: str,
            message: str,
            error: str = "",
            *,
            recipients: list[BranchAddr] | None = None,
    ) -> Note:
        return await self._memento._await(self._memento._submit("note", lambda: self._do_note(
            commit_id, message, error, recipients=recipients,
        )))

    async def async_add_child(self, child: Child) -> None:
        await self._memento._await(
            self._memento._submit("add_child", lambda: self._do_add_child(child)),
        )

    async def aconfluence(self, confluence: Confluence) -> None:
        await self._memento._await(
            self._memento._submit("confluence", lambda: self._do_confluence(confluence)),
        )

    async def afork(self, name: str, description: str = "", *, commit_id: str = "") -> "FsBranch":
        return await self._memento._await(self._memento._submit(
            "fork", lambda: self._do_fork(name, description, commit_id=commit_id),
        ))

    async def aensure_memento(self, seq: int) -> Path:
        return await self._memento._await(
            self._memento._submit("ensure_memento", lambda: self._do_ensure_memento(seq)),
        )

    async def astage(
            self,
            title: str,
            path: str | Path,
            *,
            to: str = "",
            mv: bool = True,
    ) -> StagedFile:
        return await self._memento._await(self._memento._submit(
            "stage", lambda: self._do_stage(title, path, to=to, mv=mv),
        ))


# ── FsMemento ──────────────────────────────────────────────────────────────────


def _safe_branch_name(name: str) -> bool:
    """A branch name becomes a file stem under the owner root — keep it path-safe."""
    if not name or name in (".", ".."):
        return False
    if name.startswith("."):
        return False
    return "/" not in name and "\\" not in name and "\x00" not in name


class FsMemento(AioMemento, Memento):
    """The owner-level filesystem memento. ``root`` is the owner directory.

    Two layers, each with one job:

    - **Permission** is the write block: one holder at a time, not re-entrant. Opening the block
      takes the owner's file lock and starts the owner's writer; leaving it lets the writer
      apply what it already holds and releases the lock.
    - **Execution** is that writer: a single thread applying whatever is put on its queue, in
      arrival order. Every write goes through it, and a caller waits on the future it gets back,
      so a returned write is a durable one.

    The two language surfaces are thin adapters over that one writer: a sync method waits, an
    async method awaits. Same write, same order, whichever surface a caller reaches for.
    """

    def __init__(
            self,
            root: Path,
            *,
            owner: str,
            logger: logging.Logger,
    ):
        self._root = Path(root)
        self._owner = owner
        self._logger = logger
        self._hooks: list[Callable[[BranchEvent], None]] = []
        self._branch_rows_cache: list[dict[str, Any]] | None = None
        # One live branch instance per branch_id: caches live there, and a caller that holds a
        # branch keeps its caches warm. Weak, so an unused branch (and its caches) is collected
        # instead of pinning every branch the process ever read.
        self._branches: "weakref.WeakValueDictionary[str, FsBranch]" = weakref.WeakValueDictionary()
        # The write block: one gate, one writer. ``_state_lock`` guards the transition between
        # "no block" and "one block", and the enqueue step that rides on it — never IO.
        self._state_lock = threading.Lock()
        self._gate: FileLocker | None = None
        self._writer: _Writer | None = None
        # A block that is being closed is still a block: the writer is draining, and opening a
        # second one now would put two writers on one owner for the length of the drain.
        self._closing = False

    @property
    def root(self) -> Path:
        return self._root

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def readonly(self) -> bool:
        """True while no write block is held — the owner cannot accept a write.

        Also true while a closing block is still applying what it already accepted: that work
        is on its way, but a new write has nowhere to go.
        """
        return self._writer_or_none() is None

    # ── the write block ──────────────────────────────────────────────────────

    def __enter__(self) -> "FsMemento":
        """Open the write block — take the gate, start the writer."""
        self._open_block()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Let the writer apply what it already holds, then release the block. Idempotent.

        Every shutdown path ends here: normal exit, cancellation, a failed start. A write that
        was accepted before this call is applied before this call returns. A second call while
        the first is still draining is a no-op — it neither releases the gate early nor opens a
        window for a second writer.
        """
        with self._state_lock:
            gate, writer = self._gate, self._writer
            if gate is None and writer is None:
                return
            self._gate = None
            self._writer = None
            self._closing = writer is not None
        if writer is not None:
            try:
                writer.stop()
            finally:
                with self._state_lock:
                    self._closing = False
        if gate is not None:
            gate.release()

    async def __aenter__(self) -> "FsMemento":
        """Open the write block from async code — same gate, same writer."""
        self._open_block()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Stopping the writer joins a thread: one hop per block, never one per write.
        await asyncio.to_thread(self.close)

    def _open_block(self) -> None:
        """Take the gate and start the writer — the one place a block begins."""
        with self._state_lock:
            if self._gate is not None or self._closing:
                raise RuntimeError(
                    f"memento owner {self._owner!r} is already inside its write block; the block "
                    "is not re-entrant — one owner has one writer"
                )
            gate = FileLocker(self._root / ".lock")
            if not gate.acquire():  # fast fail; one writable process per owner root
                raise BlockingIOError(
                    f"memento owner {self._root} is already open for writing in another process"
                )
            writer = _Writer(self._owner, self._logger)
            self._gate = gate
            self._writer = writer
            writer.start()

    # ── the writer ───────────────────────────────────────────────────────────

    def _writer_or_none(self) -> "_Writer | None":
        with self._state_lock:
            return self._writer

    @staticmethod
    def _is_writer(writer: "_Writer") -> bool:
        return writer.ident is not None and writer.ident == threading.get_ident()

    def _submit(self, name: str, fn: Callable[[], Any]) -> concurrent.futures.Future:
        """Put one callable on the owner's writer — the only way into the owner's files.

        No block, no writer: a write offered outside the block raises ``MementoReadonlyError``.
        Called from the writer itself (a write inside a write) the callable runs in place.
        """
        writer = self._writer_or_none()
        if writer is None:
            raise MementoReadonlyError(
                f"memento owner {self._root} is not inside a write block; write under "
                "``with owner:`` or ``async with owner:``"
            )
        if self._is_writer(writer):
            return writer.run_here(fn)
        return writer.submit(name, fn)

    def _serialized(self, name: str, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` where the owner's shared state is mutated, and return the result.

        Reads that publish a cache or resolve a branch object touch the same state the writer
        does, so they ride the writer when there is one. With no block there is no writer in
        this process, so the call simply runs in place.
        """
        writer = self._writer_or_none()
        if writer is None or self._is_writer(writer):
            return fn()
        return writer.submit(name, fn).result()

    async def _aserialized(self, name: str, fn: Callable[[], Any]) -> Any:
        """The async twin of ``_serialized``: same queue, awaited instead of blocked on."""
        writer = self._writer_or_none()
        if writer is None:
            return await asyncio.to_thread(fn)
        return await asyncio.wrap_future(writer.submit(name, fn))

    def _wait(self, future: concurrent.futures.Future) -> Any:
        return future.result()

    async def _await(self, future: concurrent.futures.Future) -> Any:
        return await asyncio.wrap_future(future)

    # ── async twins (AioMemento) ─────────────────────────────────────────────
    #
    # The same operations as the sync surface, awaited instead of blocked on. Writes ride the
    # writer; reads that publish a cache ride it too, so a read never observes a half-applied
    # write and a cache is filled by the thread that mutates it.

    async def _abranch_rows(self) -> list[dict[str, Any]]:
        """branch log 缓存的 async 短路 — 热时不读 branches.jsonl.

        ``_branch_rows()`` 是 owner 层的解析缓存 (index 是第一半坐标, 必须保位); 这条私有
        短路让按 index / catalog / children 的派生在热路径上不再每读都重读整个 branch log.
        """
        if self._branch_rows_cache is None:
            self._branch_rows_cache = await self._aserialized("branch_rows", self._branch_rows)
        return self._branch_rows_cache

    async def acreate_branch(
            self,
            name: str,
            description: str = "",
            *,
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            fork_from: ForkRef | None = None,
    ) -> FsBranch:
        return await self._await(self._submit("create_branch", lambda: self._do_create_branch(
            name, description, metatype=metatype, metadata=metadata, fork_from=fork_from,
        )))

    async def aget_branch(self, name: str, *, archived: bool = True) -> FsBranch | None:
        return await self._aserialized(
            "get_branch", lambda: self.get_branch(name, archived=archived),
        )

    async def aread_branch(self, name: str, *, archived: bool = True) -> FsBranch | None:
        return await self._aserialized(
            "read_branch", lambda: self.read_branch(name, archived=archived),
        )

    async def alist_branches(self) -> list[BranchRef]:
        return await self._aserialized("list_branches", self.list_branches)

    async def alist_branch_entries(self) -> list[tuple[int, BranchRef]]:
        return await self._aserialized("list_branch_entries", self.list_branch_entries)

    async def alist_branch_catalog(
            self,
            *,
            offset: int = 0,
            limit: int | None = None,
    ) -> tuple[int, list[tuple[int, BranchRef, bool]]]:
        await self._abranch_rows()
        return await self._aserialized(
            "list_branch_catalog",
            lambda: self.list_branch_catalog(offset=offset, limit=limit),
        )

    async def aget_branch_by_index(self, index: int) -> FsBranch | None:
        await self._abranch_rows()
        return await self._aserialized(
            "get_branch_by_index", lambda: self.get_branch_by_index(index),
        )

    async def achildren_of(self, name: str) -> list[BranchAddr]:
        await self._abranch_rows()
        return await self._aserialized("children_of", lambda: self.children_of(name))

    async def aresolve_commit(self, coord: str) -> CommitView | None:
        # One hop for the whole resolution: it walks the branch log and then the branch's
        # commits, and splitting it would cost two thread swaps for one answer.
        return await self._aserialized(
            "resolve_commit", lambda: self.resolve_commit(coord),
        )

    async def async_archive_branch(self, name: str) -> list[BranchAddr]:
        return await self._await(self._submit(
            "archive_branch", lambda: self._do_archive_branch(name),
        ))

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

    def create_branch(
            self,
            name: str,
            description: str = "",
            *,
            metatype: str = "",
            metadata: dict[str, Any] | None = None,
            fork_from: ForkRef | None = None,
    ) -> FsBranch:
        """Synchronous surface: submit branch creation to the owner's writer and wait for it."""
        return self._wait(self._submit("create_branch", lambda: self._do_create_branch(
            name, description, metatype=metatype, metadata=metadata, fork_from=fork_from,
        )))

    def _do_create_branch(
            self,
            name: str,
            description: str,
            *,
            metatype: str,
            metadata: dict[str, Any] | None,
            fork_from: ForkRef | None,
    ) -> FsBranch:
        """public-internal: the single creation path, called by create_branch (and via it, fork)."""
        # One creation path, and it runs on the owner's writer: the branch log position is
        # derived from what has already been written, so a second writer here would hand two
        # branches the same identity.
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
        branch = FsBranch(
            self,
            branch_id,
            name,
            description,
            created,
            index=index,
            parent_id=fork_from.branch_id if fork_from else "",
            logger=self._logger,
        )
        branch._meta_cache = meta
        self._branches[branch_id] = branch
        # Every creation path (fork, CLI, hive, boot) goes through here, so a subscriber that
        # materializes something per branch never misses one. Announced after the writes are
        # durable, at the new branch's own address — the parent hears ``child`` separately.
        self.emit("created", branch.address())
        return branch

    def branch_by_id(self, branch_id: str) -> FsBranch | None:
        """Public-internal (called by FsBranch._fork_of and get_branch_by_index): resolve a branch
        by its id."""
        existing = self._branches.get(branch_id)
        if existing is not None:
            return existing
        data = _read_json(self._branch_dir(branch_id) / "meta.json")
        if data is None:
            return None
        meta = BranchMeta(**data)
        branch = FsBranch(self, meta.branch_id, meta.name, meta.description, meta.created,
                          index=meta.index,
                          parent_id=meta.fork_from.branch_id if meta.fork_from else "",
                          logger=self._logger)
        branch._meta_cache = meta
        self._branches[branch_id] = branch
        return branch

    def get_branch(self, name: str, *, archived: bool = True) -> FsBranch | None:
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
                          parent_id=ref.parent_id, logger=self._logger)
        self._branches[ref.branch_id] = branch
        return branch

    def read_branch(self, name: str, *, archived: bool = True) -> BranchReader | None:
        return self.get_branch(name, archived=archived)

    def _archived_branch(self, name: str) -> "FsBranch | None":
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
                logger=self._logger,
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
                self._logger.warning("skipping invalid branch pointer %s", path, exc_info=True)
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

        A row is what the line *was* when it was created; its label and declared status are the
        mutable half, and they live in the ref pointer. So an active line is read through its
        ref — a roster that showed the creation-time label would keep reporting a name the line
        no longer claims. An archived line has no pointer left, and the row is all there is.
        """
        live = {ref.branch_id: ref for ref in self.list_branches()}
        rows = self._branch_rows()
        start = max(0, offset)
        end = len(rows) if limit is None or limit <= 0 else start + limit
        page: list[tuple[int, BranchRef, bool]] = []
        for position, row in enumerate(rows[start:end], start=start + 1):
            ref = live.get(row.get("branch_id") or "")
            if ref is None:
                try:
                    ref = BranchRef(**row)
                except Exception:  # noqa: BLE001 — a corrupt slot has no branch behind it
                    continue
            if not ref.name:
                continue
            page.append((position, ref, ref.branch_id in live))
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
        return self.branch_by_id(ref.branch_id)

    def _branch_rows(self) -> list[dict[str, Any]]:
        """``branches.jsonl`` in memory, with positions preserved even if a row is corrupt.

        Index is the first half of every coordinate, so a bad row keeps its slot as a
        placeholder rather than shifting everyone after it.
        """
        if self._branch_rows_cache is None:
            self._branch_rows_cache = self._serialized("branch_rows", self._read_branch_rows)
        return self._branch_rows_cache

    def _read_branch_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for position, row in enumerate(_read_jsonl(self._branches_jsonl()), start=1):
            if isinstance(row, str):
                self._logger.error("corrupt branch log row at position %d", position)
                rows.append({"branch_id": f"__corrupt_{position}", "name": "", "parent_id": ""})
                continue
            rows.append(row)
        return rows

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
        """Synchronous surface: submit the archive to the owner's writer and wait for it."""
        return self._wait(self._submit("archive_branch", lambda: self._do_archive_branch(name)))

    def _do_archive_branch(self, name: str) -> list[BranchAddr]:
        """Archive this branch and its subtree, deepest first. The pointer goes; the data stays."""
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

        def walk(_address: BranchAddr) -> None:
            for child in children.get(_address.branch_id, []):
                walk(child)
            order.append(_address)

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
            self.emit("archived", address)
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

    def emit(self, kind: str, branch: BranchAddr, coord: str = "") -> None:
        """Tell whoever is watching. A failing subscriber never turns a write into a failure."""
        if not self._hooks:
            return
        event = BranchEvent(kind=kind, branch=branch, coord=coord)
        for callback in list(self._hooks):
            try:
                callback(event)
            except Exception:  # noqa: BLE001 — the write already happened
                self._logger.exception("branch event hook failed: %s", kind)


_OWNERS: "weakref.WeakValueDictionary[str, FsMemento]" = weakref.WeakValueDictionary()
"""One owner instance per resolved root in this process.

The write gate is process-global: two instances on the same root would both try to hold the
same file lock. This registry hands the same instance back while a caller holds it; it is
weak, so an owner nobody uses (and its caches) is collected instead of accumulating.
"""


def _check_owner(owner: str) -> str:
    """An owner is one flat directory name under the memento home — never nested."""
    if not owner or "/" in owner or "\\" in owner or owner in (".", ".."):
        raise ValueError(f"memento owner must be a single path segment, got {owner!r}")
    return owner


def new_local_memento(owner_dir: Path, owner: str, *, logger: logging.Logger) -> FsMemento:
    """Open (or reuse) the owner whose directory is ``owner_dir``.

    ``owner`` names it and ``logger`` is injected by the opener. Re-opening the same directory
    under a different name is refused — one directory is one identity. This is the unit-test
    entry point; the business lifecycle (a manager over owners) wires these separately.
    """
    key = str(Path(owner_dir).resolve())
    existing = _OWNERS.get(key)
    if existing is not None:
        if existing.owner != owner:
            raise ValueError(
                f"memento owner {key} is already open as {existing.owner!r}, not {owner!r}"
            )
        return existing
    opened = FsMemento(owner_dir, owner=owner, logger=logger)
    _OWNERS[key] = opened
    return opened


def owner_dir_for(memento_path: Path, owner: str) -> Path:
    """The directory an owner name resolves to beneath a memento home.

    The name is one flat segment; it may never leave the home, lexically or after resolving
    symlinks.
    """
    home = Path(memento_path)
    _check_owner(owner)
    owner_dir = home / owner
    home_resolved = home.resolve()
    resolved = owner_dir.resolve()
    if resolved != home_resolved and home_resolved not in resolved.parents:
        raise ValueError(f"memento owner {owner!r} resolves outside {home}")
    return owner_dir


def new_local_memento_from_root(memento_path: Path, owner: str, *, logger: logging.Logger) -> FsMemento:
    """Open the owner ``owner`` beneath the memento home ``memento_path``.

    The name is one flat segment; the directory is ``memento_path / owner``.
    """
    return new_local_memento(owner_dir_for(memento_path, owner), owner=owner, logger=logger)
