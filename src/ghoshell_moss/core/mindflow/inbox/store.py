"""The inbox store — the storage contract and its local filesystem implementation.

Layout (relative to the local store's root)::

    groups/<group>/group.json      # InboxGroup — the address and its policy
    groups/<group>/messages.jsonl  # one InboxMessage per line, append-only
    groups/<group>/state.json      # InboxState — cursor and the last headline

Why one directory per group rather than one global log: a group is an address, and an
address should be independently readable, removable, and corruptible without taking its
neighbours with it. A broken line costs one message, never the mailbox.

Two layers on purpose:

- ``InboxStore`` is the contract the nucleus depends on. It is injectable through IoC, so a
  ghost may replace the mailbox's backing store (a remote one, a test one) without touching
  the nucleus.
- ``LocalInboxStorage`` is the default: one directory tree under a ``Storage`` root.

Write discipline (local implementation):

- ``messages.jsonl`` is append-only (``Storage.append``);
- ``group.json`` and ``state.json`` go through ``Storage.put``, which is a same-directory
  temp file plus ``os.replace`` — a reader sees the old file or the new one, never half;
- a cursor save is at-least-once: losing the tail of a debounced write re-delivers a few
  already-read messages, it never loses one.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.contracts.workspace import Storage

from .models import InboxGroup, InboxMessage, InboxState

__all__ = ["InboxStore", "InboxStoreError", "LocalInboxStorage"]

_GROUP_FILE = "group.json"
_STATE_FILE = "state.json"
_MESSAGES_FILE = "messages.jsonl"
_GROUPS_DIR = "groups"


class InboxStoreError(RuntimeError):
    """The store cannot honour the request (unwritable root, bad record, ...)."""


class InboxStore(ABC):
    """The mailbox's storage contract — one ghost's groups, messages and cursors.

    Every method is synchronous: the nucleus owns the loop and offloads the blocking calls
    to a worker thread. An implementation must not depend on being called from any particular
    thread, and must be safe to call one method at a time per group.
    """

    @property
    @abstractmethod
    def root(self) -> Path:
        """The directory this store owns — printed to the model, read by a human."""

    @abstractmethod
    def group_names(self) -> list[str]:
        """Every existing group name, sorted. A missing store is an empty mailbox."""

    @abstractmethod
    def read_group(self, name: str) -> tuple[InboxGroup, InboxState] | None:
        """One group's policy and state; ``None`` when the address does not exist."""

    @abstractmethod
    def read_messages(self, name: str) -> list[InboxMessage]:
        """Every stored message, oldest first. A corrupt line is skipped in place."""

    @abstractmethod
    def create_group(self, group: InboxGroup, state: InboxState | None = None) -> None:
        """Create the group's files. The caller has already decided it does not exist."""

    @abstractmethod
    def save_group(self, group: InboxGroup) -> None:
        """Rewrite one group's policy."""

    @abstractmethod
    def save_state(self, name: str, state: InboxState) -> None:
        """Rewrite one group's cursor and headline."""

    @abstractmethod
    def append(self, name: str, message: InboxMessage) -> None:
        """Append one delivery; this is the write that makes a message exist."""

    @abstractmethod
    def remove_group(self, name: str) -> None:
        """Delete the group's whole directory. The caller decides when that is legal."""


class LocalInboxStorage(InboxStore):
    """Filesystem-backed inbox records under one ``Storage``.

    The store owns the files; the nucleus owns the cache and the governance.
    """

    def __init__(self, storage: Storage, *, logger: LoggerItf | None = None) -> None:
        self._storage = storage
        self._logger = logger or get_moss_logger()
        self._groups: Storage | None = None

    @property
    def root(self) -> Path:
        """The directory this store owns — printed to the model, read by a human."""
        return self._storage.abspath()

    # ── reading ──────────────────────────────────────────────────

    def group_names(self) -> list[str]:
        """Every group directory, sorted — the listing primitive.

        The ``Storage`` contract has no directory enumeration, so this is the one place
        that reaches for the concrete path. A missing directory is an empty mailbox.
        """
        path = self.root / _GROUPS_DIR
        if not path.is_dir():
            return []
        return sorted(entry.name for entry in path.iterdir() if entry.is_dir())

    def read_group(self, name: str) -> tuple[InboxGroup, InboxState] | None:
        """One group's policy and state; ``None`` when the address does not exist."""
        if not self._group_path(name).is_dir():
            # A read must not create the address it is asking about.
            return None
        storage = self._group_storage(name)
        try:
            group = InboxGroup.model_validate_json(storage.get(_GROUP_FILE))
        except FileNotFoundError:
            return None
        except (ValueError, OSError):
            self._logger.exception("inbox: %s/%s is unreadable — the group is skipped", name, _GROUP_FILE)
            return None
        state = self._read_state(name, storage)
        return group, state

    def read_messages(self, name: str) -> list[InboxMessage]:
        """Every stored message, oldest first. A corrupt line is skipped in place."""
        storage = self._group_storage(name)
        try:
            raw = storage.get(_MESSAGES_FILE)
        except FileNotFoundError:
            return []
        except OSError:
            self._logger.exception("inbox: cannot read %s/%s", name, _MESSAGES_FILE)
            return []
        messages: list[InboxMessage] = []
        for line_no, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            try:
                message = InboxMessage.model_validate_json(text)
            except ValueError:
                # Position is kept: a skipped line never renumbers the lines after it.
                self._logger.exception("inbox: %s line %d is corrupt — skipped", name, line_no)
                continue
            messages.append(message)
        return messages

    # ── writing ──────────────────────────────────────────────────

    def create_group(self, group: InboxGroup, state: InboxState | None = None) -> None:
        """Create the group's files. The caller has already decided it does not exist."""
        storage = self._group_storage(group.name)
        self._write_model(storage, _GROUP_FILE, group)
        self._write_model(storage, _STATE_FILE, state or InboxState(updated=datetime.now().astimezone()))

    def save_group(self, group: InboxGroup) -> None:
        self._write_model(self._group_storage(group.name), _GROUP_FILE, group)

    def save_state(self, name: str, state: InboxState) -> None:
        self._write_model(self._group_storage(name), _STATE_FILE, state)

    def append(self, name: str, message: InboxMessage) -> None:
        """Append one delivery; this is the write that makes a message exist."""
        try:
            self._group_storage(name).append_model(_MESSAGES_FILE, message)
        except OSError as error:
            raise InboxStoreError(f"cannot append to {name}/messages.jsonl: {error}") from error

    def remove_group(self, name: str) -> None:
        """Delete the group's whole directory. The caller decides when that is legal."""
        if self._groups is None:
            self._groups = self._storage.sub_storage(_GROUPS_DIR)
        self._groups.remove(name)

    # ── internals ────────────────────────────────────────────────

    def _group_path(self, name: str) -> Path:
        return self.root / _GROUPS_DIR / name

    def _group_storage(self, name: str) -> Storage:
        if self._groups is None:
            self._groups = self._storage.sub_storage(_GROUPS_DIR)
        return self._groups.sub_storage(name)

    def _read_state(self, name: str, storage: Storage) -> InboxState:
        try:
            return InboxState.model_validate_json(storage.get(_STATE_FILE))
        except FileNotFoundError:
            return InboxState(updated=datetime.now().astimezone())
        except (ValueError, OSError):
            self._logger.exception("inbox: %s/%s is unreadable — starting from zero", name, _STATE_FILE)
            return InboxState(updated=datetime.now().astimezone())

    @staticmethod
    def _write_model(storage: Storage, filename: str, model: BaseModel) -> None:
        payload = json.dumps(
            model.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            sort_keys=False,
        )
        storage.put(filename, payload.encode("utf-8"))
