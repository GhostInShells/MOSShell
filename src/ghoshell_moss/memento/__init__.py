"""Memento — the cognitive trajectory: branches, commits, and the notes that interpret them.

The contract fixes behavior, not storage: any implementation satisfying it is valid.
See ``SPECIFICATION.md`` for the full specification.

Two contract families live here, plus the filesystem implementation of each:

- the sync contract (``abcd``): ``Memento`` / ``Branch`` / ``BranchReader`` and the data models;
- the async contract (``aio``): ``AioMemento`` / ``AioBranch`` / ``AioBranchReader``;
- the owner registry (``manager``): ``MementoManager``.

The concrete classes (``Fs*`` / ``AioFs*``) and the test-entry factories are re-exported here
for convenience; everything else stays on its submodule.
"""

from .abcd import (
    COMMIT_MEMENTO_FILE,
    MAIN,
    Branch,
    BranchAddr,
    BranchEvent,
    BranchHistory,
    BranchMeta,
    BranchReader,
    BranchRef,
    BranchView,
    Child,
    CommitMessage,
    CommitRef,
    CommitView,
    Confluence,
    ForkRef,
    Memento,
    MementoReadonlyError,
    Note,
)
from .aio import AioBranch, AioBranchReader, AioMemento
from .manager import MementoManager
from ._fs_memento import (
    FsBranch,
    FsMemento,
    new_local_memento,
    new_local_memento_from_root,
    owner_dir_for,
)
from ._fs_aio_memento import AioFsBranch, AioFsMemento
from ._fs_manager import FsMementoManager

__all__ = [
    "COMMIT_MEMENTO_FILE",
    "MAIN",
    "Branch",
    "BranchAddr",
    "BranchEvent",
    "BranchHistory",
    "BranchMeta",
    "BranchReader",
    "BranchRef",
    "BranchView",
    "Child",
    "CommitMessage",
    "CommitRef",
    "CommitView",
    "Confluence",
    "ForkRef",
    "Memento",
    "MementoReadonlyError",
    "Note",
    "AioBranch",
    "AioBranchReader",
    "AioMemento",
    "MementoManager",
    "FsBranch",
    "FsMemento",
    "new_local_memento",
    "new_local_memento_from_root",
    "owner_dir_for",
    "AioFsBranch",
    "AioFsMemento",
    "FsMementoManager",
]
