import dataclasses
from typing import Awaitable, Callable

from ghoshell_moss.message import Message
from pathlib import Path

__all__ = ['DoloresContext']


@dataclasses.dataclass(frozen=True, slots=True)
class DoloresContext:
    """Static context captured before the ego enters its lifecycle — assembled by the ghost, injected to avoid a back-ref.

    Locations are read once; the topological interfaces (instruction, memories, refresh_memory)
    are injected as callables and read at their boundaries — a session or epoch gets the ghost's
    current face, never a copy captured at construction. No back-ref is held.

    - project_home: working dir of the ego session.
    - project_name: workspace title (`{name} @ {project}`).
    - name: ghost name, used for title/identity.
    - mode: mode name, used for the session title.
    - instruction: callable returning the assembled system prompt — read at session creation,
      not frozen here, so a re-entrant session sees the ghost's current instruction.
    - memories: callable returning the shared `<memory>` container — read at each epoch opening.
    - refresh_memory: async re-render of that memory; the ego calls it at the epoch boundary so
      the snapshot it delivers is the one the ghost currently holds.
    - ghost_home: ghost home dir — the ego session's home workspace.
    """

    project_home: Path
    project_name: str
    name: str
    mode: str
    instruction: Callable[[], str]
    memories: Callable[[], list[Message]]
    refresh_memory: Callable[[], Awaitable[None]]
    ghost_home: Path
