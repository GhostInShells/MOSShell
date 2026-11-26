import dataclasses
from collections.abc import Awaitable, Callable
from pathlib import Path

from ghoshell_moss.message import Message

__all__ = ['DoloresContext']


@dataclasses.dataclass(frozen=True, slots=True)
class DoloresContext:
    """The ghost's shared context — assembled once at boot, injected into every session that
    reads from the same cognitive surface: the ego and its emanations.

    Locations are read once; the topological interfaces (instruction, memories, refresh_memory)
    are injected as callables and read at their boundaries — a session or epoch gets the ghost's
    current face, never a copy captured at construction. No back-ref is held. The context is
    published in the ghost's IoC container; emanation factories resolve it from there instead of
    rebuilding the ghost's faces.

    - project_home: working dir of the ego session.
    - project_name: workspace title (`{name} @ {project}`).
    - name: ghost name, used for title/identity.
    - mode: mode name, used for the session title.
    - instruction: callable returning the assembled system prompt — read at session creation,
      not frozen here, so a re-entrant session sees the ghost's current instruction.
    - memories: callable returning the shared `<memory>` container — read at each epoch opening.
    - refresh_memory: async re-render of that memory; the caller serializes it, and it is the
      only writer of the shared memory cache.
    - ghost_home: ghost home dir — every session's home workspace.
    """

    project_home: Path
    project_name: str
    name: str
    mode: str
    instruction: Callable[[], str]
    memories: Callable[[], list[Message]]
    refresh_memory: Callable[[], Awaitable[None]]
    ghost_home: Path
