"""The action context the ego attaches to a thinking action.

One CTML action belongs to one tool call. The ego snapshots where it stood at that call —
session, turn, step, log position, call id — and hands the snapshot to the thinking when it
creates the articulator. The action carries it to the shell, which copies it into every
command task of that action. A command reads it through ``CommandUtil.get_task_context()``::

    from ghoshell_moss.ghosts.dolores.action_context import (
        DOLORES_ACTION_CONTEXT_KEY, read_action_context,
    )
    context = read_action_context(CommandUtil.get_task_context())

The snapshot is the origin of the action, not a live handle: the ego may move on while the
action runs. The shell keeps its own task fields (e.g. ``interpreter_id``) beside this one.
"""

from collections.abc import Mapping
from typing import Any, TypedDict

__all__ = [
    'DOLORES_ACTION_CONTEXT_KEY',
    'DoloresActionContext',
    'read_action_context',
]

DOLORES_ACTION_CONTEXT_KEY = "dolores.action"
"""Where the snapshot sits in the shell's flat command-task context."""


class DoloresActionContext(TypedDict):
    """The ego's position when it issued the tool call that owns this action.

    - ``session_id``: the ego's dsh session.
    - ``turn`` / ``step``: the assistant step the tool call belongs to.
    - ``seq``: the session log position of the event that carried the action — the first
      CTML delta when the action streamed, the tool call when it did not.
    - ``call_id``: the tool call's id, for correlating the action with its caller.
    """

    session_id: str
    turn: int
    step: int
    seq: int
    call_id: str


def read_action_context(task_context: Mapping[str, Any]) -> DoloresActionContext | None:
    """Read the Dolores action context from a command task context.

    Returns None when the task was not issued by a Dolores action (or the value is
    malformed) — a command must stay usable outside the ego.
    """
    value = task_context.get(DOLORES_ACTION_CONTEXT_KEY)
    if not isinstance(value, Mapping):
        return None
    session_id = value.get("session_id")
    turn = value.get("turn")
    step = value.get("step")
    seq = value.get("seq")
    call_id = value.get("call_id")
    if not (
        isinstance(session_id, str) and session_id
        and isinstance(turn, int) and turn >= 0
        and isinstance(step, int) and step >= 0
        and isinstance(seq, int) and seq >= 0
        and isinstance(call_id, str) and call_id
    ):
        return None
    return DoloresActionContext(
        session_id=session_id,
        turn=turn,
        step=step,
        seq=seq,
        call_id=call_id,
    )
