"""trajectory — materialising a ref: rebuild a seed, fold a transcript.

Two pure functions that touch neither transport nor client; both take the source session's
log events as input:

- ``seed_from_log`` — ref → a cold seed (a verbatim prefix, the tail cut away). The plugin
  side feeds it to ``ctx.agents.create({seed})`` for a one-shot run, bypassing the official
  ``session.fork`` (which forces a workspace attach).
- ``render_transcript`` — event stream → plain text a model can read (``>`` user / ``~`` model
  / ``@`` tool call). Used by read and export.

The seed contract (dsh source anchors, see the dsh-fusion research):
- ``CreateAgentOptions.seed`` must be ``contiguous from seq 0``, lossless-JSON and balanced
  (no open turn, no dangling tool call) — ``core/agent/src/index.ts``.
- The cut must land on a ``turn/end``; from there, trailing standalone events are swallowed up
  to the next ``turn/start`` (mirroring the apiproxy fork's cut rule, ``api-proxy.ts:2303``).
- A ref's span is half-open, ``(start_turn, end_turn]``: ``end_turn`` is **included** in the
  seed and everything after it belongs to the next span — the tail starts at the
  ``turn/start`` of turn ``end_turn + 1``.
"""

from __future__ import annotations

from ghoshell_dsh.blueprint.transcript import TranscriptView
from ghoshell_dsh.v0_2_0.types.refs import DshSessionRef
from ghoshell_dsh.v0_2_0.types.session_events import SessionEvent

__all__ = ["SeedUnavailable", "render_transcript", "seed_from_log"]

_TURN_START = "turn/start"
_TURN_END = "turn/end"


class SeedUnavailable(Exception):
    """The ref's end turn is unclosed or its boundary is illegal, so no seed can be built."""


def _content_text(content: object) -> str:
    """Concatenate the text blocks of a content list (reasoning/image/tool-* excluded)."""
    blocks = content if isinstance(content, list) else []
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text") or "")
    return "".join(parts)


def _resolve_end_index(events: list[SessionEvent], ref: DshSessionRef) -> int:
    """Resolve the seed's cut point: ref.end_seq first, else the turn/end of end_turn in events."""
    if ref.end_seq is not None:
        if 0 <= ref.end_seq < len(events):
            return ref.end_seq
        raise SeedUnavailable(f"end_seq {ref.end_seq} out of log range")
    for index, event in enumerate(events):
        if event.meta.type == _TURN_END and event.data.get("turn") == ref.end_turn:
            return index
    raise SeedUnavailable(f"no turn/end for turn {ref.end_turn}")


def seed_from_log(events: list[SessionEvent], ref: DshSessionRef) -> list[SessionEvent]:
    """Materialise a ref into a cold seed: a verbatim prefix of the source log, cut at the
    turn/end of end_turn.

    Precondition: ``events`` is the source session's full log with seq continuous from 0
    (that is, ``events[i].seq == i``, dsh's ``seq = log.length`` contract). The result meets
    every requirement ``CreateAgentOptions.seed`` makes (contiguous, balanced) and can be fed
    straight to ``ctx.agents.create``.

    The cut mirrors the apiproxy fork: the boundary lands on the ``turn/end`` of ``end_turn``,
    then trailing standalone events (session/title, injection) are swallowed up to the next
    ``turn/start`` — being standalone, they leave the seed balanced.
    The span is half-open, ``(start_turn, end_turn]``: ``end_turn`` is included in the seed
    (the same semantics a memento anchor has).
    """
    boundary = _resolve_end_index(events, ref)
    if events[boundary].meta.type != _TURN_END:
        raise SeedUnavailable(
            f"boundary seq {boundary} is {events[boundary].meta.type}, not turn/end"
        )
    cut = boundary + 1
    while cut < len(events) and events[cut].meta.type != _TURN_START:
        cut += 1
    return events[:cut]


def _line_for(event: SessionEvent) -> tuple[str, str] | None:
    """One event → (marker, body); events that do not render return None."""
    data = event.data or {}
    kind = event.meta.type
    if kind == "user/message":
        source = data.get("source") or {}
        if source.get("kind") != "user":
            return None
        text = _content_text(data.get("content")).rstrip()
        return (">", text) if text else None
    if kind == "assistant/message":
        message = data.get("message") or {}
        text = _content_text(message.get("content")).rstrip()
        return ("~", text) if text else None
    if kind == "tool/call":
        name = data.get("name") or ""
        arguments = data.get("arguments") or ""
        return ("@", f"{name}({arguments})")
    return None


def render_transcript(
    events: list[SessionEvent],
    *,
    limit_turns: int | None = None,
    indent: str = "  ",
) -> str:
    """Event stream → plain text a model can read (the rules live in ``blueprint.transcript``;
    this only projects).

    The signature stays because it is the 0.2.0 public surface; the rules themselves are
    **no longer here** — if two generations each drew their own rendering, the "history" a
    model reads would drift.
    """
    return TranscriptView(limit_turns=limit_turns, indent=indent).render(events).text
