"""Behavioural evidence for trajectory — rebuilding a seed by truncating its tail, and folding a
transcript.

Covered:
- seed_from_log: the turn as primary coordinate, resolving the seq by lookup (a turn/end for
  end_turn is findable without an end_seq); end_seq given directly; cutting at turn/end;
  swallowing trailing standalone events up to the next turn/start.
- seed_from_log's failure face: an unclosed end turn / an out-of-range end_seq / a boundary that
  is not turn/end.
- render_transcript: the three markers > ~ @; non-injection filtering; tool/result and an empty
  assistant are skipped; a multi-line body's continuation lines get padding to align the marker;
  limit_turns keeps the most recent N turns.
"""

import pytest

from ghoshell_dsh.v0_2_0 import wire
from ghoshell_dsh.v0_2_0.trajectory import (
    SeedUnavailable,
    render_transcript,
    seed_from_log,
)
from ghoshell_dsh.v0_2_0.types.refs import DshSessionRef
from ghoshell_dsh.v0_2_0.types.session_events import SessionEvent

TS = "turn/start"
TE = "turn/end"
UM = "user/message"
AM = "assistant/message"
TC = "tool/call"
TR = "tool/result"
TT = "session/title"


def _log(*specs):
    """(type, data) → a list of SessionEvents with contiguous seqs (seq == index)."""
    return [
        wire.event_from_dict({"type": t, "seq": i, "data": d})
        for i, (t, d) in enumerate(specs)
    ]


def _user(text, kind="user"):
    return {"source": {"kind": kind}, "content": [{"type": "text", "text": text}]}


def _assistant(text):
    return {"message": {"content": [{"type": "text", "text": text}]}}


# ---- seed_from_log ---- #


def test_seed_resolves_end_turn_without_seq():
    events = _log(
        (TS, {"turn": 0}),
        (UM, _user("hi")),
        (AM, _assistant("yo")),
        (TE, {"turn": 0}),
        (TS, {"turn": 1}),
        (UM, _user("again")),
        (AM, _assistant("ok")),
        (TE, {"turn": 1}),
    )
    ref = DshSessionRef(session_id="s", start_turn=0, end_turn=1)
    seed = seed_from_log(events, ref)
    # Cut at turn 1's turn/end; the prefix is complete
    assert [e.meta.seq for e in seed] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert seed[-1].meta.type == TE
    assert seed[-1].data["turn"] == 1


def test_seed_end_seq_overrides_reverse_lookup():
    events = _log(
        (TS, {"turn": 0}),
        (UM, _user("hi")),
        (TE, {"turn": 0}),
        (TS, {"turn": 1}),
        (UM, _user("again")),
        (TE, {"turn": 1}),
    )
    ref = DshSessionRef(session_id="s", start_turn=0, end_turn=0, end_seq=2)
    seed = seed_from_log(events, ref)
    assert [e.meta.seq for e in seed] == [0, 1, 2]


def test_seed_swallows_trailing_standalone_until_next_turn_start():
    events = _log(
        (TS, {"turn": 0}),
        (UM, _user("hi")),
        (TE, {"turn": 0}),
        (TT, {"title": "late title"}),
        (TS, {"turn": 1}),
        (UM, _user("next")),
    )
    ref = DshSessionRef(session_id="s", start_turn=0, end_turn=0)
    seed = seed_from_log(events, ref)
    # The session/title after the boundary turn/end is standalone and is swallowed into the seed;
    # it stops before the next turn/start
    assert [e.meta.type for e in seed] == [TS, UM, TE, TT]
    assert [e.meta.seq for e in seed] == [0, 1, 2, 3]


def test_seed_open_end_turn_raises():
    events = _log(
        (TS, {"turn": 0}),
        (UM, _user("hi")),
        (TE, {"turn": 0}),
        (TS, {"turn": 1}),
        (UM, _user("no end")),
    )
    ref = DshSessionRef(session_id="s", start_turn=0, end_turn=1)
    with pytest.raises(SeedUnavailable):
        seed_from_log(events, ref)


def test_seed_end_seq_out_of_range_raises():
    events = _log((TS, {"turn": 0}), (UM, _user("hi")), (TE, {"turn": 0}))
    ref = DshSessionRef(session_id="s", start_turn=0, end_turn=0, end_seq=99)
    with pytest.raises(SeedUnavailable):
        seed_from_log(events, ref)


def test_seed_boundary_not_turn_end_raises():
    events = _log((TS, {"turn": 0}), (UM, _user("hi")), (TE, {"turn": 0}))
    ref = DshSessionRef(session_id="s", start_turn=0, end_turn=0, end_seq=1)
    with pytest.raises(SeedUnavailable):
        seed_from_log(events, ref)


# ---- render_transcript ---- #


def test_transcript_symbols_and_filters():
    events = _log(
        (TS, {"turn": 0}),
        (UM, _user("hello")),
        (UM, _user("injected", kind="plugin")),
        (AM, _assistant("hi")),
        (TC, {"name": "search", "arguments": "{}"}),
        (TR, {"message": {"content": [{"type": "text", "text": "result"}]}}),
        (AM, {"message": {"content": []}}),  # a usage frame with empty content
        (TE, {"turn": 0}),
    )
    out = render_transcript(events)
    assert out == "  > hello\n  ~ hi\n  @ search({})"


def test_transcript_multiline_body_aligns_under_marker():
    events = _log(
        (TS, {"turn": 0}),
        (UM, _user("first\nsecond")),
        (AM, _assistant("one\ntwo\nthree")),
        (TC, {"name": "edit", "arguments": "{\n  \"path\": \"a\"\n}"}),
        (TE, {"turn": 0}),
    )
    out = render_transcript(events)
    assert out == (
        "  > first\n"
        "    second\n"
        "  ~ one\n"
        "    two\n"
        "    three\n"
        "  @ edit({\n"
        '      "path": "a"\n'
        "    })"
    )


def test_transcript_multiline_respects_custom_indent():
    events = _log((TS, {"turn": 0}), (UM, _user("a\nb")), (TE, {"turn": 0}))
    assert render_transcript(events, indent="") == "> a\n  b"


def test_transcript_limit_turns_keeps_tail():
    events = _log(
        (TS, {"turn": 0}),
        (UM, _user("first")),
        (TE, {"turn": 0}),
        (TS, {"turn": 1}),
        (UM, _user("second")),
        (TE, {"turn": 1}),
        (TS, {"turn": 2}),
        (UM, _user("third")),
        (TE, {"turn": 2}),
    )
    out = render_transcript(events, limit_turns=2)
    assert out == "  > second\n  > third"


def test_transcript_empty():
    assert render_transcript([]) == ""

def test_ref_folds_into_an_anchor_at_either_end():
    """ref → anchor: the end is selectable, the self-describing fields come along, and a missing
    seq is refused (None is not allowed to pose as the session's start)."""
    import pytest

    from ghoshell_dsh.blueprint.models.refs import DshSessionRef

    ref = DshSessionRef(
        session_id="s", start_turn=0, end_turn=2, start_seq=5, end_seq=11,
        preset="web", cwd="/tmp", title="t",
    )
    end = ref.to_anchor(note="done")
    assert end.session_id == "s" and end.seq == 11 and end.turn == 2
    assert end.agent_preset == "web" and end.cwd == "/tmp" and end.title == "t"
    assert end.note == "done"

    start = ref.to_anchor(at="start")
    assert start.seq == 5 and start.turn == 0

    turn_only = DshSessionRef(session_id="s", start_turn=0, end_turn=1)
    with pytest.raises(ValueError, match="cannot become an anchor"):
        turn_only.to_anchor()
