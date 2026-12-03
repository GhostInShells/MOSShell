"""What a session decides before it ever talks to dsh.

Everything past ``__aenter__`` needs a live connection, and a fake transport would only encode
our guesses about the wire — then need maintaining every time the wire moves. So this file keeps
to the part that is real without one: identity, the create payload (permission, title, fork
coordinate), the exclusions, and the refusal to act before the session exists.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor
from ghoshell_moss.ghosts.dolores.constants import NIRMANAKAYA_SESSION_PREFIX
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationInfo
from ghoshell_moss.ghosts.dolores.emanation.session import DshEmanationSession
from ghoshell_moss.message import Message


def _ctx(*, instruction: str = "the ghost's face", memories: list[Message] | None = None):
    async def _refresh() -> None:
        return None

    return DoloresContext(
        project_home=Path("/tmp/project"),
        project_name="moss",
        name="moss",
        mode="default",
        instruction=lambda: instruction,
        memories=lambda: list(memories or []),
        refresh_memory=_refresh,
        ghost_home=Path("/tmp/ghost"),
    )


def _session(**overrides) -> DshEmanationSession:
    kwargs = {
        "info": EmanationInfo(kind="probe", name="alpha"),
        "ctx": _ctx(),
        "reminder": "you are not the ego",
        "workspace": Path("/tmp/project"),
        **overrides,
    }
    # The connection is only touched after __aenter__; nothing here enters.
    return DshEmanationSession(None, **kwargs)  # type: ignore[arg-type]


# ── identity ──────────────────────────────────────────────────────────────


def test_the_session_speaks_as_the_emanation_it_was_given():
    ctx = _ctx()
    session = _session(ctx=ctx, anchor=DshSessionAnchor(session_id="s", seq=3))

    assert session.title == f"{NIRMANAKAYA_SESSION_PREFIX} probe/alpha"
    assert session.info.unique_name == "probe/alpha"
    assert session.ctx is ctx
    assert session.emanation_reminder == "you are not the ego"
    assert session.anchor is not None
    assert session.anchor.seq == 3


# ── what it asks dsh for ──────────────────────────────────────────────────


def test_a_session_is_read_only_unless_a_writable_path_is_given():
    read_only = _session()
    writable = _session(writable=Path("/tmp/project/work"))

    assert read_only.create_payload("I")["permission"] == "read-only"
    assert "writable" not in read_only.create_payload("I")
    assert writable.create_payload("I")["permission"] == "workspace-write"
    assert writable.create_payload("I")["writable"] == ["/tmp/project/work"]


def test_a_write_fence_may_name_several_roots_and_keeps_the_scope_separate():
    session = _session(
        workspace=Path("/tmp/project"),
        writable=[Path("/tmp/project/work"), Path("/tmp/scratch")],
    )

    payload = session.create_payload("I")

    assert payload["project_home"] == "/tmp/project"
    assert payload["writable"] == ["/tmp/project/work", "/tmp/scratch"]


def test_a_create_payload_never_names_a_previous_session():
    # Continuity is the line's, not the session's: one create, one conversation. A payload that
    # carried an id would be the resume path growing back in.
    assert "resume_session_id" not in _session().create_payload("I")


def test_the_payload_carries_the_ghost_home_the_title_and_the_instruction():
    session = _session()

    payload = session.create_payload("the instruction")

    assert payload["project_home"] == "/tmp/project"
    assert payload["project_name"] == "emanation:probe/alpha"
    assert payload["title"] == session.title
    assert payload["instruction"] == "the instruction"


def test_a_fork_coordinate_becomes_the_create_source():
    session = _session(anchor=DshSessionAnchor(session_id="ego-session", turn=7, seq=42))

    source = session.create_payload("I")["source"]

    assert source["session_id"] == "ego-session"
    assert source["start_turn"] == 0
    assert source["end_turn"] == 7
    assert source["end_seq"] == 42


def test_a_turn_only_coordinate_forks_without_a_seq():
    session = _session(anchor=DshSessionAnchor(session_id="ego-session", turn=7))

    source = session.create_payload("I")["source"]

    assert source["end_turn"] == 7
    assert "end_seq" not in source


def test_a_session_without_a_coordinate_asks_for_no_source():
    assert "source" not in _session().create_payload("I")


# ── what it refuses to let a run do ───────────────────────────────────────


def test_excluded_tools_are_reported_sorted():
    session = _session(exclude_tools=["moss_react", "moss_interpret"])

    assert session.excluded_tools() == ["moss_interpret", "moss_react"]
    assert _session().excluded_tools() == []


# ── nothing works before the session is open ──────────────────────────────


@pytest.mark.asyncio
async def test_nothing_acts_before_the_session_is_open():
    session = _session()

    assert session.is_running is False
    with pytest.raises(RuntimeError):
        _ = session.session
    with pytest.raises(RuntimeError):
        await session.inject([Message.new().with_content("hello")])
    with pytest.raises(RuntimeError):
        await session.to_anchor()
    with pytest.raises(RuntimeError):
        await session.cancel()
    with pytest.raises(RuntimeError):
        await session.state()
