"""What a session decides before it ever talks to dsh.

Everything past ``__aenter__`` needs a live connection, and a fake transport would only encode
our guesses about the wire — then need maintaining every time the wire moves. So this file keeps
to the part that is real without one: identity, the create payload (permission, title, fork
coordinate), the exclusions, and the refusal to act before the session exists.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor
from ghoshell_moss.ghosts.dolores.constants import NIRMANAKAYA_SESSION_SYMBOL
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
        "position_paragraphs": ["you are not the ego"],
        **overrides,
    }
    # The connection is only touched after __aenter__; nothing here enters.
    return DshEmanationSession(None, **kwargs)  # type: ignore[arg-type]


# ── identity ──────────────────────────────────────────────────────────────


def test_the_session_speaks_as_the_emanation_it_was_given():
    ctx = _ctx()
    session = _session(ctx=ctx, anchor=DshSessionAnchor(session_id="s", seq=3))

    assert session.title == f"{NIRMANAKAYA_SESSION_SYMBOL} probe/alpha"
    assert session.info.unique_name == "probe/alpha"
    assert session.ctx is ctx
    position = session.session_position
    assert position.role == "emanation"
    assert position.address == "emanation/probe/alpha"
    assert position.title == f"{NIRMANAKAYA_SESSION_SYMBOL} probe/alpha"
    assert position.paragraphs == ["you are not the ego"]
    assert session.anchor is not None
    assert session.anchor.seq == 3


def test_a_given_title_wins_over_the_default_session_title():
    session = _session(title="下棋助手")
    assert session.title == "下棋助手"
    assert session.session_position.title == "下棋助手"


def test_the_position_frame_is_the_protocols_and_the_body_is_the_kinds():
    """Every fact the session already holds is rendered by the session itself.

    A kind supplies paragraphs; it cannot restate the address, the cwd, the write fence or
    the fork point, because those are assembled here once for every kind.
    """
    session = _session(
        anchor=DshSessionAnchor(session_id="ego-session", seq=42),
        writable=Path("/tmp/project/work"),
        exclude_tools=["shell"],
    )
    position = session.session_position
    text = position.render()

    assert text.startswith('<session-position address="emanation/probe/alpha"')
    assert f'title="{NIRMANAKAYA_SESSION_SYMBOL} probe/alpha"' in text
    assert 'cwd="/tmp/project/work"' in text
    assert 'writable="/tmp/project/work"' in text
    assert 'fork="ego-session@42"' in text
    assert 'excluded="shell"' in text
    assert "mailbox=" not in text
    assert "you are not the ego" in text
    assert "misdelivered" not in text
    assert "one of us" not in text
    assert text.endswith("</session-position>")


def test_a_read_only_session_renders_without_a_write_coordinate_or_a_fork():
    read_only = _session()
    text = read_only.session_position.render()
    assert read_only.session_position.role == "emanation"
    assert read_only.session_position.fork == ""
    assert 'writable="' not in text
    assert "fork=" not in text
    assert "starts from an empty conversation" not in text


# ── what it asks dsh for ──────────────────────────────────────────────────


def test_every_session_asks_dsh_for_danger_full_access():
    read_only = _session()
    writable = _session(writable=Path("/tmp/project/work"))

    read_only_payload = read_only.create_payload("I")
    writable_payload = writable.create_payload("I")
    assert read_only_payload["permission"] == "danger-full-access"
    # With no assigned workspace the session stands in the ghost's project home; an assigned
    # workspace is the cwd.
    assert read_only_payload["project_home"] == "/tmp/project"
    assert writable_payload["permission"] == "danger-full-access"
    assert writable_payload["project_home"] == "/tmp/project/work"


def test_the_workspace_is_an_optional_attach_not_a_default():
    ungrouped = _session(writable=Path("/tmp/project/work"))
    attached = _session(
        workspace=Path("/tmp/project/work"),
        writable=Path("/tmp/project/work"),
    )

    assert "workspace" not in ungrouped.create_payload("I")
    assert attached.create_payload("I")["workspace"] == "/tmp/project/work"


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


def test_a_session_can_pin_its_own_model_without_an_effort():
    session = _session(provider="openai-lynn", model="gpt-6.3-astra")

    payload = session.create_payload("I")

    assert payload["provider"] == "openai-lynn"
    assert payload["model"] == "gpt-6.3-astra"
    assert "reasoning_effort" not in payload


def test_a_provider_without_a_model_is_refused_before_dsh_sees_it():
    with pytest.raises(ValueError):
        _session(provider="openai-lynn")
    with pytest.raises(ValueError):
        _session(model="gpt-6.3-astra")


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


# ── the model named notice on the body's main channel ─────────────────────


async def _model_notice(session: DshEmanationSession) -> str:
    main = session.build_main_channel()
    return (await main.build.get_named_notices())["model"]


def _header_event(*, provider: str, model: str, effort: str = ""):
    from ghoshell_moss.deepseek_harness.v0_2_0 import event_from_dict

    config = {"provider": provider, "model": model}
    if effort:
        config["reasoningEffort"] = effort
    return event_from_dict({
        "type": "request/header", "seq": 10,
        "data": {"header": {"config": config}, "reason": "change"},
    })


@pytest.mark.asyncio
async def test_the_main_channel_carries_the_model_notice_from_the_created_pin():
    session = _session(provider="deepseek-official", model="deepseek-flash", effort="high")

    assert await _model_notice(session) == "deepseek-official/deepseek-flash · thinking high"


@pytest.mark.asyncio
async def test_an_effort_only_pin_reports_the_route_as_unobserved_until_the_first_request():
    session = _session(effort="max")

    assert await _model_notice(session) == "route not observed yet · thinking max"


@pytest.mark.asyncio
async def test_an_inherited_route_is_reconciled_from_the_request_header():
    session = _session()
    assert await _model_notice(session) == "not observed yet (no request from this session)"

    await session.observe_request_header(
        _header_event(provider="deepseek-official", model="deepseek-flash", effort="high")
    )
    assert await _model_notice(session) == "deepseek-official/deepseek-flash · thinking high"

    # Effort-only changes reconcile too — the case where DSH sends no model-changed line.
    await session.observe_request_header(
        _header_event(provider="deepseek-official", model="deepseek-flash", effort="max")
    )
    assert await _model_notice(session) == "deepseek-official/deepseek-flash · thinking max"


# ── shell meta refresh triggers ─────────────────────────────────────────────


class _FakeShell:
    def __init__(self, *, fail: bool = False):
        self.calls: list[float | None] = []
        self.fail = fail

    async def refresh_metas(self, timeout=None):
        self.calls.append(timeout)
        if self.fail:
            raise RuntimeError("refresh failed")
        return True


class _FakeBody:
    def __init__(self, shell):
        self.shell = shell


@pytest.mark.asyncio
async def test_refresh_shell_metas_calls_the_body_shell_and_is_safe_when_unopened():
    session = _session()
    await session.refresh_shell_metas()  # no body yet: a quiet no-op

    shell = _FakeShell()
    session._body = _FakeBody(shell)
    await session.refresh_shell_metas()
    await session.refresh_on_turn_start(None)  # type: ignore[arg-type]

    assert shell.calls == [5.0, 5.0]


@pytest.mark.asyncio
async def test_a_failed_meta_refresh_is_logged_not_fatal():
    session = _session()
    shell = _FakeShell(fail=True)
    session._body = _FakeBody(shell)
    await session.refresh_shell_metas()  # must not raise
    assert shell.calls == [5.0]


@pytest.mark.asyncio
async def test_observe_refreshes_the_shell_before_signing_the_moment():
    """_ToolPump._observe refreshes metas first, then observes — the ego's _observe_metas rule."""
    import logging

    from ghoshell_moss.ghosts.dolores.emanation.session import _ToolPump

    order: list[str] = []

    async def _refresh(timeout=None):
        order.append("refresh")
        return True

    class _Observer:
        epoch = SimpleNamespace(index=1)

        def observe(self):
            order.append("observe")
            return SimpleNamespace(index=0)

    session = _session()
    session._body = SimpleNamespace(
        shell=SimpleNamespace(refresh_metas=_refresh),
        observer=_Observer(),
    )

    async def _inject(**kwargs):
        order.append("inject")

    session._inject_frame = _inject

    pump = _ToolPump(
        connection=None,  # type: ignore[arg-type]
        session=None,  # type: ignore[arg-type]
        session_id="s1",
        body=session._body,
        emanation=session,
        excluded=frozenset(),
        logger=logging.getLogger("test"),
    )
    result = await pump._observe()

    assert order == ["refresh", "observe", "inject"]
    assert result == {"moment_ref": "1-0"}
