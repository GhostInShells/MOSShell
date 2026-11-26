"""The deep-reasoning thread — the step machine, without a dsh.

The thread's promise is that the branch is the log: every command commits one
``step(<name>)`` (or a ``rewind(<name>)``), a ``closed`` record ends it, and the next step
follows from the last op. Driving is explicit — one ticket per step — so a turn is only run
when someone asked for it. These tests pin that with a fake session.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ghoshell_moss.ghosts.dolores.emanation.kinds.deep_reasoning import (
    DeepReasoningEmanation,
    DeepReasoningStep,
    DeepReasoningThread,
    render_thread,
)
from ghoshell_moss.ghosts.dolores.emanation.session import EmanationInfo
from ghoshell_moss.memento import CommitMessage


class _FakeRef:
    def __init__(self, seq: int) -> None:
        self.seq = seq
        self.id = f"c{seq}"
        self.metatype = ""
        self.metadata: dict = {}


class _FakeBranch:
    index = 1

    def __init__(self, name: str = "thread-a") -> None:
        self.ref = SimpleNamespace(name=name)
        self.commits: list[_FakeRef] = []
        self.messages: dict[str, str] = {}

    def _write(self, *, message="", metatype="", metadata=None) -> _FakeRef:
        ref = _FakeRef(len(self.commits) + 1)
        ref.metatype = metatype
        ref.metadata = dict(metadata or {})
        self.commits.append(ref)
        self.messages[ref.id] = message
        return ref

    async def acommit(self, *, message="", metatype="", metadata=None, recipients=None):
        return self._write(message=message, metatype=metatype, metadata=metadata)

    def commit(self, *, message="", metatype="", metadata=None, recipients=None):
        return self._write(message=message, metatype=metatype, metadata=metadata)

    async def acommits(self) -> list[_FakeRef]:
        return list(self.commits)

    async def anotes(self):
        return {cid: SimpleNamespace(message=text) for cid, text in self.messages.items()}


class _FakeOwner:
    def __init__(self, branch: _FakeBranch) -> None:
        self._branch = branch
        self.archived: list[str] = []

    def get_branch(self, name: str, *, archived: bool = True):
        return self._branch if name == self._branch.ref.name else None

    def archive_branch(self, name: str):
        self.archived.append(name)
        return []


class _FakeRun:
    def __init__(self, answer: str, turn: int, session_id: str) -> None:
        self.final_response = answer
        self.turn = turn
        self.session_id = session_id


class _FakeSession:
    def __init__(self, answers: list[str], hook=None) -> None:
        self._answers = list(answers)
        self._hook = hook
        self.last_turn = 0
        self.session_id = "session-1"
        self.steers: list[list] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def steer(self, messages, *, timeout=None):
        self.steers.append(messages)
        answer = self._answers.pop(0) if self._answers else ""
        self.last_turn += 1
        if self._hook is not None:
            self._hook()
        return _FakeRun(answer, self.last_turn, self.session_id)


def _steps(names: tuple[str, ...] = ("plan", "predict")) -> list[DeepReasoningStep]:
    return [DeepReasoningStep(name=name, prompt=f"do {name}") for name in names]


def _thread(
        answers: list[str],
        *,
        names: tuple[str, ...] = ("plan", "predict"),
        hook=None,
) -> tuple[DeepReasoningThread, _FakeBranch, _FakeOwner, _FakeSession]:
    branch = _FakeBranch()
    owner = _FakeOwner(branch)
    session = _FakeSession(answers, hook=hook)
    info = EmanationInfo(name="thread-a", kind="deep_reasoning", description="a thread")
    thread = DeepReasoningThread(
        meta=DeepReasoningEmanation(),
        info=info,
        branch=branch,
        session=session,
        owner=owner,
        question="why is the sky blue?",
        steps=_steps(names),
        anchor_turn=3,
    )
    return thread, branch, owner, session


async def _drive(thread: DeepReasoningThread, tickets: int = 1):
    """Queue N steps, then run the loop to its end."""
    for _ in range(tickets):
        thread.request_step()
    return [output async for output in thread.loop()]


def _ops(branch: _FakeBranch) -> list[tuple[str, str]]:
    parsed = [CommitMessage.parse(message, strict=True) for message in branch.messages.values()]
    return [(message.op, message.target) for message in parsed]


@pytest.mark.asyncio
async def test_a_thread_commits_every_step_and_closes():
    thread, branch, owner, session = _thread([
        "符合直觉的答案\n\n因为散射。",
        "最终答案\n\n瑞利散射。",
    ])

    outputs = await _drive(thread, 2)

    assert _ops(branch) == [
        ("open", ""),
        ("step", "plan"),
        ("step", "predict"),
        ("closed", ""),
    ]
    assert [output.final for output in outputs] == [False, False, False, True]
    assert owner.archived == ["thread-a"]
    assert len(session.steers) == 2
    # The reminder names the step and the commit shape; the prompt is the requirement.
    reminder, prompt = session.steers[0]
    assert "step(plan)" in reminder.to_content_string()
    assert "do plan" in prompt.to_content_string()


@pytest.mark.asyncio
async def test_each_step_commit_anchors_its_dsh_turn():
    thread, branch, _, _ = _thread(["one", "two"])

    await _drive(thread, 2)

    step = [ref for ref in branch.commits if ref.metatype == "step"][0]
    assert step.metadata["ref"] == {
        "session_id": "session-1",
        "start_turn": 1,
        "end_turn": 1,
    }


@pytest.mark.asyncio
async def test_open_commit_records_the_fork_and_the_plan():
    thread, branch, _, _ = _thread(["one", "two"])

    await _drive(thread, 2)

    opened = CommitMessage.parse(branch.messages["c1"], strict=True)
    assert opened.op == "open"
    assert "why is the sky blue?" in opened.content
    assert "plan -> predict" in opened.body
    assert "session-1" in opened.body
    assert branch.commits[0].metadata["fork_turn"] == 3


@pytest.mark.asyncio
async def test_a_rewind_lands_before_the_next_step():
    fired = {"done": False}

    def hook() -> None:
        if not fired["done"]:
            fired["done"] = True
            thread.request_rewind("plan", "the plan was wrong")

    thread, branch, _, _ = _thread(
        ["first", "second", "third"],
        names=("plan", "predict"),
        hook=hook,
    )

    await _drive(thread, 3)

    assert _ops(branch) == [
        ("open", ""),
        ("step", "plan"),
        ("rewind", "plan"),
        ("step", "plan"),
        ("step", "predict"),
        ("closed", ""),
    ]
    rewound = CommitMessage.parse(branch.messages["c3"], strict=True)
    assert rewound.content == "the plan was wrong"


@pytest.mark.asyncio
async def test_an_empty_answer_stops_the_thread():
    thread, branch, owner, _ = _thread([""])

    outputs = await _drive(thread, 1)

    assert _ops(branch) == [("open", ""), ("step", "plan"), ("closed", "")]
    stopped = CommitMessage.parse(branch.messages["c2"], strict=True)
    assert stopped.content == "(no final answer)"
    assert outputs[-1].final is True
    assert "no final answer" in outputs[-1].description
    assert owner.archived == ["thread-a"]


@pytest.mark.asyncio
async def test_render_thread_lists_commits_and_the_next_step():
    branch = _FakeBranch()
    await branch.acommit(
        message=CommitMessage(op="open", content="thread-a: why?").to_str(), metatype="open",
    )
    await branch.acommit(
        message=CommitMessage(op="step", target="plan", content="a plan").to_str(),
        metatype="step",
    )

    text = await render_thread(branch, _steps(("plan", "predict", "reflect")))

    assert "1-1 open: thread-a: why?" in text
    assert "1-2 step(plan): a plan" in text
    assert text.endswith("next: predict")


@pytest.mark.asyncio
async def test_render_thread_follows_a_rewind():
    branch = _FakeBranch()
    await branch.acommit(
        message=CommitMessage(op="step", target="predict", content="done").to_str(),
        metatype="step",
    )
    await branch.acommit(
        message=CommitMessage(op="rewind", target="plan", content="again").to_str(),
        metatype="rewind",
    )

    text = await render_thread(branch, _steps(("plan", "predict")))

    assert text.endswith("next: plan")


@pytest.mark.asyncio
async def test_a_closed_record_is_the_last_word():
    branch = _FakeBranch()
    await branch.acommit(
        message=CommitMessage(op="closed", content="plan done").to_str(), metatype="closed",
    )

    text = await render_thread(branch, _steps(("plan", "predict")))

    assert text.endswith("next: (closed)")
