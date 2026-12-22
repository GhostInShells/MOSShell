"""The fanout kind without a live dsh: one-shot verbs, claims, composed records, minimal epoch."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_container import Container

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor, DshSessionRef
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores._ego import EgoState
from ghoshell_moss.ghosts.dolores.emanation.kinds.fanout import (
    FANOUT_OWNER,
    FanoutEmanation,
    FanoutLoop,
    FanoutModule,
    compose_fanout_note,
)
from ghoshell_moss.ghosts.dolores.emanation.workspace import WorkspaceArbiter
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager, EGO_OWNER


def _ctx(project: Path, ghost: Path) -> DoloresContext:
    async def _refresh() -> None:
        return None

    return DoloresContext(
        project_home=project,
        project_name="moss",
        name="moss",
        mode="default",
        instruction=lambda: "the ghost's face",
        memories=lambda: [],
        refresh_memory=_refresh,
        ghost_home=ghost,
    )


def _module(tmp_path: Path, *, ego_state: EgoState | None = None) -> FanoutModule:
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    project.mkdir(parents=True, exist_ok=True)
    ghost.mkdir(parents=True, exist_ok=True)
    return FanoutModule(
        meta=FanoutEmanation(),
        connection=None,  # type: ignore[arg-type] — no round opens a transport here
        context=_ctx(project, ghost),
        mementos=DoloresMementoManager(ghost / ".memento", logger=logging.getLogger("test")),
        arbiter=WorkspaceArbiter(),
        ego_state=ego_state,
        container=Container(),
    )


class _FakeSession:
    """A one-shot session stand-in: one steer, one anchor, one archive."""

    def __init__(self, answer: str = "use `moss_interpret`", *, busy: bool = False) -> None:
        self.answer = answer
        self.busy = busy
        self.archived = False
        self.inputs = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def steer(self, messages):
        self.inputs = messages
        return SimpleNamespace(final_response=self.answer)

    async def to_anchor(self):
        return DshSessionAnchor(session_id="fanout-session", turn=1, seq=3)

    async def is_busy(self):
        return self.busy

    async def archive(self):
        self.archived = True


def test_fanout_is_the_shipped_declaration():
    from ghoshell_moss.ghosts.dolores.emanation.kinds.fanout import fanout

    assert isinstance(fanout, FanoutEmanation)
    assert fanout.kind() == "fanout"
    assert fanout.default_child is True


def test_the_composed_note_carries_coord_claim_answer_and_workpath():
    think = compose_fanout_note(
        "think", "how do I use CTML?", "call moss_interpret", ego_coord="1-42",
    )
    assert think == "think(ego/1-42): how do I use CTML?\n\nanswer: call moss_interpret"

    work = compose_fanout_note(
        "work", "write three files", "done", ego_coord="1-42", workpath="/tmp/pkg",
    )
    assert "work(ego/1-42): write three files" in work
    assert "workpath: /tmp/pkg" in work
    assert work.endswith("answer: done")

    bare = compose_fanout_note("think", "why", "because")
    assert bare.startswith("think(ego): why")


@pytest.mark.asyncio
async def test_opening_creates_the_verb_branches(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
        owner = module.mementos.get(FANOUT_OWNER)
        think = await owner.aget_branch("think")
        work = await owner.aget_branch("work")
    assert think is not None and work is not None
    assert think.meta().metatype == "fanout"


@pytest.mark.asyncio
async def test_think_queues_a_one_shot_and_needs_a_claim(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
        empty = await module.think("  ")
        receipt = await module.think("how do I use CTML?")
        loop = module.pending_loops()["think-1"]
    assert "needs a claim" in empty
    assert "queued" in receipt and "fanout/think-1" in receipt
    assert isinstance(loop, FanoutLoop)
    assert loop.verb == "think"
    assert loop.workpath is None


@pytest.mark.asyncio
async def test_work_requires_a_path_claims_it_and_refuses_an_overlap(tmp_path: Path):
    module = _module(tmp_path)
    workspace = tmp_path / "project" / "pkg"
    nested = workspace / "sub"
    async with module:
        missing = await module.work("write files", "")
        home_refused = await module.work("write files", str(tmp_path / "project"))
        receipt = await module.work("write files", str(workspace))
        loop = module.pending_loops()["work-1"]
        clash = await module.work("again", str(nested))
        holder = module.arbiter.holder_of(workspace)
        assert workspace.is_dir()
        # Stopping a queued run releases its claim.
        stopped = await module.stop("work-1", "test")
    assert "needs a path" in missing
    assert "must not be or contain the project home" in home_refused
    assert "queued" in receipt and "fanout/work-1" in receipt
    assert isinstance(loop, FanoutLoop)
    assert loop.workpath == workspace.resolve()
    assert "workspace occupied by fanout/work-1" in clash
    assert "work-2" not in module.pending_loops()
    assert holder == "fanout/work-1"
    assert "stopped" in stopped or "cancelled" in stopped
    assert module.arbiter.holder_of(workspace) is None


@pytest.mark.asyncio
async def test_a_think_run_composes_the_record_and_returns_only_the_answer(tmp_path: Path):
    ego_state = EgoState()
    ego_state.branch = "main"
    module = _module(tmp_path, ego_state=ego_state)
    ego_anchor = DshSessionAnchor(session_id="ego-session", turn=1, seq=1)
    async with module:
        # One ego commit so the composed record can name the ego coordinate.
        ego_owner = module.mementos.get(EGO_OWNER, or_create=True)
        await ego_owner.__aenter__()
        try:
            ego_control = module.mementos.control(EGO_OWNER, "main", or_create=True)
            await ego_control.ensure_branch(description="main")
            await ego_control.commit(
                "ego step", op="test",
                anchor=DshSessionRef(session_id="ego-session", start_turn=0, end_turn=1),
            )
        finally:
            await ego_owner.__aexit__(None, None, None)

        receipt = await module.think("how do I use CTML?")
        loop = module.pending_loops()["think-1"]
        assert "queued" in receipt
        assert loop.ego_coord == "1-1"

        fake = _FakeSession()
        seen: dict = {}

        async def _session(**kwargs):
            seen.update(kwargs)
            return fake

        module.new_emanation_session = _session  # type: ignore[method-assign]
        outputs = []
        await loop.run(module, ego_anchor, outputs.append)

        assert seen["minimal"] is True
        assert seen["writable"] is None
        assert seen["workspace"] is None
        assert seen["channels"] == []
        assert seen["epoch_context"] is None
        position = " ".join(seen["position_paragraphs"])
        assert "read-only" in position.lower()
        # The one-shot closing hint: the final answer is directly the commit; no commit call.
        assert "final answer" in position and "commit" in position
        assert fake.archived is True
        # The claim travels as the turn's own input.
        assert fake.inputs is not None
        assert fake.inputs[0].to_content_string().find("how do I use CTML?") >= 0

        assert len(outputs) == 1
        answer = outputs[0].messages[0]
        assert answer.meta.tag == "fanout_answer"
        assert answer.meta.attributes["verb"] == "think"
        assert answer.meta.attributes["coord"]
        assert answer.to_content_string().find("use `moss_interpret`") >= 0

    owner = module.mementos.get(FANOUT_OWNER)
    think_branch = await owner.aget_branch("think")
    commits = await think_branch.acommits()
    assert len(commits) == 1
    view = await owner.aresolve_commit(f"1-{commits[-1].seq}")
    assert view is not None and view.note is not None
    message = view.note.message or ""
    assert message.startswith("think(ego/1-1): how do I use CTML?")
    assert "answer: use `moss_interpret`" in message
    assert not message.startswith("think: ")


@pytest.mark.asyncio
async def test_a_work_run_writes_its_path_into_the_record_and_releases_the_claim(tmp_path: Path):
    module = _module(tmp_path)
    workspace = tmp_path / "project" / "pkg"
    async with module:
        await module.work("write three files", str(workspace))
        loop = module.pending_loops()["work-1"]
        fake = _FakeSession("wrote the files")
        seen: dict = {}

        async def _session(**kwargs):
            seen.update(kwargs)
            return fake

        module.new_emanation_session = _session  # type: ignore[method-assign]
        outputs = []
        await loop.run(module, DshSessionAnchor(session_id="ego", turn=1, seq=1), outputs.append)

        assert seen["writable"] == workspace.resolve()
        assert seen["workspace"] is None
        assert seen["minimal"] is True
        position = " ".join(seen["position_paragraphs"])
        assert "final answer" in position and "commit" in position
        assert str(workspace.resolve()) in position
        assert module.arbiter.holder_of(workspace) is None
        assert outputs[0].messages[0].meta.attributes["verb"] == "work"

    owner = module.mementos.get(FANOUT_OWNER)
    work_branch = await owner.aget_branch("work")
    commits = await work_branch.acommits()
    view = await owner.aresolve_commit(f"2-{commits[-1].seq}")
    assert view is not None and view.note is not None
    message = view.note.message or ""
    assert "work(ego): write three files" in message
    assert f"workpath: {workspace.resolve()}" in message
    assert "answer: wrote the files" in message


@pytest.mark.asyncio
async def test_a_minimal_session_has_no_messagebox_memory_or_workspace_ground(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
        session = await module.new_emanation_session(
            name="think-1",
            description="fanout think",
            position_paragraphs=["one-shot"],
            minimal=True,
        )
        main = session.build_main_channel()
        payload = session.create_payload("the instruction")
    assert "messagebox" not in {child.name() for child in main.children().values()}
    assert payload["permission"] == "danger-full-access"
    assert payload["project_home"] == str(module.context.project_home)
    assert session.session_position.role == "emanation"
    assert session.session_position.address == "emanation/fanout/think-1"
