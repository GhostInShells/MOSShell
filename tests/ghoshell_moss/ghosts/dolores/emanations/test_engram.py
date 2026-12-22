"""The engram kind without a live dsh: open, zero-context read, ego-fork write, meta."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_container import Container

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor, DshSessionRef
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.kinds.engram import (
    ENGRAM_OWNER,
    EngramEmanation,
    EngramLoop,
    EngramModule,
    engram_name,
)
from ghoshell_moss.ghosts.dolores.emanation.workspace import WorkspaceArbiter
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager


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


def _module(tmp_path: Path) -> EngramModule:
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    (ghost / "notes").mkdir(parents=True, exist_ok=True)
    (project / "pkg").mkdir(parents=True, exist_ok=True)
    return EngramModule(
        meta=EngramEmanation(),
        connection=None,  # type: ignore[arg-type] — no live transport in this file
        context=_ctx(project, ghost),
        mementos=DoloresMementoManager(ghost / ".memento", logger=logging.getLogger("test")),
        arbiter=WorkspaceArbiter(),
        container=Container(),
    )


class _FakeSession:
    """A one-shot session stand-in: one steer, one anchor, one archive."""

    def __init__(self, answer: str = "the answer from the facts") -> None:
        self.answer = answer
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
        return DshSessionAnchor(session_id="engram-session", turn=1, seq=7)

    async def is_busy(self):
        return False

    async def archive(self):
        self.archived = True


def test_engram_is_the_shipped_declaration():
    from ghoshell_moss.ghosts.dolores.emanation.kinds.engram import engram

    assert isinstance(engram, EngramEmanation)
    assert engram.kind() == "engram"
    assert engram.default_child is True


@pytest.mark.asyncio
async def test_open_registers_a_directory_and_lists_it_in_meta(tmp_path: Path):
    module = _module(tmp_path)
    journal = tmp_path / "project" / ".moss" / "ghost" / "notes"
    try:
        async with module:
            missing_desc = await module.open_engram(".moss/ghost/notes", "")
            assert "needs a description" in missing_desc
            missing_dir = await module.open_engram(".moss/ghost/nope", "nope")
            assert "does not exist" in missing_dir
            home_root = await module.open_engram(".", "the whole project")
            assert "must not be or contain the project home" in home_root

            opened = await module.open_engram(
                ".moss/ghost/notes", "journal — the ego's own body writes",
            )
            name = engram_name(journal, module.context.project_home, module.context.ghost_home)
            assert f"[engram] `{name}` opened" in opened
            again = await module.open_engram(".moss/ghost/notes", "")
            assert "already open" in again
            assert again.count(name) >= 1 or name in again
            # The catalog hint is memory-only and names the field.
            assert "1 field" in module.brief() and name in module.brief()

            meta = await module.describe_engrams()
            assert f"engrams (owner `{ENGRAM_OWNER}`)" in meta
            assert name in meta
            assert str(journal.resolve()) in meta
            assert "journal — the ego's own body writes" in meta
    finally:
        pass


@pytest.mark.asyncio
async def test_read_is_zero_context_read_only_in_the_directory_and_writes_nothing(tmp_path: Path):
    module = _module(tmp_path)
    journal = tmp_path / "project" / ".moss" / "ghost" / "notes"
    try:
        async with module:
            await module.open_engram(".moss/ghost/notes", "journal entry")
            unopened = await module.read("pkg", "what is this?")
            assert "no engram at" in unopened

            receipt = await module.read(".moss/ghost/notes", "what is in this field?")
            assert "read-1" in receipt
            loop = module.pending_loops()["read-1"]
            assert isinstance(loop, EngramLoop)
            assert loop.verb == "read"

            fake = _FakeSession()
            seen: dict = {}

            async def _session(**kwargs):
                seen.update(kwargs)
                return fake

            module.new_emanation_session = _session  # type: ignore[method-assign]
            outputs = []
            await loop.run(
                module, DshSessionAnchor(session_id="ego", turn=1, seq=1), outputs.append,
            )

            # Zero context: fresh conversation; read-only; cwd = the directory; ground renders.
            assert seen["anchor"] is None
            assert seen["writable"] is None
            assert seen["cwd"] == journal.resolve()
            assert seen["workspace"] is None
            assert seen["minimal"] is False
            position = " ".join(seen["position_paragraphs"])
            assert "zero-context" in position and "read-only" in position
            assert fake.archived is True
            assert fake.inputs is not None
            assert fake.inputs[0].to_content_string().find("what is in this field?") >= 0

            assert len(outputs) == 1
            answer = outputs[0].messages[0]
            assert answer.meta.tag == "engram_answer"
            assert answer.meta.attributes["verb"] == "read"
            assert answer.meta.attributes["engram"]
            assert "coord" not in answer.meta.attributes
            assert "the answer from the facts" in answer.to_content_string()

        owner = module.mementos.get(ENGRAM_OWNER)
        branch = await owner.aget_branch(
            engram_name(journal, module.context.project_home, module.context.ghost_home),
        )
        commits = await branch.acommits()
        # A read records nothing on the line.
        assert len(commits) == 0
    finally:
        pass


@pytest.mark.asyncio
async def test_read_session_payload_keeps_the_directory_cwd_and_runs_unconfined(tmp_path: Path):
    module = _module(tmp_path)
    journal = tmp_path / "project" / ".moss" / "ghost" / "notes"
    async with module:
        session = await module.new_emanation_session(
            name="read-1",
            description="engram read",
            position_paragraphs=["zero-context"],
            cwd=journal,
            writable=None,
            minimal=False,
        )
        payload = session.create_payload("the instruction")
    assert payload["project_home"] == str(journal.resolve())
    assert payload["permission"] == "danger-full-access"


@pytest.mark.asyncio
async def test_write_forks_the_ego_edge_and_records_the_update(tmp_path: Path):
    module = _module(tmp_path)
    journal = tmp_path / "project" / ".moss" / "ghost" / "notes"
    try:
        async with module:
            await module.open_engram(".moss/ghost/notes", "journal entry")
            receipt = await module.write(".moss/ghost/notes", "add today's entry")
            assert "write-1" in receipt
            loop = module.pending_loops()["write-1"]
            assert isinstance(loop, EngramLoop)
            assert loop.verb == "write"
            assert loop.wait_ego_edge is True
            assert module.arbiter.holder_of(journal) == "engram/write-1"

            fake = _FakeSession("wrote the entry")
            seen: dict = {}

            async def _session(**kwargs):
                seen.update(kwargs)
                return fake

            module.new_emanation_session = _session  # type: ignore[method-assign]
            ego_anchor = DshSessionAnchor(session_id="ego-session", turn=3, seq=9)
            outputs = []
            await loop.run(module, ego_anchor, outputs.append)

            # The default write forks the ego edge; writable = the directory; cwd = the dir.
            assert seen["anchor"] == ego_anchor
            assert seen["writable"] == journal.resolve()
            assert seen["cwd"] == journal.resolve()
            assert seen["workspace"] is None
            position = " ".join(seen["position_paragraphs"])
            assert "engram write" in position.lower() and "journal entry" in position
            assert fake.archived is True
            # The claim is released when the run ends.
            assert module.arbiter.holder_of(journal) is None

            assert len(outputs) == 1
            answer = outputs[0].messages[0]
            assert answer.meta.tag == "engram_answer"
            assert answer.meta.attributes["verb"] == "write"
            assert answer.meta.attributes["coord"]

        owner = module.mementos.get(ENGRAM_OWNER)
        branch = await owner.aget_branch(
            engram_name(journal, module.context.project_home, module.context.ghost_home),
        )
        commits = await branch.acommits()
        assert len(commits) == 1
        view = await owner.aresolve_commit(f"{branch.index}-{commits[-1].seq}")
        assert view is not None and view.note is not None
        message = view.note.message or ""
        assert message.startswith("write(ego): add today's entry")
        assert f"path: {journal.resolve()}" in message
        assert "answer: wrote the entry" in message
    finally:
        pass


@pytest.mark.asyncio
async def test_write_accepts_an_explicit_anchor_and_a_fresh_empty_anchor(tmp_path: Path):
    module = _module(tmp_path)
    journal = tmp_path / "project" / ".moss" / "ghost" / "notes"
    try:
        async with module:
            await module.open_engram(".moss/ghost/notes", "journal entry")
            name = engram_name(journal, module.context.project_home, module.context.ghost_home)
            control = module.control_for(name)
            ref = await control.commit(
                "seed",
                anchor=DshSessionRef(
                    session_id="seed-session", start_turn=0, end_turn=1, end_seq=2,
                ),
            )
            assert ref is not None
            index = await control.branch_index()
            bad = await module.write(".moss/ghost/notes", "x", anchor="nope/1-1")
            assert "does not resolve" in bad

            receipt = await module.write(
                ".moss/ghost/notes", "update from the seed", anchor=f"engram/{index}-{ref.seq}",
            )
            assert "write" in receipt
            loop = module.pending_loops()["write-1"]
            assert loop.wait_ego_edge is False

            fake = _FakeSession("seeded")
            seen: dict = {}

            async def _session(**kwargs):
                seen.update(kwargs)
                return fake

            module.new_emanation_session = _session  # type: ignore[method-assign]
            outputs = []
            await loop.run(
                module, DshSessionAnchor(session_id="ego", turn=1, seq=1), outputs.append,
            )
            assert seen["anchor"] is not None
            assert seen["anchor"].session_id == "seed-session"

            fresh = await module.write(".moss/ghost/notes", "fresh update", anchor="")
            assert "write" in fresh
            fresh_loop = module.pending_loops()["write-2"]
            assert fresh_loop.wait_ego_edge is False
            seen.clear()

            await fresh_loop.run(
                module, DshSessionAnchor(session_id="ego", turn=1, seq=1), outputs.append,
            )
            assert seen["anchor"] is None
    finally:
        pass


@pytest.mark.asyncio
async def test_boot_opens_the_ghost_home_default_fields(tmp_path: Path):
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    for rel in ("people", "world", "existence"):
        (ghost / rel).mkdir(parents=True, exist_ok=True)
    (ghost / "people" / "GROUND.md").write_text(
        "---\nname: people\ndescription: 我认识的人 — 每人一个目录\n---\n\nbody\n",
        encoding="utf-8",
    )
    module = EngramModule(
        meta=EngramEmanation(),
        connection=None,  # type: ignore[arg-type] — no live transport in this file
        context=_ctx(project, ghost),
        mementos=DoloresMementoManager(ghost / ".memento", logger=logging.getLogger("test")),
        arbiter=WorkspaceArbiter(),
        container=Container(),
    )
    async with module:
        assert "2 field" in module.brief()
        meta = await module.describe_engrams()
        assert "我认识的人 — 每人一个目录" in meta
        assert engram_name(ghost / "people", project, ghost) in meta
        # existence is not an engram field — a directory without a declared default stays unopened
        assert engram_name(ghost / "existence", project, ghost) not in meta
        # a directory that does not exist is not opened
        assert engram_name(ghost / "unrelated", project, ghost) not in meta

    # reopening is idempotent — no duplicate branch, the same two fields
    async with module:
        assert "2 field" in module.brief()
