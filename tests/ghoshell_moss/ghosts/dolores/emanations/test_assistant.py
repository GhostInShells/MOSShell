"""The assistant kind without a live dsh: group binding, line/prompt, regroup, residency."""

from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path

import pytest

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.kinds.assistant import (
    ASSISTANT_OWNER,
    PROMPT_FILE,
    AssistantEmanation,
    AssistantLoop,
    AssistantModule,
    assistant,
    assistant_group,
)
from ghoshell_moss.ghosts.dolores.emanation.workspace import WorkspaceArbiter
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager

_EDITOR_ADDR = "node/file_editor/abc123"
_TERMINAL_ADDR = "node/terminal/def456"
_EDITOR_PROXY = "node_file_editor_abc123"
_TERMINAL_PROXY = "node_terminal_def456"


class _FakeProxy:
    def __init__(self, name: str) -> None:
        self._name = name

    def name(self) -> str:
        return self._name


class _FakeNetwork:
    def __init__(self) -> None:
        self._proxies = {
            _EDITOR_ADDR: _FakeProxy(_EDITOR_PROXY),
            _TERMINAL_ADDR: _FakeProxy(_TERMINAL_PROXY),
        }
        self.groups: dict[str, set[str]] = {}

    def channel_proxies(self, group=None):
        if group is None:
            claimed = set().union(*self.groups.values()) if self.groups else set()
            return {a: p for a, p in self._proxies.items() if p.name() not in claimed}
        wanted = self.groups.get(group, set())
        return {a: p for a, p in self._proxies.items() if p.name() in wanted}

    def create_proxy_group(self, group: str) -> None:
        self.groups.setdefault(group, set())

    def add_to_proxy_group(self, group: str, *names: str) -> None:
        self.groups.setdefault(group, set()).update(names)

    def remove_from_proxy_group(self, group: str, *names: str) -> None:
        self.groups.setdefault(group, set()).difference_update(names)

    def drop_proxy_group(self, group: str) -> None:
        self.groups.pop(group, None)


class _Nodes:
    def __init__(self) -> None:
        self._spawned = {_EDITOR_ADDR: "file_editor", _TERMINAL_ADDR: "terminal"}

    def spawned_nodes(self):
        return dict(self._spawned)


class _FakeMatrix:
    def __init__(self, net: _FakeNetwork) -> None:
        self._net = net
        self.project = type("_Project", (), {"nodes": _Nodes()})()

    async def network(self):
        return self._net


class _FakeContainer:
    """Only what the module reaches for: the Matrix lookup and the MessageBus (absent)."""

    def __init__(self, matrix: _FakeMatrix) -> None:
        self._matrix = matrix

    def get(self, contract):
        from ghoshell_moss.core.blueprint.matrix import Matrix

        return self._matrix if contract is Matrix else None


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


def _module(tmp_path: Path) -> AssistantModule:
    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    project.mkdir(parents=True, exist_ok=True)
    ghost.mkdir(parents=True, exist_ok=True)
    net = _FakeNetwork()
    return AssistantModule(
        meta=AssistantEmanation(),
        connection=None,  # type: ignore[arg-type] — no test opens a transport
        context=_ctx(project, ghost),
        mementos=DoloresMementoManager(ghost / ".memento", logger=logging.getLogger("test")),
        arbiter=WorkspaceArbiter(),
        container=_FakeContainer(_FakeMatrix(net)),
    )


def test_assistant_is_the_shipped_declaration():
    assert isinstance(assistant, AssistantEmanation)
    assert assistant.kind() == "assistant"
    assert assistant.default_child is True


def test_the_group_name_is_derived_from_the_assistant_name():
    assert assistant_group("chess") == "assistant/chess"


@pytest.mark.asyncio
async def test_create_opens_the_line_writes_the_prompt_and_puts_the_node_in_the_group(tmp_path: Path):
    module = _module(tmp_path)
    net = module._container._matrix._net  # type: ignore[attr-defined]
    async with module:
        receipt = await module.create(
            "chess", "下棋助手", "陪你下五子棋", prompt="你是一个围棋助手。", nodes="file_editor",
        )
        assert "assistant/chess" in receipt

        loop = module.live_for("chess")
        assert isinstance(loop, AssistantLoop)
        assert loop.title == "下棋助手"

        # The ego typed the mesh branch alias; the group holds the proxy channel's own name.
        assert net.groups["assistant/chess"] == {_EDITOR_PROXY}
        assert await module.group_members("assistant/chess") == {"file_editor"}

        owner = module.mementos.get(ASSISTANT_OWNER)
        branch = await owner.aget_branch("chess")
        assert branch is not None
        assert (branch.path / PROMPT_FILE).read_text(encoding="utf-8").strip() == "你是一个围棋助手。"


@pytest.mark.asyncio
async def test_regroup_replaces_the_whole_membership(tmp_path: Path):
    module = _module(tmp_path)
    net = module._container._matrix._net  # type: ignore[attr-defined]
    async with module:
        await module.create("chess", "下棋助手", "陪你下五子棋")
        assert net.groups.get("assistant/chess", set()) == set()

        await module.regroup("chess", "file_editor")
        assert net.groups["assistant/chess"] == {_EDITOR_PROXY}
        # The grouped proxy leaves the unclaimed (ego mesh) read.
        assert set(net.channel_proxies()) == {_TERMINAL_ADDR}

        # Regroup replaces the whole set: terminal comes in, file_editor goes back.
        await module.regroup("chess", "terminal")
        assert net.groups["assistant/chess"] == {_TERMINAL_PROXY}
        assert await module.group_members("assistant/chess") == {"terminal"}

        # The already-grouped alias resolves by address even after leaving channel_proxies().
        await module.regroup("chess", "file_editor,terminal")
        assert net.groups["assistant/chess"] == {_EDITOR_PROXY, _TERMINAL_PROXY}

        await module.regroup("chess", "")
        assert net.groups["assistant/chess"] == set()
        assert set(net.channel_proxies()) == {_EDITOR_ADDR, _TERMINAL_ADDR}


@pytest.mark.asyncio
async def test_the_assistant_loop_has_no_wait_ceiling(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
        await module.create("chess", "下棋助手", "陪你下五子棋")
        loop = module.live_for("chess")
        assert loop is not None
        assert math.isinf(loop.ttl)


@pytest.mark.asyncio
async def test_create_requires_a_title_and_a_description(tmp_path: Path):
    module = _module(tmp_path)
    async with module:
        assert "title" in await module.create("chess", "", "陪你下五子棋")
        assert "description" in await module.create("chess", "下棋助手", "")
        assert module.live_for("chess") is None


class _FakeAssistantSession:
    """A resident session stand-in: parks forever, anchors at turn 2, archives on settle."""

    def __init__(self) -> None:
        self.archived = False
        self.waiting = asyncio.Event()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def to_anchor(self):
        return DshSessionAnchor(session_id="assistant-session", turn=2, seq=7)

    async def is_busy(self):
        return False

    async def archive(self):
        self.archived = True

    async def wait_messagebox_hint(self, timeout):
        self.waiting.set()
        await asyncio.sleep(3600)
        return None


@pytest.mark.asyncio
async def test_a_stopped_loop_still_records_the_uncommitted_span(tmp_path: Path):
    """Stopping an assistant ends its conversation — the unrecorded span gets one last anchor."""
    module = _module(tmp_path)
    fake = _FakeAssistantSession()
    module.new_emanation_session = lambda **kwargs: _return(fake)  # type: ignore[method-assign]
    module.assistant_channels = lambda group: []  # type: ignore[method-assign]
    info = AssistantEmanation().new_info("chess", description="下棋助手")
    loop = AssistantLoop(
        info=info,
        title="下棋助手",
        description="陪你下五子棋",
        group=assistant_group("chess"),
        project_home=tmp_path,
        logger=logging.getLogger("test"),
    )
    outputs: list = []
    async with module:
        task = asyncio.create_task(loop.run(module, None, outputs.append))
        await asyncio.wait_for(fake.waiting.wait(), timeout=2.0)
        task.cancel("stopped by test")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert fake.archived is True

    owner = module.mementos.get(ASSISTANT_OWNER)
    branch = await owner.aget_branch("chess")
    assert branch is not None
    commits = await branch.acommits()
    assert len(commits) == 1
    view = await owner.aresolve_commit(f"1-{commits[-1].seq}")
    note = (view.note.message or "") if view is not None and view.note is not None else ""
    assert "session end" in note and "stopped by test" in note


async def _return(value):
    return value
