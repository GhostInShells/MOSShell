"""The assistant kind without a live dsh: group binding, line/prompt, attach/detach, residency."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import pytest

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
            return dict(self._proxies)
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
async def test_attach_and_detach_edit_group_membership(tmp_path: Path):
    module = _module(tmp_path)
    net = module._container._matrix._net  # type: ignore[attr-defined]
    async with module:
        await module.create("chess", "下棋助手", "陪你下五子棋")
        assert net.groups.get("assistant/chess", set()) == set()

        await module.attach("chess", "file_editor")
        assert net.groups["assistant/chess"] == {_EDITOR_PROXY}

        await module.detach("chess", "file_editor")
        assert net.groups["assistant/chess"] == set()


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
