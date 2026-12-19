"""The ``Dolores`` object itself — construction, instruction, memory, composition.

Answers: what a Dolores *is* before it starts thinking. The ego is elsewhere
(``test_ego.py``); this file stops at the shell the ego runs on.
"""

import asyncio
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghoshell_moss.core.blueprint.ghost import Ghost
from ghoshell_moss.core.blueprint.moment import Echoes
from ghoshell_moss.core.session.mock_session import MockSession

from ._support import _dolores, _dolores_meta, _ego as _make_ego, _OfflineConnection

class TestDolores:
    def test_is_ghost_abc(self):
        assert isinstance(_dolores(), Ghost)

    def test_lifecycle_no_error(self):
        ghost = _dolores()

        async def run():
            async with ghost:
                pass

        asyncio.run(run())

    def test_dsh_launcher_raises_before_start(self):
        ghost = _dolores()
        with pytest.raises(RuntimeError):
            ghost.dsh_launcher

    def test_no_dsh_launch_without_matrix(self):
        ghost = _dolores(home=None, session=MockSession())

        async def run():
            async with ghost:
                pass

        asyncio.run(run())
        # 无 matrix → 不拉起 dsh, launcher 保持 None.
        assert ghost._dsh_launcher is None
        with pytest.raises(RuntimeError):
            ghost.dsh_launcher


class TestDoloresArticulate:
    def test_think_requires_entered_lifecycle(self):
        """A ghost that was never entered has no ego — fail fast, do not yield a fake logos."""
        ghost = _dolores()

        async def collect():
            return [delta async for delta in ghost.think(None)]

        with pytest.raises(RuntimeError, match="not entered"):
            asyncio.run(collect())


class TestDoloresInstruction:
    def test_system_prompt_derives_two_meta_segments(self):
        """system_prompt = 原型元信息 + 身份描述, 从结构化 meta 派生, 无 baseline 时不含 baseline."""
        meta = _dolores_meta()
        text = _dolores(meta=meta).system_prompt()
        assert "prototype: Dolores" in text
        assert f"version: {meta.VERSION}" in text
        assert "name: dolores" in text
        assert "description:" in text

    def test_system_prompt_injects_the_three_home_paths(self):
        """interaction protocol 的三条 workspace 路径由 runtime 填进 prompts."""
        ghost = _dolores()
        text = ghost.system_prompt()
        assert "# The Inception for You" in text
        assert "# Interaction Protocol" in text
        assert f"ghost home: {ghost.home()}" in text
        assert "project home: " in text
        assert "mode home: " in text

    def test_system_prompt_reads_the_ghost_prompt_file_and_falls_back_on_a_broken_edit(
        self, tmp_path: Path,
    ):
        """prompt 文件归 ghost: 编辑进 instruction; 改坏 slot 回落 seed, 不拦启动."""
        from ghoshell_moss.ghosts.dolores.mindset.prompter import DefaultPrompterKeys

        from ._support import _install_prompt_manager

        ghost = _dolores(home=tmp_path)
        manager = _install_prompt_manager(ghost, tmp_path)

        manager.path_of(DefaultPrompterKeys.INCEPTION).write_text(
            "GHOST EDITED INCEPTION", encoding="utf-8"
        )
        assert "GHOST EDITED INCEPTION" in ghost.system_prompt()

        manager.path_of(DefaultPrompterKeys.INCEPTION).write_text(
            "broken {{not_a_slot}}", encoding="utf-8"
        )
        assert "# The Inception for You" in ghost.system_prompt()

    @pytest.mark.asyncio
    async def test_ground_instruction_renders_held_ground(self, tmp_path: Path):
        """home 存在 → stubs 同步落 GROUND.md, __aenter__ 打开 root ground, 渲染非空."""
        ghost = _dolores(home=tmp_path)
        async with ghost:
            text = await ghost.ground_instruction()
            assert text is not None
            assert text.strip() != ""


class TestGhostTopology:
    """The two interfaces a re-entrant session or another body builds its context from."""

    def test_instruction_is_a_first_class_ghost_interface(self):
        ghost = _dolores()
        assert ghost.instruction() == ghost.system_prompt()

    def test_memories_returns_the_public_container_not_a_private_copy(self):
        ghost = _dolores()
        assert ghost.memories() == []


class TestDoloresMemoriesFromHome:
    """Dolores.memories — ground 渲染为第一条存在主义记忆."""

    @pytest.fixture(autouse=True)
    def _no_code_space(self, monkeypatch):
        """Pin the cap block off: the code space is located by importing a module, so
        whatever another test left in ``sys.modules`` must not decide this answer."""
        from ghoshell_moss.core.codex import cap as cap_module

        monkeypatch.setattr(cap_module, "memory_block", lambda *args, **kwargs: "")

    @pytest.mark.asyncio
    async def test_memories_empty_without_home(self):
        """无 home → 无 ground 渲染, memories 返回空."""
        ghost = _dolores()
        async with ghost:
            assert ghost.memories() == []

    @pytest.mark.asyncio
    async def test_ground_is_content_for_the_instruction_not_the_memory(self, tmp_path: Path):
        """home 存在 → ground 渲染进 instruction; memory 里不再重复一份."""
        ghost = _dolores(home=tmp_path)
        async with ghost:
            assert ghost.memories() == []
            prompt = ghost.system_prompt()
            assert "<!-- ground: ghost home -->" in prompt
            assert ghost._ground_text and ghost._ground_text.strip() in prompt


class TestDoloresMemories:
    @pytest.mark.asyncio
    async def test_returns_single_memory_container_with_journal(self):
        ghost = _dolores()
        ghost._journal = _FakeJournal(
            '<journal at="2026-11-19"><day date="2026-11-19">today</day></journal>'
        )
        # 渲染是异步的: refresh 写缓存, memories() 只读.
        await ghost.refresh_memory()

        memories = ghost.memories()

        assert len(memories) == 1
        text = memories[0].to_content_string()
        assert "<memory" in text
        # 快照要带"它成形于哪一刻" —— 绝对锚, UTC, 秒精度
        assert re.search(r'<memory instanced_at="\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"', text)
        assert "<journal" in text and "today" in text
        assert "<memento" not in text

    def test_returns_empty_when_nothing_to_remember(self):
        ghost = _dolores()
        assert ghost.memories() == []

    @pytest.mark.asyncio
    async def test_cap_block_rides_the_same_memory_container(self, monkeypatch):
        """`code_as_prompt` is a second child of <memory>, not a channel."""
        from ghoshell_moss.core.codex import cap as cap_module

        ghost = _dolores()
        ghost._journal = _FakeJournal(
            '<journal at="2026-11-19"><day date="2026-11-19">today</day></journal>'
        )
        monkeypatch.setattr(
            cap_module,
            "memory_block",
            lambda *args, **kwargs: '<code_as_prompt cli="moss codex cap">face</code_as_prompt>',
        )
        await ghost.refresh_memory()

        text = ghost.memories()[0].to_content_string()
        assert "<journal" in text
        assert '<code_as_prompt cli="moss codex cap">face</code_as_prompt>' in text


class _FakeJournal:
    def __init__(self, text: str):
        self._text = text

    async def render(self, at=None) -> str:
        return self._text


class TestBuildChannel:
    @pytest.mark.asyncio
    async def test_ghost_home_ground_is_not_an_organ(self, tmp_path: Path):
        """认知场不是器官: ghost home 的场渲染进 instruction, 不挂 channel (ground 重做 D12)."""
        from ghoshell_moss.ghosts.dolores.channel import new_ghost_channel

        chan = new_ghost_channel()
        async with chan.bootstrap() as runtime:
            await runtime.refresh_metas()
            names = {m.name for m in runtime.metas().values()}
            assert "ground" not in names

    @pytest.mark.asyncio
    async def test_model_organ_mounts_and_its_identity_rides_the_ghost_notice(self, tmp_path: Path):
        """ghost.model 挂上来, 当前模型走 ghost 根的 named notice (变才重发)."""
        from ghoshell_moss.ghosts.dolores.channel import new_ghost_channel
        from ghoshell_moss.ghosts.dolores.model_channel import (
            ModelOrgan,
            identity_text,
            new_model_channel,
        )

        organ = ModelOrgan(
            read_catalog=self._empty_catalog,
            read_identity=lambda: ("deepseek-official", "deepseek-flash", "low"),
            declare=lambda provider, model, effort: f"declared {provider}/{model}",
        )
        chan = new_ghost_channel(
            notices=lambda: {"model": identity_text(organ.read_identity())}
        )
        chan.import_channels(new_model_channel(organ))
        async with chan.bootstrap() as runtime:
            await runtime.refresh_metas()
            metas = {m.name: m for m in runtime.metas().values()}
        assert "model" in metas
        ghost_meta = metas["ghost"]
        assert ghost_meta.named_notices["model"] == "deepseek-official/deepseek-flash · thinking low"

    @pytest.mark.asyncio
    async def test_no_model_organ_means_no_model_channel(self, tmp_path: Path):
        """没有后端就不挂这个器官 —— 挂一个只会答"做不了"的命令是在骗模型."""
        from ghoshell_moss.ghosts.dolores.channel import new_ghost_channel

        chan = new_ghost_channel()
        async with chan.bootstrap() as runtime:
            await runtime.refresh_metas()
            metas = {m.name: m for m in runtime.metas().values()}
        assert "model" not in metas
        assert "model" not in metas["ghost"].named_notices

    @staticmethod
    async def _empty_catalog():
        from ghoshell_moss.deepseek_harness.v0_2_0 import ModelCatalog

        return ModelCatalog()

    def test_catalog_renders_models_with_their_own_depth_ladder(self):
        """目录文本按 provider 分组, 每个模型带自己的档位表 —— 换模型前先看见它能想多深."""
        from ghoshell_moss.deepseek_harness.v0_2_0 import (
            ModelCatalog,
            ModelCatalogModel,
            ModelProviderGroup,
            ModelReasoning,
            ModelReasoningEffort,
        )

        from ghoshell_moss.ghosts.dolores.model_channel import _catalog_text

        catalog = ModelCatalog(
            groups=[
                ModelProviderGroup(
                    id="deepseek-official",
                    name="DeepSeek",
                    models=[
                        ModelCatalogModel(
                            id="deepseek-flash",
                            name="DeepSeek-V41-Flash",
                            reasoning=ModelReasoning(
                                efforts=[ModelReasoningEffort(id="off"), ModelReasoningEffort(id="max")],
                                defaultEffort="off",
                            ),
                        )
                    ],
                )
            ],
            routableProviders=["deepseek-official"],
        )
        text = _catalog_text(catalog)
        assert "deepseek-official" in text
        assert "deepseek-flash" in text
        assert "off/max" in text
        assert "default off" in text


class TestDoloresMomentPayload:
    """DoloresEgo 的 moment 映射 — context (inject) + inputs (steer) 两条 message."""

    def _ego(self):
        return _make_ego(launcher=None)

    def test_moment_payload_splits_context_and_inputs(self):
        from ghoshell_moss.core.blueprint.moment import Echoes, Moment
        from ghoshell_moss.message import Message

        moment = Moment(
            previous=Echoes(messages=[Message.new().with_content("echo")]),
            inputs={"test": [Message.new().with_content("percept")]},
            hint="hint text",
            command_logos="cmd!",
        )
        payload = self._ego()._moment_payload(moment, "0-1")
        assert payload["moment_id"] == "0-1"
        context_text = "".join(c["text"] for c in payload["context"] if c.get("type") == "text")
        inputs_text = "".join(c["text"] for c in payload["inputs"] if c.get("type") == "text")
        # context: echoes + executing (cmd!), 排除 percept/hint.
        assert "echo" in context_text and "cmd!" in context_text
        assert "percept" not in context_text and "hint text" not in context_text
        # inputs: percept 平铺 + hint (hint 排后).
        assert "percept" in inputs_text and "hint text" in inputs_text
        assert inputs_text.index("percept") < inputs_text.index("hint text")

    def test_moment_payload_empty_when_no_context_or_inputs(self):
        from ghoshell_moss.core.blueprint.moment import Moment

        payload = self._ego()._moment_payload(Moment(), "0-0")
        assert payload["context"] == []
        assert payload["inputs"] == []

    def test_moment_payload_carries_both_slots(self):
        """一条 moment 投递必须同时带 context 与 inputs —— 少一半就是一次静默丢字.

        病根: ``observe()`` 把挂起的 percepts 抽干塞进它产出的 moment, 而投递走哪条路由别人决定.
        所以任何一条路只要结构上不带 inputs, 就会把已消费的文字蒸发 (D13 的 buffered 语音)。
        """
        from ghoshell_moss.core.blueprint.moment import Echoes, Moment
        from ghoshell_moss.message import Message

        moment = Moment(
            previous=Echoes(messages=[Message.new().with_content("echo")]),
            inputs={"test": [Message.new().with_content("percept")]},
        )
        payload = self._ego().moment_payload(moment, "0-1")
        assert payload["moment_id"] == "0-1"
        context_text = "".join(c["text"] for c in payload["context"] if c.get("type") == "text")
        assert "echo" in context_text
        inputs_text = "".join(c["text"] for c in payload["inputs"] if c.get("type") == "text")
        assert "percept" in inputs_text

    def test_moment_payload_carries_the_role_slot_too(self):
        """role 分类的投递也要出现在载荷里, 而且在它自己的槽 (percepts), 不在 inputs.

        病根与上一条同型, 只是换了一个槽: 槽位由发送方给的 role 决定 (空 → inputs,
        非空 → percepts[role]), 而一帧走哪条投递路由由仲裁结果决定 (initial → enter,
        queued → push). 于是任何一条路由只要结构上少读一个槽, 走那个槽的投递就在那一条
        路上蒸发 —— 2026-11-16 的 mind 投递正是如此: 同一种投递, initial 帧全丢,
        queued 帧全到.
        """
        from ghoshell_moss.core.blueprint.moment import Echoes, Moment
        from ghoshell_moss.message import Message

        moment = Moment(
            previous=Echoes(messages=[Message.new().with_content("echo")]),
            inputs={"test": [Message.new().with_content("said")]},
            percepts={"mind": {"m-1": [Message.new().with_content("delivery")]}},
        )
        payload = self._ego().moment_payload(moment, "0-1")
        context_text = "".join(c["text"] for c in payload["context"] if c.get("type") == "text")
        inputs_text = "".join(c["text"] for c in payload["inputs"] if c.get("type") == "text")
        percepts_text = "".join(c["text"] for c in payload["percepts"] if c.get("type") == "text")
        assert "echo" in context_text
        assert "said" in inputs_text and "delivery" not in inputs_text
        assert "delivery" in percepts_text and "said" not in percepts_text

    def test_moment_payload_empty_when_no_content(self):
        from ghoshell_moss.core.blueprint.moment import Moment

        payload = self._ego().moment_payload(Moment(), "0-0")
        assert payload["context"] == []
        assert payload["inputs"] == []


class TestDoloresEpochPayload:
    """DoloresEgo 的 epoch 槽位 — <cognition_epoch> 容器 (memento + supplement + baseline), epoch 变更时才返回."""

    def _ego(self):
        return _make_ego(launcher=None)

    def _thinking(self, epoch):
        class _Observer:
            @property
            def epoch(self):
                return epoch

        class _Thinking:
            def __init__(self, observer):
                self.observer = observer

        return _Thinking(_Observer())

    def test_epoch_payload_renders_epoch_container(self):
        from ghoshell_moss.core.blueprint.moment import Epoch
        from ghoshell_moss.message import Message

        epoch = Epoch(
            id="e1",
            index=1,
            # 故意逆序注册: 桶间无序, 渲染者按 key 排序, 注册顺序不该泄漏到线上字节.
            context={
                "supplement": [Message.new(tag="supplement").with_content("past")],
                "memento": [Message.new(tag="memento").with_content("trail")],
            },
            baseline={"facade": "channel tree"},
        )
        opening = self._ego()._epoch_payload(self._thinking(epoch))
        assert opening is not None
        position = "".join(c["text"] for c in opening.position if c.get("type") == "text")
        assert "<session-position" in position
        assert 'address="ego"' in position
        assert 'ghost=' not in position
        assert opening.memory == []
        text = "".join(
            c["text"]
            for c in [*opening.position, *opening.memory, *opening.epoch]
            if c.get("type") == "text"
        )
        assert "<cognition_epoch" in text
        assert 'index="1"' in text
        assert "<memento>" in text
        assert "trail" in text
        assert "<supplement>" in text
        assert "past" in text
        assert "<baseline>" in text
        assert "<facade>" in text
        assert "channel tree" in text
        assert text.index("<memento>") < text.index("<supplement>") < text.index("<baseline>")

    def test_epoch_payload_none_when_epoch_unchanged(self):
        from ghoshell_moss.core.blueprint.moment import Epoch

        ego = self._ego()
        epoch = Epoch(id="e1", index=1, context={}, baseline={})
        opening = ego._epoch_payload(self._thinking(epoch))
        assert opening is not None and opening.epoch == []
        assert opening.position, "the position is the first part of an epoch opening"
        # Already-delivered epoch → None (unchanged).
        ego._moment_epoch = "e1"
        epoch2 = Epoch(id="e1", index=1, context={}, baseline={})
        assert ego._epoch_payload(self._thinking(epoch2)) is None


class TestProductionLifecycleIntegrity:
    """The mock replaces ``_enter_lifecycle``; nothing above reads the real one.

    A name the production method loads but its module never binds is a ``NameError`` at
    boot — invisible to every test here, because they all run ``DoloresMock``. This gate
    reads the real code objects instead of executing them.
    """

    def test_every_global_in_runtime_module_resolves(self):
        import builtins
        import dis
        import types

        from ghoshell_moss.ghosts.dolores import _runtime

        def functions():
            for obj in vars(_runtime).values():
                if isinstance(obj, types.FunctionType) and obj.__module__ == _runtime.__name__:
                    yield obj
                elif isinstance(obj, type) and obj.__module__ == _runtime.__name__:
                    for member in vars(obj).values():
                        if isinstance(member, (staticmethod, classmethod)):
                            member = member.__func__
                        if isinstance(member, types.FunctionType) and member.__module__ == _runtime.__name__:
                            yield member

        module_file = _runtime.__file__

        def codes(code):
            # A decorator (e.g. @asynccontextmanager) carries its own helper code object as a
            # const; only code compiled from this module's source is ours to check.
            if code.co_filename != module_file:
                return
            yield code
            for const in code.co_consts:
                if isinstance(const, types.CodeType):
                    yield from codes(const)

        missing = []
        for function in functions():
            for code in codes(function.__code__):
                for instruction in dis.get_instructions(code):
                    if instruction.opname != "LOAD_GLOBAL":
                        continue
                    name = str(instruction.argval)
                    if name.startswith("__"):
                        continue
                    if hasattr(builtins, name) or hasattr(_runtime, name):
                        continue
                    line = instruction.positions.lineno if instruction.positions else None
                    missing.append(f"{code.co_name}:{line} loads {name!r}")
        assert not missing, "names loaded but never bound in the module: " + "; ".join(missing)
