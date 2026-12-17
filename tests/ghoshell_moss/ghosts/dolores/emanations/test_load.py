"""Runtime emanation loading — the spec, the reload, and an incremental replace.

The promise is narrow and testable without a dsh: one string names a declaration, the module
is reloaded before it is read, an import/build failure leaves the old kind alone, and a real
replacement closes the old module and gives the new channel a revision. The live command's
receipt is covered through the manager's `load_spec`; the ego's mount is the channel tree's
own contract.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationMeta
from ghoshell_moss.ghosts.dolores.emanation.load import (
    load_emanation_metas,
    parse_emanation_load_spec,
)
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationsConfig

from _emanations_support import (
    BrokenMeta,
    GatedLoop,
    OtherMeta,
    ProbeMeta,
    new_manager,
)


# ── the spec ───────────────────────────────────────────────────────────────


def test_a_bare_module_is_a_scan():
    spec = parse_emanation_load_spec("DOLORES.emanations.explorer")

    assert spec.module == "DOLORES.emanations.explorer"
    assert spec.scan is True
    assert spec.attr == ""


def test_a_class_path_and_literal_kwargs_are_one_spec():
    spec = parse_emanation_load_spec(
        "DOLORES.emanations.explorer:ExplorerEmanation(description='x', default_child=True)"
    )

    assert spec.module == "DOLORES.emanations.explorer"
    assert spec.attr == "ExplorerEmanation"
    assert spec.kwargs == {"description": "x", "default_child": True}
    assert spec.scan is False


def test_a_malformed_spec_is_refused_not_guessed():
    for text in ("", "not a module", "m:", "m:C(", "m:C(a=1, 2)", "m:C(**{'a': 1})"):
        with pytest.raises(ValueError):
            parse_emanation_load_spec(text)


# ── the loader ─────────────────────────────────────────────────────────────


def _temp_module(tmp_path: Path, description: str = "a temp kind") -> str:
    name = f"temp_emanation_{abs(hash(tmp_path))}"
    module_dir = tmp_path / "mods"
    module_dir.mkdir(exist_ok=True)
    (module_dir / f"{name}.py").write_text(
        "from pydantic import Field\n"
        "from _emanations_support import ProbeModule\n"
        "from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationMeta\n"
        "\n"
        "\n"
        "class TempEmanation(EmanationMeta):\n"
        f"    description: str = Field(default={description!r})\n"
        "    ego_instruction: str = Field(default='use it')\n"
        "\n"
        "    def factory(self, container):\n"
        "        return ProbeModule(meta=self, connection=None, context=None)\n"
        "\n"
        "\n"
        "temp = TempEmanation()\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(module_dir))
    return name


def _drop_module(name: str) -> None:
    sys.modules.pop(name, None)


def test_the_loader_scans_module_level_instances(tmp_path: Path):
    name = _temp_module(tmp_path)
    try:
        metas = load_emanation_metas(parse_emanation_load_spec(name))
        assert [meta.kind() for meta in metas] == ["temp"]
        assert metas[0].description == "a temp kind"
    finally:
        _drop_module(name)
        sys.path.remove(str(tmp_path / "mods"))


def test_the_loader_builds_a_class_with_kwargs(tmp_path: Path):
    name = _temp_module(tmp_path)
    try:
        metas = load_emanation_metas(
            parse_emanation_load_spec(f"{name}:TempEmanation(description='changed')")
        )
        assert metas[0].description == "changed"
    finally:
        _drop_module(name)
        sys.path.remove(str(tmp_path / "mods"))


def test_loading_reloads_the_module_so_the_edit_is_the_install(tmp_path: Path):
    name = _temp_module(tmp_path, "before")
    module_path = tmp_path / "mods" / f"{name}.py"
    try:
        first = load_emanation_metas(parse_emanation_load_spec(name))
        assert first[0].description == "before"

        module_path.write_text(
            module_path.read_text(encoding="utf-8").replace("before", "after"),
            encoding="utf-8",
        )
        # The source mtime is the bytecode cache key; push it forward so this write is seen.
        later = time.time() + 1
        os.utime(module_path, (later, later))
        second = load_emanation_metas(parse_emanation_load_spec(name))
        assert second[0].description == "after"
    finally:
        _drop_module(name)
        sys.path.remove(str(tmp_path / "mods"))


def test_an_instance_cannot_take_kwargs(tmp_path: Path):
    name = _temp_module(tmp_path)
    try:
        with pytest.raises(ValueError, match="instance cannot take kwargs"):
            load_emanation_metas(
                parse_emanation_load_spec(f"{name}:temp(description='x')")
            )
    finally:
        _drop_module(name)
        sys.path.remove(str(tmp_path / "mods"))


# ── the manager: add, replace, fail, filter ───────────────────────────────


@pytest.mark.asyncio
async def test_set_meta_adds_one_kind_without_a_full_rebuild():
    manager = new_manager()
    await manager.set_metas(ProbeMeta())
    before = manager.modules()["probe"]

    receipt = await manager.set_meta(OtherMeta())

    assert "loaded" in receipt
    assert "other" in manager.modules()
    assert manager.modules()["probe"] is before
    await manager.mount("probe")
    await manager.mount("other")
    assert set(manager.as_ego_channel().virtual_children()) == {"probe", "other"}


@pytest.mark.asyncio
async def test_set_meta_replaces_a_kind_with_a_fresh_channel():
    manager = new_manager()
    await manager.set_meta(ProbeMeta())
    first = manager.modules()["probe"]
    old_id = first.as_ego_channel().id()

    receipt = await manager.set_meta(ProbeMeta(description="a replacement"))

    assert "reloaded" in receipt
    replaced = manager.modules()["probe"]
    assert replaced is not first
    assert replaced.as_ego_channel().id() != old_id


@pytest.mark.asyncio
async def test_a_failed_build_keeps_the_old_kind_in_place():
    manager = new_manager()
    await manager.set_meta(ProbeMeta())
    old = manager.modules()["probe"]

    receipt = await manager.set_meta(BrokenMeta())

    assert "not loaded" in receipt
    assert manager.modules()["probe"] is old


@pytest.mark.asyncio
async def test_a_filtered_kind_is_refused_without_touching_the_registry():
    manager = new_manager(EmanationsConfig(blacklist=["other"]))
    receipt = await manager.set_meta(OtherMeta())

    assert "filtered out" in receipt
    assert "other" not in manager.modules()


@pytest.mark.asyncio
async def test_replacing_a_live_kind_stops_its_runs():
    manager = new_manager()
    await manager.__aenter__()
    await manager.set_meta(ProbeMeta())
    module = manager.modules()["probe"]
    loop = GatedLoop(depend_next_ego_step=False)
    await module.add(loop)
    assert module.running_loops()

    receipt = await manager.set_meta(ProbeMeta(description="fixed"))

    assert "stopped 1 run" in receipt
    assert manager.modules()["probe"] is not module


@pytest.mark.asyncio
async def test_the_root_channel_exposes_load_and_all_kinds_are_gated():
    manager = new_manager()
    await manager.set_metas(ProbeMeta(), OtherMeta())
    await manager.mount("probe")
    await manager.mount("other")
    channel = manager.as_ego_channel()

    assert "load" in channel.build.own_commands()
    assert set(channel.children()) == set()
    assert set(channel.virtual_children()) == {"probe", "other"}


@pytest.mark.asyncio
async def test_load_spec_registers_a_kind_from_the_code_space(tmp_path: Path):
    name = _temp_module(tmp_path)
    try:
        manager = new_manager()
        receipt = await manager.load_spec(name)
        assert "loaded `temp`" in receipt
        assert "temp" in manager.modules()
    finally:
        _drop_module(name)
        sys.path.remove(str(tmp_path / "mods"))


def test_emanation_meta_is_a_cap():
    assert issubclass(EmanationMeta, CAP)
    from ghoshell_moss.ghosts.dolores.caps import EmanationMeta as exported

    assert exported is EmanationMeta
