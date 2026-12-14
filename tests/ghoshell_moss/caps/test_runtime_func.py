"""RuntimeFunc — the parser, the reloading loader, and the CAP export."""

from __future__ import annotations

import importlib
import os
import sys
import time
import uuid

import pytest
from ghoshell_container import Container

from ghoshell_moss.caps import RuntimeFunc
from ghoshell_moss.caps.runtime_func import (
    RuntimeFuncSpec,
    load_runtime_func_class,
    parse_runtime_func_spec,
)


def test_runtime_func_is_exported_from_caps():
    from ghoshell_moss.code_as_prompt import CAP

    assert issubclass(RuntimeFunc, CAP)


def test_parse_runtime_func_spec_with_positional_and_keyword_args():
    spec = parse_runtime_func_spec(
        'mod.tasks:Count(1, "a", flag=True, opts={"x": [1, 2]})'
    )
    assert spec.path == "mod.tasks:Count"
    assert spec.args == (1, "a")
    assert spec.kwargs == {"flag": True, "opts": {"x": [1, 2]}}


def test_parse_runtime_func_spec_without_args():
    assert parse_runtime_func_spec("mod.tasks:Count") == RuntimeFuncSpec("mod.tasks:Count")
    assert parse_runtime_func_spec("mod.tasks:Count()") == RuntimeFuncSpec("mod.tasks:Count")


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "mod:Cls(1,",
        "mod:Cls(*args)",
        "mod:Cls(**kwargs)",
        "mod:Cls(x)",
        "mod:Cls(x=name)",
        "mod:Cls(1 + 2)",
    ],
)
def test_parse_runtime_func_spec_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        parse_runtime_func_spec(spec)


def _write_module(tmp_path, module_name: str, body: str) -> None:
    (tmp_path / f"{module_name}.py").write_text(
        "from ghoshell_moss.caps import RuntimeFunc\n\n" + body
    )


@pytest.mark.asyncio
async def test_load_runtime_func_class_reloads_an_already_loaded_module(tmp_path, monkeypatch):
    module_name = f"runtime_func_reload_{uuid.uuid4().hex[:8]}"
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    _write_module(
        tmp_path,
        module_name,
        "class Task(RuntimeFunc):\n"
        "    async def run(self, con):\n"
        "        return 'old'\n",
    )
    try:
        first = load_runtime_func_class(f"{module_name}:Task")
        assert await first().run(Container(name="test")) == "old"

        _write_module(
            tmp_path,
            module_name,
            "class Task(RuntimeFunc):\n"
            "    async def run(self, con):\n"
            "        return 'new'\n",
        )
        # Make sure the bytecode cache sees a changed source.
        changed = time.time() + 2
        os.utime(tmp_path / f"{module_name}.py", (changed, changed))
        importlib.invalidate_caches()

        second = load_runtime_func_class(f"{module_name}:Task")
        assert await second().run(Container(name="test")) == "new"
    finally:
        sys.modules.pop(module_name, None)
        importlib.invalidate_caches()


def test_load_runtime_func_class_requires_a_runtime_func(tmp_path, monkeypatch):
    module_name = f"runtime_func_bad_{uuid.uuid4().hex[:8]}"
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    _write_module(tmp_path, module_name, "class NotAFunc:\n    pass\n")
    try:
        with pytest.raises(TypeError, match="not a RuntimeFunc subclass"):
            load_runtime_func_class(f"{module_name}:NotAFunc")
    finally:
        sys.modules.pop(module_name, None)
        importlib.invalidate_caches()
