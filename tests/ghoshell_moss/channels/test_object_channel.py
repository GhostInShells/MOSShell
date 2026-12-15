"""The object channel — one precise `call` command over a live object.

The tests pin the channel's contract: the object is `self`, the instruction names the
interface's import path (not its source), `inspect` is available, imports/print are not,
sync `call` runs in a worker thread, and the duck-typed ChannelLikeObject feeds
notice/named notice with getattr.
"""

from __future__ import annotations

import asyncio
import threading

import pytest
from ghoshell_common.helpers import generate_import_path

from ghoshell_moss.channels.object_channel import (
    ChannelLikeObject,
    build_object_channel,
    new_object_channel,
)


class CounterAPI:
    """The interface the model reads (an interface_cls example)."""

    def add(self, n: int) -> int: ...

    async def add_async(self, n: int) -> int: ...


class Counter:
    def __init__(self):
        self.value = 0

    def add(self, n: int) -> int:
        self.value += n
        return self.value

    async def add_async(self, n: int) -> int:
        await asyncio.sleep(0)
        self.value += n
        return self.value

    def thread_name(self) -> str:
        return threading.current_thread().name


class NoticedCounter(Counter):
    async def __notice__(self) -> str:
        return f"value={self.value}"

    async def __named_notice__(self) -> dict[str, str]:
        return {"counter": f"value={self.value}"}


def _chan(obj, **kw):
    return new_object_channel("counter", "a counter", obj, **kw)


@pytest.mark.asyncio
async def test_the_channel_exposes_exactly_one_call_command_with_the_interface_import_path():
    chan = _chan(Counter())
    async with chan.bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()

    assert {command.name for command in meta.commands} == {"call"}
    command = next(command for command in meta.commands if command.name == "call")
    assert "self" in command.interface
    assert "async def call" in command.interface
    assert f"Interface: {generate_import_path(Counter)}" in meta.instruction
    assert "class Counter" not in meta.instruction
    # the usage text lives on the `call` command's interface only — not repeated here.
    assert "async def call" not in meta.instruction


@pytest.mark.asyncio
async def test_async_call_returns_the_result():
    obj = Counter()
    async with _chan(obj).bootstrap() as runtime:
        result = await runtime.execute_command(
            "call",
            kwargs={"text__": "async def call(self):\n    return str(await self.add_async(2))\n"},
        )
    assert result == "2"
    assert obj.value == 2


@pytest.mark.asyncio
async def test_sync_call_runs_in_a_worker_thread():
    main_thread = threading.current_thread().name
    async with _chan(Counter()).bootstrap() as runtime:
        result = await runtime.execute_command(
            "call",
            kwargs={"text__": "def call(self):\n    return self.thread_name()\n"},
        )
    assert result != main_thread


@pytest.mark.asyncio
async def test_inspect_is_available_while_import_and_print_are_not():
    async with _chan(Counter()).bootstrap() as runtime:
        available = await runtime.execute_command(
            "call",
            kwargs={"text__": "async def call(self):\n    return str(inspect.isclass(type(self)))\n"},
        )
        imported = await runtime.execute_command(
            "call",
            kwargs={"text__": "import os\nasync def call(self):\n    return os.name\n"},
        )
        printed = await runtime.execute_command(
            "call",
            kwargs={"text__": "async def call(self):\n    print('x')\n    return 'ok'\n"},
        )

    assert available == "True"
    assert "import is not available" in imported
    assert "print" in printed


@pytest.mark.asyncio
async def test_duck_typed_channel_like_object_feeds_notice_and_named_notice():
    obj = NoticedCounter()
    assert ChannelLikeObject not in NoticedCounter.__mro__

    async with _chan(obj).bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()

    assert meta.notice == "value=0"
    assert meta.named_notices == {"counter": "value=0"}


@pytest.mark.asyncio
async def test_interface_cls_sets_the_interface_import_path_not_the_object_class_path():
    async with _chan(Counter(), interface_cls=CounterAPI).bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()

    assert f"Interface: {generate_import_path(CounterAPI)}" in meta.instruction
    assert "class CounterAPI" not in meta.instruction
    assert "add_async" not in meta.instruction


@pytest.mark.asyncio
async def test_build_object_channel_is_an_ioc_factory():
    factory = build_object_channel("counter", "a counter", Counter())
    chan = factory(None)
    async with chan.bootstrap() as runtime:
        result = await runtime.execute_command(
            "call",
            kwargs={"text__": "async def call(self):\n    return str(self.add(1))\n"},
        )
    assert result == "1"


@pytest.mark.asyncio
async def test_errors_are_reported_as_compiled_text():
    async with _chan(Counter()).bootstrap() as runtime:
        missing = await runtime.execute_command(
            "call",
            kwargs={"text__": "async def other(self):\n    return 'x'\n"},
        )
        syntax = await runtime.execute_command(
            "call",
            kwargs={"text__": "async def call(self):\n    return (\n"},
        )
        not_callable = await runtime.execute_command(
            "call",
            kwargs={"text__": "call = 1\n"},
        )
        empty = await runtime.execute_command("call", kwargs={"text__": ""})

    assert "COMPILE ERROR" in missing and "no `call`" in missing
    assert "COMPILE ERROR" in syntax
    assert "COMPILE ERROR" in not_callable and "not callable" in not_callable
    assert "COMPILE ERROR" in empty and "empty" in empty


@pytest.mark.asyncio
async def test_results_are_stringified_and_none_is_empty():
    async with _chan(Counter()).bootstrap() as runtime:
        number = await runtime.execute_command(
            "call",
            kwargs={"text__": "async def call(self):\n    return 42\n"},
        )
        nothing = await runtime.execute_command(
            "call",
            kwargs={"text__": "async def call(self):\n    return None\n"},
        )
    assert number == "42"
    assert nothing == ""
