import asyncio
from collections.abc import AsyncIterable

import pytest

from ghoshell_moss.core.concepts.command import PyCommand, CommandWrapper


async def foo(a: int, b: str = "hello") -> int:
    return a + len(b)


foo_itf_expect = """
async def foo(a: int, b: str = 'hello') -> int:
""".strip()


def test_pycommand_baseline():
    expect = foo_itf_expect

    command = PyCommand(foo)

    async def main():
        v = await command(1, b="world")
        assert v == 6

        meta = command.meta()
        assert meta.name == "foo"
        assert meta.delta_arg is None
        assert meta.available
        assert meta.interface == expect

    asyncio.run(main())


@pytest.mark.asyncio
async def test_pycommand_rename():
    command = PyCommand(foo, name="bar")
    meta = command.meta()
    assert meta.name == "bar"
    assert meta.interface == foo_itf_expect.replace("foo", "bar")


@pytest.mark.asyncio
async def test_func_with_args_and_kwargs():
    async def bar(a: int, *b: str, c: str, d: int = 1) -> int:
        """example with args and kwargs"""
        return a + len(list(b)) + len(c) + d

    bar_itf_expect = """
async def bar(a: int, *b: str, c: str, d: int = 1) -> int:
    '''
    example with args and kwargs
    '''
""".strip()

    command = PyCommand(bar)
    meta = command.meta()
    assert meta.interface == bar_itf_expect

    # assert the args and kwargs are parsed into kwargs
    args, kwargs = command.parse_kwargs(1, "foo", "bar", c="hello")
    assert args == (1, "foo", "bar")
    assert kwargs == {"c": "hello", "d": 1}
    assert await command(1, "foo", "bar", c="hello") == (1 + 2 + len("hello") + 1)


@pytest.mark.asyncio
async def test_method_command():
    class Foo:
        async def bar(self) -> int:
            return 1

        @classmethod
        async def baz(cls) -> int:
            return 1

    expect_bar = """
async def bar() -> int:
""".strip()
    expect_baz = """
async def baz() -> int:
""".strip()

    bar_cmd = PyCommand(Foo().bar)
    baz_cmd = PyCommand(Foo.baz)
    # the self has been ignored
    bar_meta = bar_cmd.meta()
    assert bar_meta.interface == expect_bar

    # the cls has been ignored
    baz_meta = baz_cmd.meta()
    assert baz_meta.interface == expect_baz

    # and the calling need not pass self or cls
    assert await baz_cmd() == 1
    assert await bar_cmd() == 1


@pytest.mark.asyncio
async def test_delta_args_command():
    async def bar(a: int, b: str = "hello", text__: str = "") -> int:
        return 123

    command = PyCommand(bar)
    meta = command.meta()
    assert meta.name == "bar"
    assert meta.delta_arg == "text__"

    async def baz(a: int, b: str, tokens__: AsyncIterable[str]) -> int:
        return 123

    command = PyCommand(baz)
    meta = command.meta()
    assert meta.name == "baz"
    assert meta.delta_arg == "tokens__"


@pytest.mark.asyncio
async def test_command_rename():
    async def _foo():
        return 123

    command = PyCommand(_foo, name="bar")
    assert command.name() == "bar"
    assert command.meta().name == "bar"

    command = PyCommand(_foo, name="bar", chan="test")
    assert command.name() == "bar"


@pytest.mark.asyncio
async def test_command_with_sync_func():
    def bar():
        return 123

    command = PyCommand(bar)
    assert await command() == 123


@pytest.mark.asyncio
async def test_pydantic_understand_schema():
    from pydantic import validate_call, TypeAdapter

    def bar(b: int):
        return b

    adapter = TypeAdapter(bar)
    assert "properties" in adapter.json_schema()
    command = PyCommand(bar, with_json_schema=True)
    assert command.meta().json_schema is not None


@pytest.mark.asyncio
async def test_command_is_dynamic():
    def is_available() -> bool:
        return True

    def doc() -> str:
        return "doc"

    async def foo() -> int:
        return 123

    command1 = PyCommand(foo, doc=doc)
    assert command1.meta().dynamic

    command2 = PyCommand(foo)
    assert not command2.meta().dynamic

    command3 = PyCommand(foo, comments="comment", doc="doc")
    assert not command3.meta().dynamic

    command4 = PyCommand(foo, comments=doc)
    assert command4.meta().dynamic

    command5 = PyCommand(foo, available=is_available)
    assert command5.meta().dynamic

    command6 = PyCommand(foo, interface=foo)
    assert not command6.meta().dynamic


@pytest.mark.asyncio
async def test_command_refresh_meta():
    expect = "hello"

    def doc() -> str:
        nonlocal expect
        return expect

    async def foo() -> int:
        return 123

    command = PyCommand(foo, doc=doc)
    assert command.meta().description == expect

    expect = "world"
    assert command.meta().description != expect
    command.refresh_meta()
    assert command.meta().description == expect

    wrapped = CommandWrapper.wrap(command)
    assert wrapped.meta().description == expect

    expect = "hello"
    assert wrapped.meta().description != expect
    assert command.meta().description != expect
    command.refresh_meta()
    assert command.meta().description == expect
    # wrapped 没有同步更新? 同步更新了.
    assert wrapped.meta().description == expect


@pytest.mark.asyncio
async def test_pycommand_argument_parser():
    async def foo(val: int) -> int:
        """docstring as help"""
        return val + 123

    command = PyCommand(foo)
    assert 'docstring as help' in command.cli_argument_parser().format_help()
    assert await command.cli("123") == 246
    assert "docstring as help" in await command.cli("--help")


def test_to_raw_result_returns_result_for_always_observe():
    """An always_observe command keeps its return value even though observe=True."""
    from ghoshell_moss.core.concepts.command import CommandTaskResult
    from ghoshell_moss.message import Message

    # always_observe: result is present, messages empty, observe flag is for the interpreter.
    result = CommandTaskResult(result="hello", observe=True)
    assert result.to_raw_result() == "hello"

    # An explicit Observe return: no result, messages carry the content.
    message = Message.new().with_content("observed")
    observed = CommandTaskResult(result=None, observe=True, messages=[message])
    raw = observed.to_raw_result()
    assert getattr(raw, "messages", None) == [message]
