"""What the `exec` primitive promises: Python running against the live channels.

A script is one blocking command on the main track whose body is plain Python. Its channel
calls are awaited like coroutines — sequential per channel, concurrent across channels — and
the returned string is the command's result. The script's own mistakes come back as that
string, never as a failed command.
"""

from __future__ import annotations

import asyncio

import pytest

from ghoshell_moss.channels.speech_channel import SpeechChannel
from ghoshell_moss.core import PyChannel, new_ctml_shell
from ghoshell_moss.core.speech import MockSpeech


async def _exec_script(script: str, *channels: PyChannel) -> str:
    """Run one `<exec>` on a fresh shell and return the command's result."""
    shell = new_ctml_shell()
    if channels:
        shell.main_channel.import_channels(*channels)
    async with shell:
        async with await shell.interpreter() as interpreter:
            interpreter.feed(f"<exec><![CDATA[\n{script}\n]]></exec>")
            interpreter.commit()
            tasks = await interpreter.wait_tasks()
            task = next(iter(tasks.values()))
            assert task.success(), task.errmsg
            return task.result()


@pytest.mark.asyncio
async def test_a_script_awaits_a_channel_command_and_returns_its_string():
    chan = PyChannel(name="counter")

    @chan.build.command()
    async def add(x: int, y: int = 1) -> str:
        return str(x + y)

    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    total = await channels['counter'].add(x=2, y=3)\n"
        "    return f'total={total}'\n",
        chan,
    )

    assert result == "total=5"


@pytest.mark.asyncio
async def test_control_flow_composes_channel_commands_in_order():
    chan = PyChannel(name="items")
    taken: list[int] = []

    @chan.build.command()
    async def take(i: int) -> str:
        taken.append(i)
        return f"item-{i}"

    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    items = []\n"
        "    for i in range(4):\n"
        "        items.append(await channels['items'].take(i=i))\n"
        "    return ','.join(x for x in items if not x.endswith('2'))\n",
        chan,
    )

    assert taken == [0, 1, 2, 3]
    assert result == "item-0,item-1,item-3"


@pytest.mark.asyncio
async def test_gather_runs_commands_on_different_channels_concurrently():
    a = PyChannel(name="a")
    b = PyChannel(name="b")
    entered = 0
    both = asyncio.Event()

    async def wait_for_both() -> str:
        nonlocal entered
        entered += 1
        if entered == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=1.0)
        return "ok"

    a.build.command()(wait_for_both)
    b.build.command()(wait_for_both)

    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    returns = await asyncio.gather(\n"
        "        channels['a'].wait_for_both(),\n"
        "        channels['b'].wait_for_both(),\n"
        "    )\n"
        "    return '+'.join(returns)\n",
        a, b,
    )

    assert result == "ok+ok"


@pytest.mark.asyncio
async def test_exec_blocks_the_main_track_until_the_script_ends():
    shell = new_ctml_shell()
    order: list[str] = []
    chan = PyChannel(name="work")

    @chan.build.command()
    async def step() -> str:
        order.append("step")
        return "ok"

    @shell.main_channel.build.command()
    async def after() -> str:
        order.append("after")
        return "ok"

    shell.main_channel.import_channels(chan)

    async with shell:
        async with await shell.interpreter() as interpreter:
            interpreter.feed(
                "<exec><![CDATA[\n"
                "async def run(channels) -> str:\n"
                "    await channels['work'].step()\n"
                "    await asyncio.sleep(0.05)\n"
                "    return 'done'\n"
                "]]></exec>"
                "<after/>"
            )
            interpreter.commit()
            await interpreter.wait_stopped()
            interpreter.raise_exception()

    assert order == ["step", "after"]


@pytest.mark.asyncio
async def test_the_main_channel_and_empty_paths_are_refused():
    for path in ("__main__", ""):
        result = await _exec_script(
            "async def run(channels) -> str:\n"
            f"    return await channels[{path!r}].noop()\n"
        )
        assert "INVALID_USAGE" in result
        assert "non-main channel" in result


@pytest.mark.asyncio
async def test_an_unknown_channel_or_command_is_a_command_error():
    chan = PyChannel(name="known")

    @chan.build.command()
    async def hello() -> str:
        return "hi"

    missing_channel = await _exec_script(
        "async def run(channels) -> str:\n"
        "    return await channels['missing'].echo()\n",
        chan,
    )
    missing_command = await _exec_script(
        "async def run(channels) -> str:\n"
        "    return await channels['known'].nope()\n",
        chan,
    )

    assert "NOT_FOUND" in missing_channel
    assert "no channel `missing`" in missing_channel
    assert "NOT_FOUND" in missing_command
    assert "has no command `nope`" in missing_command


@pytest.mark.asyncio
async def test_the_script_can_import_and_has_the_common_modules_in_scope():
    imported = await _exec_script(
        "async def run(channels) -> str:\n"
        "    import os\n"
        "    return os.getcwd()\n"
    )
    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    await asyncio.sleep(0)\n"
        '    return json.dumps({"n": math.floor(2.9)}, sort_keys=True)\n'
    )

    assert "ImportError" not in imported
    assert result == '{"n": 2}'


@pytest.mark.asyncio
async def test_the_script_gets_the_shell_ioc_container():
    via_global = await _exec_script(
        "async def run(channels) -> str:\n"
        "    return 'con' if con is not None else 'no con'\n"
    )
    via_arg = await _exec_script(
        "async def run(channels, con) -> str:\n"
        "    return 'arg' if con is not None else 'no arg'\n"
    )

    assert via_global == "con"
    assert via_arg == "arg"


@pytest.mark.asyncio
async def test_script_errors_come_back_as_the_result_string():
    syntax = await _exec_script("def broken(:\n")
    missing = await _exec_script("answer = 42")
    raised = await _exec_script(
        "async def run(channels) -> str:\n"
        "    raise ValueError('boom')\n"
    )

    assert syntax.startswith("exec failed:")
    assert "SyntaxError" in syntax
    assert "must define" in missing
    assert "ValueError: boom" in raised


@pytest.mark.asyncio
async def test_a_failing_command_raises_inside_the_script_and_the_script_can_catch_it():
    chan = PyChannel(name="bad")

    @chan.build.command()
    async def explode() -> str:
        raise ValueError("boom")

    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    try:\n"
        "        await channels['bad'].explode()\n"
        "    except Exception as error:\n"
        "        return 'caught: ' + str(error)\n"
        "    return 'no error'\n",
        chan,
    )

    assert result.startswith("caught: ")
    assert "boom" in result


@pytest.mark.asyncio
async def test_a_string_passed_to_a_chunks_argument_reaches_the_command_as_a_text_stream():
    chan = PyChannel(name="voice")

    @chan.build.command()
    async def say(chunks__) -> str:
        got = []
        async for chunk in chunks__:
            got.append(chunk)
        return "".join(got)

    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    return await channels['voice'].say(chunks__='hello')\n",
        chan,
    )

    assert result == "hello"


@pytest.mark.asyncio
async def test_a_string_passed_to_a_ctml_argument_reaches_the_command_as_command_tokens():
    chan = PyChannel(name="nested")

    @chan.build.command()
    async def render(ctml__) -> str:
        names = []
        async for token in ctml__:
            if token.name != "ctml":
                names.append(f"{token.seq}:{token.name}")
        return ",".join(names)

    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    return await channels['nested'].render(ctml__='<a/><b>x</b>')\n",
        chan,
    )

    assert result == "start:a,end:a,start:b,delta:b,end:b"


@pytest.mark.asyncio
async def test_a_string_passed_to_a_text_argument_stays_a_plain_string():
    chan = PyChannel(name="notes")

    @chan.build.command()
    async def note(text__: str) -> str:
        return f"[{text__}]"

    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    return await channels['notes'].note(text__='hi <there>')\n",
        chan,
    )

    assert result == "[hi <there>]"


@pytest.mark.asyncio
async def test_a_mock_speech_channel_speaks_the_string_passed_to_say():
    speech = MockSpeech(typing_sleep=0.0)
    chan = SpeechChannel(name="speech", description="mock voice", speech=speech)

    result = await _exec_script(
        "async def run(channels) -> str:\n"
        "    await channels['speech'].say(chunks__='hello mock voice')\n"
        "    return 'said'\n",
        chan,
    )

    assert result == "said"
    assert speech.outputted() == ["hello mock voice"]


@pytest.mark.asyncio
async def test_exec_reaches_a_virtual_child_behind_a_proxy_channel():
    """A virtual child (no runtime node of its own) is still reachable by its path."""
    from ghoshell_moss.core.duplex.thread_channel import create_thread_bridge

    provider_main = PyChannel(name="provider")
    sub = PyChannel(name="sub")

    @sub.build.command()
    async def ping() -> str:
        return "pong"

    provider, proxy = create_thread_bridge("proxy")
    shell = new_ctml_shell("test")
    shell.main_channel.import_channels(proxy)

    async with provider.arun(provider_main):
        async with shell:
            await shell.wait_connected("proxy")
            provider_main.add_virtual_channel(sub)
            await shell.refresh_metas()
            async with await shell.interpreter() as interpreter:
                interpreter.feed(
                    "<exec><![CDATA[\n"
                    "async def run(channels) -> str:\n"
                    "    return await channels['proxy.sub'].ping()\n"
                    "]]></exec>"
                )
                interpreter.commit()
                tasks = await interpreter.wait_tasks()
                task = next(iter(tasks.values()))
                assert task.success(), task.errmsg
                assert task.result() == "pong"
