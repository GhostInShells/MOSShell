"""The `exec` primitive — run a Python script against the live channels."""

from __future__ import annotations

import asyncio
import collections
import datetime
import functools
import inspect
import itertools
import json
import math
import random
import re
import time
import traceback
from typing import Any

from ghoshell_moss.core.codex.sandbox import Sandbox
from ghoshell_moss.core.concepts.channel import Channel, ChannelCtx, ChannelRuntime
from ghoshell_moss.core.concepts.command import (
    BaseCommandTask,
    CommandDeltaArgName2TypeMap,
    CommandDeltaArgType,
    CommandErrorCode,
    CommandTask,
)
from ghoshell_moss.core.concepts.shell import MOSShell

__all__ = ["exec"]

# The script cannot import: the sandbox builtins strip ``__import__``. The common modules are
# pre-imported into its namespace instead.
_PREIMPORTED: dict[str, Any] = {
    "asyncio": asyncio,
    "collections": collections,
    "datetime": datetime,
    "functools": functools,
    "itertools": itertools,
    "json": json,
    "math": math,
    "random": random,
    "re": re,
    "time": time,
}


async def _as_chunks(text: str):
    """A plain string, presented as the ``chunks__`` text stream."""
    yield text


async def _as_tokens(shell: MOSShell, text: str):
    """A plain CTML string, presented as the ``ctml__`` / ``tokens__`` token stream."""
    interpreter = await shell.interpreter("dry_run")

    async def _text():
        yield text

    async for token in interpreter.aparse_text_to_command_tokens(_text()):
        yield token


def _locate_runtime(shell: MOSShell, path: str) -> tuple[ChannelRuntime | None, list[str]]:
    """The nearest runtime at or above ``path``, plus the remaining path names.

    A virtual child (a gated face, or a face behind a proxy channel) has no runtime
    of its own — its commands live in the shell's channel meta table, and its task
    is pushed down the nearest runtime above it carrying the rest of the path.
    """
    runtime = shell.runtime.fetch_sub_runtime(path)
    if runtime is not None:
        return runtime, []
    names = list(Channel.split_channel_path_to_names(path))
    for i in range(len(names) - 1, 0, -1):
        prefix = Channel.join_channel_path("", *names[:i])
        runtime = shell.runtime.fetch_sub_runtime(prefix)
        if runtime is not None:
            return runtime, names[i:]
    return None, names


class _ChannelCommands:
    """One channel of the live tree — ``await channels['path'].cmd(*args, **kwargs)``."""

    def __init__(self, shell: MOSShell, path: str) -> None:
        self._shell = shell
        self._path = path
        self._runtime, self._rest = _locate_runtime(shell, path)
        self._commands: dict[str, Any] | None = None

    def _command(self, name: str):
        if self._runtime is not None and not self._rest:
            command = self._runtime.get_own_command(name)
            if command is not None:
                return command
        if self._commands is None:
            # The flattened command table (what the interpreter reads) also covers the
            # virtual children that never got a runtime node of their own.
            commands = self._shell.runtime.commands(available_only=False)
            self._commands = commands.get(self._path, {})
        return self._commands.get(name)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        command = self._command(name)
        if command is None:
            raise CommandErrorCode.NOT_FOUND.error(
                f"exec: channel `{self._path}` has no command `{name}`"
            )

        def call(*args, **kwargs) -> CommandTask:
            kwargs = self._coerce_delta_args(command, kwargs)
            task = BaseCommandTask.from_command(
                command, chan_=self._path, args=args, kwargs=kwargs,
            )
            # Push straight into the owning channel's queue: going through the shell's
            # main queue would deadlock behind this exec command waiting on that very task.
            if self._runtime is None:
                self._shell.push_task(task)
            else:
                self._runtime.push_task_with_paths(list(self._rest), task)
            return task

        return call

    def _coerce_delta_args(self, command, kwargs: dict) -> dict:
        """A delta argument is a stream in the command protocol; a script passes a string."""
        delta = command.meta().delta_arg
        if delta is None or delta not in kwargs:
            return kwargs
        value = kwargs[delta]
        if not isinstance(value, str):
            return kwargs
        value_type = CommandDeltaArgName2TypeMap.get(delta)
        if value_type is CommandDeltaArgType.TEXT_CHUNKS_STREAM:
            kwargs = dict(kwargs)
            kwargs[delta] = _as_chunks(value)
        elif value_type is CommandDeltaArgType.COMMAND_TOKEN_STREAM:
            kwargs = dict(kwargs)
            kwargs[delta] = _as_tokens(self._shell, value)
        return kwargs


class _Channels:
    """``channels['ghost.emanations']`` — the live channel tree, addressed by path."""

    def __init__(self, shell: MOSShell) -> None:
        self._shell = shell

    def __getitem__(self, path: str) -> _ChannelCommands:
        if not isinstance(path, str) or not path or path == Channel.MAIN_CHANNEL_NAME:
            raise CommandErrorCode.INVALID_USAGE.error(
                f"exec: channel path must be a non-main channel, got {path!r}"
            )
        commands = self._shell.runtime.commands(available_only=False)
        if path not in commands and self._shell.runtime.fetch_sub_runtime(path) is None:
            raise CommandErrorCode.NOT_FOUND.error(f"exec: no channel `{path}`")
        return _ChannelCommands(self._shell, path)


async def exec(text__: str) -> str:
    """
    Run a Python script that calls channels directly; blocks the main track until it ends.

    The script defines `async def run(channels) -> str`. A channel is addressed by path, and
    its commands are awaited like ordinary coroutines:

        async def run(channels) -> str:
            first = await channels['chan.one'].some_command(value=1)
            await channels['chan.two'].another(chunks__=first)
            return first

    The script is plain Python, not CTML: loops, conditions, comprehensions, imports and
    `asyncio` work as usual, and the returned string is this command's result. `channels['__main__']`
    is refused. `con` is this shell's IoC container (`con.force_fetch(...)` reaches the live
    runtime objects); `asyncio`, `json`, `re`, `time`, `math`, `datetime`, `collections`,
    `itertools`, `functools` and `random` are pre-imported. `run` may also take the container as
    a second positional argument: `async def run(channels, con) -> str`.
    """
    shell = ChannelCtx.get_contract(MOSShell)
    channels = _Channels(shell)

    # The host runs under the OS sandbox: full Python builtins (import included) are safe here.
    box = Sandbox("exec", source=text__, builtins=None)
    try:
        for name, module in _PREIMPORTED.items():
            box.set(name, module)
        box.set("con", shell.container)
        compiled = box.exec(text__)
        if compiled.exception is not None:
            detail = compiled.exception
            if compiled.traceback:
                detail = f"{detail}\n{compiled.traceback}"
            return f"exec failed: {detail}".strip()
        if "run" not in box.module.__dict__:
            return "exec: the script must define `async def run(channels) -> str`"
        run = box.get("run")
        args: list[Any] = [channels]
        try:
            positional = [
                param for param in inspect.signature(run).parameters.values()
                if param.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            if len(positional) >= 2:
                args.append(shell.container)
        except (TypeError, ValueError):
            pass
        try:
            result = run(*args)
            if inspect.isawaitable(result):
                result = await result
        except Exception as error:
            tb = error.__traceback__
            while tb is not None and tb.tb_frame.f_code.co_filename == __file__:
                tb = tb.tb_next
            return "".join(traceback.format_exception(type(error), error, tb)).strip()
        return result if isinstance(result, str) else str(result)
    finally:
        box.close()
