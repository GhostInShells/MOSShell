"""Control a live Python object by writing its `call(self)` code | meta-capability | beta

The channel exposes one precise command, `call`: the code you write becomes
`async def call(self) -> str` (or a sync `def call(self) -> str`; it runs in a worker
thread), with the object bound to `self`. The object's interface source is the channel
instruction; `inspect` is available; imports and `print` are not.

An object may also implement the duck-typed `ChannelLikeObject` (`__notice__` /
`__named_notice__`); the adapter looks those names up with `getattr`, so the object can
contribute its own warm state without inheriting a base class.

Example:
    from ghoshell_moss import new_shell_main_channel
    from ghoshell_moss.channels.object_channel import build_object_channel

    main = new_shell_main_channel()
    main.import_channels(build_object_channel("messagebox", "the message plane", box))
"""

from __future__ import annotations

import asyncio
import builtins
import inspect
import traceback as _traceback
from typing import Any, Protocol

from ghoshell_common.helpers import generate_import_path
from ghoshell_container import IoCContainer

from ghoshell_moss.core.blueprint.channel_builder import (
    ChannelFactory,
    MutableChannel,
    new_channel,
)
from ghoshell_moss.core.codex.compiler import Compiler

__all__ = [
    "ChannelLikeObject",
    "ObjectControlAdapter",
    "new_object_channel",
    "build_object_channel",
]

_CALL = "call"
_FILENAME = "<moss_object_channel>"
_MISSING = object()


class ChannelLikeObject(Protocol):
    """The optional object-side channel surface — a code-as-prompt duck type.

    The adapter looks these method names up with ``getattr``; an object does not need to
    inherit this protocol, and there is no runtime ``isinstance`` check. Implement
    ``__notice__`` / ``__named_notice__`` to give the object channel its own warm state;
    otherwise the channel stays silent.
    """

    async def __notice__(self) -> str:
        ...

    async def __named_notice__(self) -> dict[str, str]:
        ...


async def call(text__: str) -> str:
    """Run code against the live object; the object is ``self``.

    Define ``async def call(self) -> str`` in the code (or a sync ``def call(self) ->
    str``; it runs in a worker thread). ``inspect`` is available; imports and ``print``
    are not. Return a string.

    Wrap the code in CDATA inside the tag body:

        <call><![CDATA[
        async def call(self):
            return await self.some_method()
        ]]></call>
    """
    pass


def _interface_source(interface: type) -> str:
    try:
        return inspect.getsource(interface)
    except (OSError, TypeError):
        return ""


def _instruction(adapter: "ObjectControlAdapter") -> str:
    lines = [
        "Operate the live object by writing its `call(self)` in the `call` command: "
        "`self` is the object, `inspect` is available, imports and `print` are not.",
        f"Interface: {adapter.interface}",
    ]
    if adapter.source:
        lines.append(adapter.source)
    lines.append(
        "The object may implement the duck-typed `ChannelLikeObject` "
        "(`__notice__` / `__named_notice__`); its warm state is this channel's notice."
    )
    return "\n".join(lines)


def _restricted_builtins() -> dict[str, Any]:
    allowed = {
        name: value
        for name, value in vars(builtins).items()
        if not name.startswith("_") and name != "print"
    }
    allowed["__build_class__"] = builtins.__build_class__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        # The Compiler prepends `from __future__ import annotations`; that one import is
        # the compiler's own preamble, not a model import.
        if name == "__future__":
            return builtins.__import__(name, *args, **kwargs)
        raise ImportError(f"import is not available in the object channel: {name}")

    allowed["__import__"] = _blocked_import
    return allowed


def _render_error(title: str, exc: BaseException) -> str:
    tb = _traceback.extract_tb(exc.__traceback__)
    excluded = {__file__}
    try:
        excluded.add(inspect.getfile(Compiler))
    except (TypeError, OSError):
        pass
    frames = [f for f in tb if f.filename not in excluded]
    body = "".join(_traceback.format_list(frames))
    last = _traceback.format_exception_only(type(exc), exc)[-1]
    head = f"{title}: {type(exc).__name__}: {exc}"
    return head + "\n" + body + last


class ObjectControlAdapter:
    """The code runner and warm-state bridge for one live object."""

    def __init__(self, obj: object, interface: type | None = None):
        self._obj = obj
        self._interface = interface if interface is not None else type(obj)
        self._interface_path = generate_import_path(self._interface)
        self._source = _interface_source(self._interface)

    @property
    def interface(self) -> str:
        return self._interface_path

    @property
    def source(self) -> str:
        return self._source

    async def execute(self, text__: str) -> str:
        if not text__ or not text__.strip():
            return "COMPILE ERROR: the code is empty; define `async def call(self) -> str`."
        try:
            module = Compiler(
                source=text__,
                filename=_FILENAME,
                local_injections={
                    "inspect": inspect,
                    "__builtins__": _restricted_builtins(),
                },
            ).compiled
        except Exception as exc:
            return _render_error("COMPILE ERROR", exc)

        call_fn = module.__dict__.get(_CALL, _MISSING)
        if call_fn is _MISSING:
            return "COMPILE ERROR: no `call` defined; define `async def call(self) -> str`."
        if not callable(call_fn):
            return "COMPILE ERROR: `call` is not callable."
        try:
            if inspect.iscoroutinefunction(call_fn):
                result = await call_fn(self._obj)
            else:
                result = await asyncio.to_thread(call_fn, self._obj)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            return _render_error("RUN ERROR", exc)
        if result is None:
            return ""
        return result if isinstance(result, str) else str(result)

    async def notice(self) -> str:
        fn = getattr(self._obj, ChannelLikeObject.__notice__.__name__, None)
        if fn is None:
            return ""
        value = fn()
        if inspect.isawaitable(value):
            value = await value
        return str(value)

    async def named_notice(self) -> dict[str, str]:
        fn = getattr(self._obj, ChannelLikeObject.__named_notice__.__name__, None)
        if fn is None:
            return {}
        value = fn()
        if inspect.isawaitable(value):
            value = await value
        return dict(value)


def new_object_channel(
        name: str,
        description: str,
        obj: object | ChannelLikeObject,
        *,
        interface_cls: type | None = None,
) -> MutableChannel:
    """Build an object channel — one precise `call` command over a live object.

    :param name: channel name.
    :param description: channel description.
    :param obj: the live object bound to `self`.
    :param interface_cls: the interface class whose source is the instruction; defaults to
        `type(obj)`.
    """
    channel = new_channel(name=name, description=description)
    adapter = ObjectControlAdapter(obj, interface=interface_cls)
    channel.build.instruction(_instruction(adapter))
    channel.build.notice(adapter.notice)
    channel.build.named_notices(adapter.named_notice)
    channel.build.command(name="call", always_observe=True, interface=call)(adapter.execute)
    return channel


def build_object_channel(
        name: str,
        description: str,
        obj: object | ChannelLikeObject,
        *,
        interface_cls: type | None = None,
) -> ChannelFactory:
    """IoC factory for the object channel; binds the live object once."""
    def factory(_container: IoCContainer) -> MutableChannel:
        return new_object_channel(
            name=name,
            description=description,
            obj=obj,
            interface_cls=interface_cls,
        )
    return factory
