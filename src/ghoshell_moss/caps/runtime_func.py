"""RuntimeFunc — the out-of-body script the mosshell runtime runs with its live IoC.

RuntimeFunc is the single-execution form of the runtime cap. The ghost writes a subclass
in its code space; the runtime channel's `runtime_func(text__)` command takes

    module:ClassName(arg1, arg2, named_arg=value)

parses the call (positional and keyword arguments are Python literals only), reloads the
module when it is already loaded — so an edited script takes effect on the next call — then
builds the subclass with the arguments and awaits `run(con)`. `con` is the live
IoCContainer: fetch the Matrix, the Project, the MessageBus, a zenoh session or any bound
contract. `run` returns a string.

The other form of the runtime cap is the named-notice mount: `WhenMindflowIdle`, installed
through `ghost:on_idle` and shown as the `idle` named notice. It stays mounted and runs on
each idle window; RuntimeFunc is one-shot — it runs once and returns.

RuntimeFunc is a CAP: the class docstring is the manual a reader gets before using it. The
subclass lives in the ghost's code space (the same space `WhenMindflowIdle` hooks live in);
its `__init__` receives the parsed positional and keyword arguments; the instance is fresh on
every call, and a module global survives a reload and lies.

No harness: the container is the live runtime, so what the runtime can reach the function
can reach. The real boundaries are the OS/home on disk and the hardware; review of dangerous
action belongs to the system bypass, not to a check this process runs on itself.

The runtime is the asyncio event loop: never block it. Use `await asyncio.to_thread(...)`
for blocking work.

Example::

    from ghoshell_moss.caps import RuntimeFunc

    class CountContracts(RuntimeFunc):
        def __init__(self, prefix: str = "ghoshell_moss"):
            self._prefix = prefix

        async def run(self, con):
            ...

    # CTML: <runtime:runtime_func>DOLORES.tasks.count:CountContracts(prefix="ghoshell_moss")</runtime:runtime_func>
"""

from __future__ import annotations

import ast
import importlib
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ghoshell_common.helpers import import_from_path
from ghoshell_container import IoCContainer

from ghoshell_moss.code_as_prompt import CAP

__all__ = [
    "RuntimeFunc",
    "RuntimeFuncSpec",
    "parse_runtime_func_spec",
    "load_runtime_func_class",
]


class RuntimeFunc(CAP, ABC):
    """One runtime function — a script in the ghost's code space, run by the live runtime."""

    @abstractmethod
    async def run(self, con: IoCContainer) -> str:
        """Run once in the live runtime and return the result string.

        ``con`` is the live IoCContainer (the same injection as WhenMindflowIdle's ``ioc``):
        fetch the Matrix, the Project, the MessageBus, a zenoh session or any bound contract.
        The runtime is the asyncio loop — never block it; use ``await asyncio.to_thread(...)``
        for blocking work.
        """
        ...


@dataclass(frozen=True)
class RuntimeFuncSpec:
    """The parsed form of ``module:ClassName(arg1, arg2, named_arg=value)``."""

    path: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


def parse_runtime_func_spec(spec: str) -> RuntimeFuncSpec:
    """Parse ``module:ClassName(arg1, arg2, named_arg=value)``.

    Every argument must be a Python literal; ``*args`` and ``**kwargs`` are refused. The
    parentheses are optional — ``module:ClassName`` is a no-argument call.
    """
    spec = spec.strip()
    if not spec:
        raise ValueError("runtime_func needs `module:ClassName(args...)`")
    if "(" not in spec:
        return RuntimeFuncSpec(path=spec)
    path, _, tail = spec.partition("(")
    path = path.strip()
    tail = tail.rstrip()
    if not path:
        raise ValueError("runtime_func needs a module:ClassName before '('")
    if not tail.endswith(")"):
        raise ValueError(f"runtime_func call is not closed: {spec!r}")
    args_text = tail[:-1].strip()
    args: list = []
    kwargs: dict = {}
    if args_text:
        try:
            call = ast.parse(f"f({args_text})", mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"runtime_func cannot parse arguments: {exc.msg}") from None
        if not isinstance(call, ast.Call):
            raise ValueError("runtime_func expects a call")
        for arg in call.args:
            if isinstance(arg, ast.Starred):
                raise ValueError("runtime_func: *args is not supported")
            try:
                args.append(ast.literal_eval(arg))
            except (ValueError, TypeError, SyntaxError):
                raise ValueError("runtime_func: positional argument is not a literal") from None
        for keyword in call.keywords:
            if keyword.arg is None:
                raise ValueError("runtime_func: **kwargs is not supported")
            try:
                kwargs[keyword.arg] = ast.literal_eval(keyword.value)
            except (ValueError, TypeError, SyntaxError):
                raise ValueError(
                    f"runtime_func: argument {keyword.arg!r} is not a literal"
                ) from None
    return RuntimeFuncSpec(path=path, args=tuple(args), kwargs=kwargs)


def load_runtime_func_class(path: str) -> type[RuntimeFunc]:
    """Resolve ``module:Class``, reloading an already-loaded module.

    Reloading here is deliberate: calling `runtime_func` is the moment a changed script
    takes effect, so the ghost never has to remember a second command to see its own edit.
    """
    module_name = path.split(":", 1)[0]
    existing = sys.modules.get(module_name)
    if existing is not None:
        importlib.reload(existing)
    func_cls = import_from_path(path)
    if not (isinstance(func_cls, type) and issubclass(func_cls, RuntimeFunc)):
        raise TypeError(f"`{path}` is not a RuntimeFunc subclass")
    return func_cls
