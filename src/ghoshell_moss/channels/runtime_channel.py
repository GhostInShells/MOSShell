"""Runtime channel — the mosshell engine's capabilities face | meta-capability | beta

A gated prime channel, sibling to `matrix` on the main channel. Its children are the
engine's own capabilities, each gated until mounted:

- `introspect` — reflect the live MOSS runtime's own source;
- `ioc` — host contracts opened as object channels;
- `zenoh` — the host zenoh session as a string connector (only when a session is bound);
- `runtime_error` — pull the runtime error log.

`runtime_func(text__)` is the single-execution runtime cap: it parses
`module:ClassName(arg1, arg2, named_arg=value)`, reloads the module (an edited script takes
effect on the next call), builds the `RuntimeFunc` subclass with the literal arguments, and
awaits `run(con)` with the live IoCContainer. The named-notice mount form of the runtime cap
is `WhenMindflowIdle`, installed through `ghost:on_idle` and shown as the `idle` named notice.

Example:
    from ghoshell_moss import new_moss_main_channel
    # new_moss_main_channel mounts `matrix` and `runtime` as siblings
    main = new_moss_main_channel()
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ghoshell_container import IoCContainer

from ghoshell_moss.caps.runtime_func import load_runtime_func_class, parse_runtime_func_spec
from ghoshell_moss.channels.introspect_channel import new_introspect_channel
from ghoshell_moss.channels.ioc_channel import new_ioc_channel
from ghoshell_moss.channels.runtime_error_channel import new_runtime_error_channel
from ghoshell_moss.channels.zenoh_channel import build_zenoh_channel
from ghoshell_moss.core.blueprint.channel_builder import ChannelFactory
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel, new_prime_channel

if TYPE_CHECKING:
    from ghoshell_moss.core.concepts.channel import Channel

__all__ = ["new_runtime_channel", "build_runtime_channel"]

_INSTRUCTION = (
    "## Runtime — the mosshell engine's capabilities\n"
    "A gated prime channel, sibling to `matrix`. Its children are the engine's own "
    "capabilities, each gated until mounted:\n"
    "- `introspect`: reflect the live MOSS runtime's source;\n"
    "- `ioc`: host contracts opened as object channels;\n"
    "- `zenoh`: the host zenoh session as a string connector (when a session is bound);\n"
    "- `runtime_error`: pull the runtime error log.\n"
    "Mount a child with `mount_child(name)` before using it.\n"
    "`runtime_func(text__)` runs a RuntimeFunc script in the live runtime: "
    "`module:ClassName(arg1, arg2, named_arg=value)`; arguments are Python literals; "
    "the module is reloaded on each call; `run(con)` gets the live IoCContainer. "
    "The runtime cap has two forms: this single execution and the named-notice mount "
    "(`WhenMindflowIdle`, installed via `ghost:on_idle`, shown as the `idle` notice)."
)


def new_runtime_channel(
        container: IoCContainer,
        *,
        name: str = "runtime",
        description: str | None = None,
) -> PrimeChannel:
    """Build the runtime channel — the engine's capabilities as gated children.

    :param container: the live IoC container each child resolves against.
    :param name: channel name.
    :param description: channel description.
    """
    desc = description or (
        "Runtime — the mosshell engine's capabilities: introspect, ioc, zenoh, "
        "runtime_error, runtime_func."
    )
    channel = new_prime_channel(name=name, description=desc, gate=True)

    children: dict[str, Channel] = {
        "introspect": new_introspect_channel(scope="ghoshell_moss", name="introspect"),
        "ioc": new_ioc_channel(container, name="ioc"),
    }
    zenoh = build_zenoh_channel(name="zenoh")(container)
    if zenoh is not None:
        children["zenoh"] = zenoh
    children["runtime_error"] = new_runtime_error_channel(name="runtime_error")
    channel.build.virtual_children(lambda: dict(children))
    channel.build.instruction(_INSTRUCTION)

    @channel.build.command(name="runtime_func", always_observe=True)
    async def runtime_func(text__: str) -> str:
        """Run a RuntimeFunc script in the live runtime.

        The spec is `module:ClassName(arg1, arg2, named_arg=value)` — positional and
        keyword arguments are Python literals only. The module is reloaded on each call,
        the subclass is built with the arguments, and `await run(con)` gets the live
        IoCContainer; the result string is returned.
        :param text__: the module:ClassName(args) spec.
        """
        try:
            spec = parse_runtime_func_spec(text__)
            func_cls = load_runtime_func_class(spec.path)
            instance = func_cls(*spec.args, **spec.kwargs)
            result = await instance.run(container)
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}"
        return result if isinstance(result, str) else str(result)

    return channel


def build_runtime_channel(
        *,
        name: str = "runtime",
        description: str | None = None,
) -> ChannelFactory:
    """IoC factory for the runtime channel — always present on the moss main channel."""

    def factory(container: IoCContainer) -> PrimeChannel:
        return new_runtime_channel(container, name=name, description=description)

    return factory
