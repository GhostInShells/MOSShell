"""Open the host IoC's contracts as object-channel children | meta-capability | beta

The channel is a parent over the host container: `list()` lists the bound contracts as
import paths (with the type's docstring when it is a type); `read(contract)` reads a
contract's source by its import path; `contract(name, description, contract)` opens one
as a virtual child object channel named `name` (its instruction names the contract's
import path; its `call` code runs with the service as `self`); `remove(name)` closes the
view. The service instance is owned by the container; removing the child does not close it.

Example:
    from ghoshell_moss import new_shell_main_channel
    from ghoshell_moss.channels.ioc_channel import build_ioc_channel

    main = new_shell_main_channel()
    main.import_channels(build_ioc_channel())
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

from ghoshell_common.helpers import generate_import_path, import_from_path
from ghoshell_container import IoCContainer

from ghoshell_moss.channels.object_channel import new_object_channel
from ghoshell_moss.core.blueprint.channel_builder import ChannelFactory
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel, new_prime_channel

if TYPE_CHECKING:
    from ghoshell_moss.core.concepts.channel import Channel

__all__ = ["new_ioc_channel", "build_ioc_channel"]


def _resolve_contract(contract: str) -> type:
    """Import a contract by its import path; it must resolve to a real type."""
    try:
        resolved = import_from_path(contract)
    except Exception as exc:
        raise ValueError(f"cannot resolve contract `{contract}`: {exc}") from exc
    if not isinstance(resolved, type):
        raise ValueError(f"contract `{contract}` is not a type")
    return resolved


def _instruction() -> str:
    return (
        "## IoC — the host's live services as object channels\n"
        "`list()` lists the host container's bound contracts: import path + docstring when "
        "the contract is a type. `read(contract)` reads a contract's source by its import "
        "path. `contract(name, description, contract)` opens one as a virtual child object "
        "channel named `name`; the child's instruction names the contract's import path and its "
        "`call` code runs with the service as `self`. `remove(name)` closes the view. The "
        "service instance is owned by the container; removing the child does not close it."
    )


def new_ioc_channel(
        container: IoCContainer,
        *,
        name: str = "ioc",
        description: str | None = None,
) -> PrimeChannel:
    """Build the host IoC channel — contracts as runtime object-channel children.

    :param container: the host container the children are opened from.
    :param name: channel name.
    :param description: channel description.
    """
    desc = description or "Host IoC — open bound contracts as object-channel children."
    channel = new_prime_channel(name=name, description=desc)
    channel.build.instruction(_instruction())

    @channel.build.command(name="list", always_observe=True)
    async def list_contracts() -> str:
        """List the host container's bound contracts: import path + docstring (type only)."""
        rows: list[str] = []
        for contract in container.contracts():
            if not isinstance(contract, type):
                rows.append(str(contract))
                continue
            path = generate_import_path(contract)
            doc = inspect.getdoc(contract)
            summary = ""
            if doc:
                lines = doc.strip().splitlines()
                if lines:
                    summary = lines[0]
            rows.append(f"{path} — {summary}" if summary else path)
        rows = sorted(rows)
        if not rows:
            return "no contracts bound in this container"
        return "\n".join(rows)

    @channel.build.command(name="read", always_observe=True)
    async def read(contract: str) -> str:
        """Read a host contract's source by its import path.

        :param contract: the contract import path, as `list()` prints it.
        """
        try:
            contract_cls = _resolve_contract(contract)
        except ValueError as exc:
            return f"error: {exc}"
        try:
            return inspect.getsource(contract_cls)
        except (OSError, TypeError) as exc:
            return f"error: cannot read source of `{contract}`: {exc}"

    @channel.build.command(name="contract", always_observe=False)
    async def contract(name: str, description: str, contract: str) -> str:
        """Open one host contract (import path) as a virtual child object channel.

        :param name: the child channel name; unique among the ioc channel's children.
        :param description: the child's description.
        :param contract: the contract import path, as `list()` prints it.
        """
        if name in channel.virtual_children():
            return f"error: child `{name}` already exists; remove it first"
        try:
            contract_cls = _resolve_contract(contract)
        except ValueError as exc:
            return f"error: {exc}"
        if not container.bound(contract_cls):
            return f"error: contract `{contract}` is not bound in this container"
        try:
            instance = container.force_fetch(contract_cls)
        except Exception as exc:
            return f"error: cannot fetch contract `{contract}`: {exc}"
        child = new_object_channel(
            name=name,
            description=description,
            obj=instance,
            interface_cls=contract_cls,
        )
        channel.add_virtual_channel(child, alias=name)
        return f"opened `{name}` -> {contract}"

    @channel.build.command(name="remove", always_observe=False)
    async def remove(name: str) -> str:
        """Close one opened contract child by name (the container keeps the instance)."""
        if name not in channel.virtual_children():
            return f"error: no child `{name}`"
        channel.remove_virtual_channel(name)
        return f"removed `{name}`"

    return channel


def build_ioc_channel(
        *,
        name: str = "ioc",
        description: str | None = None,
) -> ChannelFactory:
    """IoC factory for the ioc channel; binds the container passed by the composition root."""

    def factory(container: IoCContainer) -> PrimeChannel:
        return new_ioc_channel(container, name=name, description=description)

    return factory
