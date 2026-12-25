"""Resources — a read face over the host's ResourceRegistry | cognition | beta

One registry, one channel: the registry is the storage of truth (scheme + host
addressed storages), and this channel is its *view* for the ghost — self-describing,
queryable, readable. It is not a new storage layer; a node that wants the same face
for its own registry instance can call ``new_resources_channel(registry)`` directly.

Layout: every registered scheme gets a child channel (``resources.<name>``) with the
same four verbs — ``list`` / ``query`` (alias of list with a text query) / ``read`` /
``help``. Read-only: writes (adding files, indexing) are the storage's own business
and are described in its ``help`` / ``usage`` text, never as CTML commands.

Mount: root-level, sibling to ``matrix`` — ``new_moss_main_channel`` imports
``build_resources_channel()``, which resolves ``ResourceRegistry`` from the IoC container
and returns None when the runtime has none. The channel uid is derived from
``hash(registry)`` so multiple shells resolving the same registry share one identity.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ghoshell_moss.contracts.resource import ResourceInfo, ResourceRegistry
from ghoshell_moss.core.blueprint.channel_builder import (
    ChannelFactory, CommandUtil, MutableChannel, new_channel,
)
from ghoshell_moss.message import Message

if TYPE_CHECKING:  # pragma: no cover
    from ghoshell_container import IoCContainer

__all__ = [
    "new_resources_channel", "build_resources_channel", "resources_channel_uid", "scheme_child_name",
]


def resources_channel_uid(registry: ResourceRegistry) -> str:
    """A registry-identity uid — two channels over the same registry share the same uid.

    The registry is an IoC service; several shells in one process may all resolve the same
    object, so the channel identity follows the registry, not the mounting site.
    """
    return f"resources:{hash(registry)}"


_SAFE = re.compile(r"[^0-9A-Za-z_]")


def scheme_child_name(scheme: str) -> str:
    """A scheme's channel-safe child name (scheme names are URL-ish, child names are Python-ish)."""
    name = _SAFE.sub("_", scheme or "")
    if not name or name[0].isdigit():
        name = "s_" + name
    return name


def _render_infos(infos, scheme: str, host: str = "") -> str:
    if not infos:
        return f"[resources] {scheme}: no match"
    lines = [f"[resources] {scheme}: {len(infos)} item(s)"]
    for info in infos:
        lines.append(info.as_content())
    return "\n".join(lines)


def _read_message(locator: str, info: ResourceInfo) -> Message:
    """One resource read → a Message the model can read (meta + locator)."""
    return Message.new(tag="resource").with_content(f"{locator}\n{info.as_content()}")


def new_resources_channel(
        registry: "ResourceRegistry | None" = None,
        *,
        name: str = "resources",
        description: str = "",
        uid: str = "",
) -> MutableChannel:
    """Build the resources channel over one ResourceRegistry.

    :param registry: the host's registry (from the IoC container) or a node's own.
        None reads ``ResourceRegistry`` from the runtime container at call time.
    :param uid: channel identity; defaults to one derived from the registry (when known)
        so shells resolving the same registry share it.
    """
    if description == "":
        description = (
            "Resources — read-only discovery over the host's resource registry: each "
            "scheme is a child face with list / query / read / help. Writes are not "
            "CTML commands; each scheme's help says how its files are added."
        )

    if not uid and registry is not None:
        uid = resources_channel_uid(registry)
    chan = new_channel(name=name, description=description, uid=uid or None)

    def _registry() -> ResourceRegistry:
        reg = registry if registry is not None else CommandUtil.get_contract(ResourceRegistry)
        if reg is None:
            CommandUtil.raise_observe("[resources] no ResourceRegistry in this runtime")
        return reg

    @chan.build.named_notices
    def notices() -> dict[str, str]:
        try:
            reg = registry if registry is not None else CommandUtil.get_contract(ResourceRegistry)
        except Exception:  # noqa: BLE001
            return {}
        if reg is None:
            return {"schemes": "(none)"}
        rows = []
        try:
            for scheme in reg.schemes():
                hosts = ", ".join(reg.hosts(scheme) or [])
                rows.append(f"{scheme}({hosts or '?'}) -> {scheme_child_name(scheme)}")
        except Exception:  # noqa: BLE001
            return {}
        return {"schemes": " ".join(rows) or "(none)"}

    @chan.build.command(name="list")
    async def list_resources(
            scheme: str = "", host: str = "", query: str = "", limit: int = 20,
    ) -> str:
        """Browse or search resources.

        Empty ``scheme`` lists the registered schemes (scheme → child channel) and their
        hosts. With a scheme, returns matching ResourceInfo (locator included). Each
        scheme also has its own child channel with the same verbs (``resources.<name>``).
        :param scheme: scheme name, e.g. ``audio``; empty = scheme index
        :param host: narrow to one host; empty = all hosts
        :param query: keyword query (syntax is the storage's — read its ``help``)
        :param limit: max results (20)
        """
        reg = _registry()
        if not scheme:
            lines = ["[resources] registered schemes:"]
            for s in reg.schemes():
                hosts = ", ".join(reg.hosts(s) or [])
                lines.append(f"  {s}  hosts: {hosts or '(none)'}  child: {scheme_child_name(s)}")
            if len(lines) == 1:
                lines.append("  (none)")
            return "\n".join(lines)
        infos = await reg.list_infos(scheme, host or None, query or None, limit)
        return _render_infos(infos, scheme, host)

    @chan.build.command(name="read")
    async def read_resource(locator: str) -> str:
        """Read one resource by locator (``scheme://host/path``) — returns a Message with
        its metadata (and whatever handle the storage exposes, e.g. an audio file path)."""
        reg = _registry()
        locator = (locator or "").strip()
        if not locator:
            CommandUtil.raise_observe("[resources] read needs a locator: scheme://host/path")
        item = await reg.get(locator)
        if item is None:
            CommandUtil.raise_observe(f"[resources] no such resource: {locator}")
        return _read_message(locator, item.info)

    @chan.build.command(name="help")
    async def help_resources(scheme: str = "", host: str = "", question: str = "") -> str:
        """Read the storage's usage/help text (how to query it, how its files are added)."""
        reg = _registry()
        if not scheme:
            return await list_resources("", "", "", 20)
        return await reg.help(scheme, host or None, question or None)

    # -- per-scheme child faces ------------------------------------------------

    def _build_child(scheme: str) -> MutableChannel:
        child = new_channel(
            name=scheme_child_name(scheme),
            description=f"resources.{scheme_child_name(scheme)} — read face of scheme `{scheme}`",
        )

        @child.build.instruction
        def _instruction() -> str:
            return (
                f"Scheme `{scheme}` (read-only view over the resource registry). "
                "`list` browses/searches; `read` takes a full locator scheme://host/path "
                "and returns the resource as a Message; `usage` / `help` explain the "
                "scheme's query syntax and how its files are added (not through CTML)."
            )

        @child.build.command(name="list")
        async def _list(query: str = "", host: str = "", limit: int = 20) -> str:
            """Browse or search this scheme's resources (read the scheme's help for the
            query syntax)."""
            reg = _registry()
            infos = await reg.list_infos(scheme, host or None, query or None, limit)
            return _render_infos(infos, scheme, host)

        @child.build.command(name="query")
        async def _query(text: str = "", host: str = "", limit: int = 20) -> str:
            """Search this scheme by a keyword / natural query (alias of list with query)."""
            reg = _registry()
            infos = await reg.list_infos(scheme, host or None, text or None, limit)
            return _render_infos(infos, scheme, host)

        @child.build.command(name="read")
        async def _read(locator: str) -> str:
            """Read one resource by full locator (scheme://host/path)."""
            reg = _registry()
            item = await reg.get((locator or "").strip())
            if item is None:
                CommandUtil.raise_observe(f"[resources] no such resource: {locator}")
            return _read_message((locator or "").strip(), item.info)

        @child.build.command(name="usage")
        async def _usage(host: str = "") -> str:
            """The storage's usage text: what it is, how to query it, how to add files."""
            return await _registry().usage(scheme, host or None)

        @child.build.command(name="help")
        async def _help(question: str = "", host: str = "") -> str:
            """Read the storage's help; empty question = overview."""
            return await _registry().help(scheme, host or None, question or None)

        return child

    def _children() -> dict[str, MutableChannel]:
        try:
            reg = registry if registry is not None else CommandUtil.get_contract(ResourceRegistry)
        except Exception:  # noqa: BLE001
            return {}
        if reg is None:
            return {}
        out: dict[str, MutableChannel] = {}
        try:
            schemes = list(reg.schemes())
        except Exception:  # noqa: BLE001
            return {}
        for scheme in schemes:
            out[scheme_child_name(scheme)] = _build_child(scheme)
        return out

    chan.build.virtual_children(_children)
    return chan


def build_resources_channel(name: str = "resources") -> ChannelFactory:
    """ChannelFactory: resolve the host's ResourceRegistry and open the resources channel on it.

    Absent registry (runtime without resource declarations) → None, so the channel is simply
    not mounted; no failure. ``new_moss_main_channel`` imports this as a root-level sibling
    of ``matrix``.
    """

    def factory(container: "IoCContainer") -> MutableChannel | None:
        registry = container.get(ResourceRegistry)
        if registry is None:
            return None
        return new_resources_channel(registry, name=name)

    return factory
