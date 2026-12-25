"""Resources — a read face over the host's ResourceRegistry | cognition | beta

One registry, one channel: the registry is the storage of truth (scheme + host
addressed storages), and this channel is its *view* for the ghost — self-describing,
queryable, readable. It is not a new storage layer; a node that wants the same face
for its own registry instance can call ``new_resources_channel(registry)`` directly.

One flat surface, four verbs: ``list`` (browse / search; empty scheme = the scheme
index), ``read`` (a locator → its Message), ``query`` (the storage's read-only SQL
index, when it has one) and ``help`` (the storage's manual). Read-only: writes are the
storage's own business and are described in its help/usage text, never as CTML commands.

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
from ghoshell_moss.core.concepts.command import Observe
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
    """Deprecated: schemes are no longer child channels. Kept for old imports."""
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


def _scheme_lines(reg: ResourceRegistry) -> list[str]:
    """``name: description`` per scheme — the notice's one-line self-explanation."""
    lines: list[str] = []
    for scheme in reg.schemes():
        hosts = list(reg.hosts(scheme) or [])
        desc = ""
        for host in hosts:
            storage = reg.get_storage(scheme, host)
            if storage is not None:
                try:
                    desc = storage.scheme_description()
                except Exception:  # noqa: BLE001 — a broken description must not hide the scheme
                    desc = ""
                break
        name = scheme
        if len(hosts) > 1:
            name = f"{scheme} ({', '.join(hosts)})"
        lines.append(f"{name}: {desc}" if desc else name)
    return lines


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
            "Resources — read-only discovery over the host's resource registry: "
            "list / read / query / help over scheme://host/path."
        )

    if not uid and registry is not None:
        uid = resources_channel_uid(registry)
    chan = new_channel(name=name, description=description, uid=uid or None)

    def _registry() -> ResourceRegistry:
        reg = registry if registry is not None else CommandUtil.get_contract(ResourceRegistry)
        if reg is None:
            CommandUtil.raise_observe("[resources] no ResourceRegistry in this runtime")
        return reg

    @chan.build.instruction
    def _instruction() -> str:
        return (
            "Resources — read-only discovery over the host's resource registry at "
            "scheme://host/path: list finds, read fetches, query runs the storage's read-only "
            "SQL index, help opens its manual. Mechanism and metadata types live in "
            "`ghoshell_moss.contracts.resource` (storages: `ghoshell_moss.resources`); "
            "registrations: `moss manifests resources`."
        )

    @chan.build.named_notices
    def notices() -> dict[str, str]:
        try:
            reg = registry if registry is not None else CommandUtil.get_contract(ResourceRegistry)
        except Exception:  # noqa: BLE001
            return {}
        if reg is None:
            return {"schemes": "(none)"}
        try:
            return {"schemes": "\n".join(_scheme_lines(reg)) or "(none)"}
        except Exception:  # noqa: BLE001
            return {}

    @chan.build.command(name="list", always_observe=True)
    async def list_resources(
            scheme: str = "", host: str = "", query: str = "", limit: int = 20,
    ) -> str:
        """Browse or search resources.

        Empty ``scheme`` lists the registered schemes (``name: description``). With a
        scheme, returns matching ResourceInfo (locator included).
        :param scheme: scheme name, e.g. ``assets``; empty = scheme index
        :param host: narrow to one host; empty = all hosts
        :param query: keyword query (syntax is the storage's — read its ``help``)
        :param limit: max results (20)
        """
        reg = _registry()
        if not scheme:
            lines = ["[resources] registered schemes:"]
            lines.extend(f"  {line}" for line in _scheme_lines(reg))
            if len(lines) == 1:
                lines.append("  (none)")
            return "\n".join(lines)
        infos = await reg.list_infos(scheme, host or None, query or None, limit)
        return _render_infos(infos, scheme, host)

    @chan.build.command(name="read", always_observe=True)
    async def read_resource(locator: str):
        """Read one resource by locator (``scheme://host/path``).

        Returns its metadata (ResourceInfo JSON) and, when the storage exposes the content,
        the content itself as Message content blocks (text / image / file block).
        """
        reg = _registry()
        locator = (locator or "").strip()
        if not locator:
            CommandUtil.raise_observe("[resources] read needs a locator: scheme://host/path")
        item = await reg.get(locator)
        if item is None:
            CommandUtil.raise_observe(f"[resources] no such resource: {locator}")
        info: ResourceInfo = item.info
        meta_text = info.as_content()
        try:
            value = await item.get()
        except Exception as error:  # noqa: BLE001 — report as text, not an exception
            return f"{meta_text}\n[read error] {error}"
        if isinstance(value, Message):
            return Observe(messages=[
                Message.new(tag="resource").with_content(meta_text),
                value,
            ])
        if isinstance(value, str):
            return f"{meta_text}\n\n{value}"
        return meta_text

    @chan.build.command(name="query", always_observe=True)
    async def query_resources(sql: str, scheme: str = "", host: str = "") -> str:
        """Run one read-only SQL statement against a storage's index.

        The dialect and tables belong to the storage — read its ``help`` (for ``assets``:
        the ``assets`` table, plus ``PRAGMA table_info(assets)``).
        :param sql: one SELECT / WITH / EXPLAIN / PRAGMA statement
        :param scheme: target scheme; empty = the only registered scheme
        :param host: target host; empty = the scheme's only host
        """
        reg = _registry()
        target_scheme = (scheme or "").strip()
        if not target_scheme:
            schemes = list(reg.schemes())
            if len(schemes) == 1:
                target_scheme = schemes[0]
            else:
                CommandUtil.raise_observe(
                    "[resources] query needs a scheme (registered: "
                    + (", ".join(schemes) or "none") + ")"
                )
        hosts = list(reg.hosts(target_scheme) or [])
        target_host = (host or "").strip()
        if not target_host:
            if len(hosts) == 1:
                target_host = hosts[0]
            else:
                CommandUtil.raise_observe(
                    f"[resources] query needs a host for {target_scheme} (hosts: "
                    + (", ".join(hosts) or "none") + ")"
                )
        storage = reg.get_storage(target_scheme, target_host)
        if storage is None:
            CommandUtil.raise_observe(f"[resources] no storage for {target_scheme}/{target_host}")
        try:
            return await storage.query(sql)
        except NotImplementedError:
            CommandUtil.raise_observe(
                f"[resources] storage {target_scheme}/{target_host} has no query index"
            )
        except Exception as error:  # noqa: BLE001
            CommandUtil.raise_observe(f"[resources] query failed: {error}")

    @chan.build.command(name="help", always_observe=True)
    async def help_resources(scheme: str = "", host: str = "", question: str = "") -> str:
        """Read a storage's manual: the mechanism, how to query it, how files are added.

        Empty ``scheme`` returns the scheme index.
        """
        reg = _registry()
        if not scheme:
            lines = ["[resources] registered schemes:"]
            lines.extend(f"  {line}" for line in _scheme_lines(reg))
            if len(lines) == 1:
                lines.append("  (none)")
            return "\n".join(lines)
        hosts = list(reg.hosts(scheme) or [])
        target_host = host or (hosts[0] if len(hosts) == 1 else None)
        return await reg.help(scheme, target_host, question or None)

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
