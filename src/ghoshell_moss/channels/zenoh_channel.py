"""A raw zenoh connector — the address + manifest + liveness convention | meta-capability | beta

This channel is a connector, not a tree channel or a runtime scheduler: it carries three
string commands (`pub`, `query`, `live`) over the host's zenoh session. The CTML side
provides the timing, the scopes and the observation; the socket-like connector + CTML is
enough for temporal correlation across processes.

The instruction carries the important convention: any independent zenoh-capable process
service uses an `address` (a key prefix) with its own liveliness token, a `<address>/manifest`
query returning text (the capabilities under it), and `query("<address>/<capability>", text__)`
to invoke them. The convention does not need MOSS — any zenoh client can use it.

The connector is open — the same power as bash; the boundary is the OS/network, not this
channel. The `zenoh.Session` is resolved lazily from the host IoC; without it (or without the
`zenoh` package) the factory returns `None` and the channel is simply not mounted.

Example:
    from ghoshell_moss import new_shell_main_channel
    from ghoshell_moss.channels.zenoh_channel import build_zenoh_channel

    main = new_shell_main_channel()
    main.import_channels(build_zenoh_channel())
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable

from ghoshell_container import IoCContainer

from ghoshell_moss.core.blueprint.channel_builder import (
    ChannelFactory,
    MutableChannel,
    new_channel,
)

__all__ = ["new_zenoh_channel", "build_zenoh_channel"]

_INSTRUCTION = (
    "## Zenoh connector — address + manifest + liveness\n"
    "\n"
    "This is a raw zenoh connector, not a tree channel or a scheduler. The CTML side "
    "provides timing, scopes and observation; this channel only carries string messages "
    "(`pub`, `query`, `live`).\n"
    "\n"
    "Convention for any independent zenoh-capable process service:\n"
    "- an `address` (a key prefix) is the service;\n"
    "- the service declares a liveliness token at the address: `live(address)` tells you "
    "it is alive;\n"
    "- `<address>/manifest` is a queryable returning text — the capabilities supported "
    "under the address;\n"
    "- call a capability with `query(\"<address>/<capability>\", text__)`; `pub` for "
    "one-way messages.\n"
    "\n"
    "The convention does not need MOSS: any zenoh client can use it. The connector is "
    "open — the same power as bash; the boundary is the OS/network, not this channel.\n"
)


async def _with_timeout(awaitable: Awaitable[Any], timeout: float | None) -> Any:
    if timeout is None:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout)


def _payload_text(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    to_bytes = getattr(payload, "to_bytes", None)
    if callable(to_bytes):
        return to_bytes().decode("utf-8", errors="replace")
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload).decode("utf-8", errors="replace")
    return str(payload)


def _render_replies(replies: Any) -> str:
    if replies is None:
        return ""
    lines: list[str] = []
    for reply in replies:
        sample = getattr(reply, "ok", None)
        if sample is not None:
            payload = getattr(sample, "payload", None)
            lines.append(_payload_text(payload))
            continue
        err = getattr(reply, "err", None)
        if err is not None:
            lines.append(f"error: {err}")
    return "\n".join(lines)


def new_zenoh_channel(
        session: Any,
        *,
        name: str = "zenoh",
        description: str | None = None,
) -> MutableChannel:
    """Build a zenoh connector channel over one already-open session.

    :param session: the host's `zenoh.Session`.
    :param name: channel name.
    :param description: channel description.
    """
    desc = description or "Zenoh connector — string pub/query/live over the host session."
    channel = new_channel(name=name, description=desc, uid=str(hash(session)))
    channel.build.instruction(_INSTRUCTION)

    @channel.build.command(name="pub", always_observe=False)
    async def pub(key: str, text__: str, timeout: float | None = None) -> str:
        """Publish one UTF-8 string to a zenoh key expression.

        :param key: the zenoh key expression.
        :param text__: the UTF-8 string payload.
        :param timeout: optional timeout in seconds for the call.
        """
        try:
            await _with_timeout(asyncio.to_thread(session.put, key, text__), timeout)
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}"
        return f"published {key}"

    @channel.build.command(name="query", always_observe=True)
    async def query(key: str, text__: str = "", timeout: float | None = None) -> str:
        """Query a zenoh key expression with an optional UTF-8 payload.

        :param key: the zenoh selector.
        :param text__: the query payload (empty for `<address>/manifest`).
        :param timeout: optional timeout in seconds for the call.
        :return: the reply texts joined by newlines; an error line for error replies.
        """
        try:
            replies = await _with_timeout(
                asyncio.to_thread(session.get, key, payload=text__, timeout=timeout),
                timeout,
            )
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}"
        return _render_replies(replies)

    @channel.build.command(name="live", always_observe=True)
    async def live(key: str, timeout: float | None = None) -> bool:
        """Whether the key has a live zenoh liveliness token.

        :param key: the zenoh key expression (usually a service address).
        :param timeout: optional timeout in seconds for the call.
        """
        try:
            replies = await _with_timeout(
                asyncio.to_thread(session.liveliness().get, key, timeout=timeout),
                timeout,
            )
        except Exception:
            return False
        # zenoh's `get()` returns a Handler, not a list: bool(handler) is always True,
        # so the replies must be consumed to know whether any token actually matched.
        return any(True for _ in replies)

    return channel


def build_zenoh_channel(
        *,
        name: str = "zenoh",
        description: str | None = None,
) -> ChannelFactory:
    """IoC factory for the zenoh connector — no session (or no zenoh) returns None."""

    def factory(container: IoCContainer) -> MutableChannel | None:
        try:
            import zenoh
        except ImportError:
            return None
        if not container.bound(zenoh.Session):
            return None
        session = container.get(zenoh.Session)
        if session is None:
            return None
        return new_zenoh_channel(session, name=name, description=description)

    return factory
