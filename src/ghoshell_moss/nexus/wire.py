"""Wire helpers for nexus — moss-message serialization + the loopback control client.

The nexus runtime encodes a rich message body as jsonl of serialized moss ``Message``s and
tags it with :data:`MOSS_MESSAGE_TYPE`. A reader that knows the type decodes it back to
``Message`` objects (content blocks, images included); a plain reader still sees text.

The control channel between ``moss nexus interpret`` and the runtime is one JSON line over a
loopback TCP socket::

    {"op": "interpret", "ctml": "...", "interrupt": false, "token": "..."}
    {"ok": true, "accepted": true, "pending": 0}
"""

from __future__ import annotations

import json
import socket
from typing import Iterable

from ghoshell_moss.message import Message, Text

__all__ = [
    "MOSS_MESSAGE_TYPE",
    "messages_to_text",
    "encode_messages",
    "decode_messages",
    "send_interpret_request",
]

MOSS_MESSAGE_TYPE = "moss/message-jsonl"
"""``message_type`` of a body that is jsonl of serialized moss ``Message`` objects."""


def messages_to_text(messages: Iterable[Message]) -> str:
    """Project messages to plain text — text contents only, in order."""
    parts: list[str] = []
    for message in messages:
        for content in message.as_contents(with_meta=True, join_text=True):
            text = Text.from_content(content)
            if text is not None:
                parts.append(text.text)
    return "\n".join(parts)


def encode_messages(messages: Iterable[Message]) -> str:
    """Serialize messages as jsonl — one moss ``Message`` per line."""
    return "\n".join(message.model_dump_json(exclude_none=True) for message in messages)


def decode_messages(body: str) -> list[Message]:
    """Decode a jsonl body produced by :func:`encode_messages`."""
    return [
        Message.model_validate_json(line)
        for line in body.splitlines()
        if line.strip()
    ]


def send_interpret_request(
        host: str,
        port: int,
        ctml: str,
        *,
        interrupt: bool = False,
        token: str = "",
        timeout: float = 10.0,
) -> dict:
    """Send one ``interpret`` request to a nexus control port and return its JSON reply.

    Never raises on transport errors — they come back as ``{"ok": False, "error": ...}``.
    """
    payload: dict = {"op": "interpret", "ctml": ctml, "interrupt": bool(interrupt)}
    if token:
        payload["token"] = token
    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as sock:
            sock.sendall(data)
            with sock.makefile("rb") as stream:
                line = stream.readline()
    except OSError as error:
        return {"ok": False, "error": f"cannot reach nexus: {error}"}
    if not line:
        return {"ok": False, "error": "nexus closed the connection with no reply"}
    try:
        return json.loads(line.decode("utf-8", "replace"))
    except json.JSONDecodeError as error:
        return {"ok": False, "error": f"bad nexus reply: {error}"}
