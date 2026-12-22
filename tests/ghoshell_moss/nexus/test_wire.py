"""Tests for the nexus wire helpers — moss-message jsonl + the loopback interpret client."""

from __future__ import annotations

import asyncio
import json

import pytest

from ghoshell_moss.message import Message
from ghoshell_moss.nexus.wire import (
    decode_messages,
    encode_messages,
    send_interpret_request,
)


def test_messages_jsonl_roundtrip():
    messages = [
        Message.new(tag="events").with_content("<events>"),
        Message.new(tag="command").with_content("hello"),
    ]
    body = encode_messages(messages)
    decoded = decode_messages(body)

    assert len(decoded) == 2
    assert "hello" in decoded[1].to_content_string()


@pytest.mark.asyncio
async def test_send_interpret_request_roundtrip_over_loopback():
    seen: dict = {}

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        line = await reader.readline()
        seen["request"] = json.loads(line.decode("utf-8"))
        writer.write(b'{"ok": true, "accepted": true, "pending": 1}\n')
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = int(server.sockets[0].getsockname()[1])
    try:
        response = await asyncio.to_thread(
            send_interpret_request, "127.0.0.1", port, "<matrix.nodes:list/>",
            interrupt=True, token="tok",
        )
    finally:
        server.close()
        await server.wait_closed()

    assert response == {"ok": True, "accepted": True, "pending": 1}
    assert seen["request"]["op"] == "interpret"
    assert seen["request"]["ctml"] == "<matrix.nodes:list/>"
    assert seen["request"]["interrupt"] is True
    assert seen["request"]["token"] == "tok"
