"""Tests for the nexus registry — the workspace-local name -> control port map."""

import os

from ghoshell_moss.message import Message
from ghoshell_moss.nexus.registry import NexusRegistry
from ghoshell_moss.nexus.wire import messages_to_text


def test_write_read_list_remove(tmp_path):
    registry = NexusRegistry(tmp_path)
    assert registry.list() == {}
    assert registry.read("alpha") is None

    registry.write("alpha", {"name": "alpha", "url": "http://127.0.0.1:1", "pid": os.getpid()})
    registry.write("beta", {"name": "beta", "url": "http://127.0.0.1:2", "pid": os.getpid()})
    assert registry.read("alpha")["url"] == "http://127.0.0.1:1"
    assert set(registry.list()) == {"alpha", "beta"}

    registry.remove("alpha")
    assert registry.read("alpha") is None
    assert set(registry.list()) == {"beta"}


def test_stale_entry_is_not_live(tmp_path):
    registry = NexusRegistry(tmp_path)
    registry.write("dead", {"name": "dead", "url": "http://127.0.0.1:1", "pid": 999999999})
    registry.write("alive", {"name": "alive", "url": "http://127.0.0.1:2", "pid": os.getpid()})
    assert set(registry.live_entries()) == {"alive"}
    assert not NexusRegistry.is_alive(None)
    assert not NexusRegistry.is_alive(0)


def test_registry_lives_under_workspace_runtime_cache(tmp_path):
    registry = NexusRegistry(tmp_path)
    assert registry.directory == tmp_path / "runtime" / "cache" / "nexus"


def test_messages_to_text_projects_text_contents():
    messages = [
        Message.new(tag="events").with_content("<events>"),
        Message.new(tag="command").with_content("hello"),
    ]
    text = messages_to_text(messages)
    assert "hello" in text
