"""The idle message-box hint — the notice level decides whether a parked run wakes.

The session subscribes to its own account's box; the callback runs on the sender's thread and
sets the loop's event. `archive` never wakes; `hint` does. The test opens the hint
subscription without a dsh, then drives a real local bus.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest
from ghoshell_container import Container

from ghoshell_moss.core.blueprint.message_bus import MessageBus
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationInfo
from ghoshell_moss.ghosts.dolores.emanation.session import DshEmanationSession
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore

ACCOUNT = "emanation/explorer/topic"


def _ctx(tmp_path: Path) -> DoloresContext:
    async def _refresh() -> None:
        return None

    project = tmp_path / "project"
    ghost = project / ".moss" / "ghost"
    project.mkdir(parents=True)
    ghost.mkdir(parents=True)
    return DoloresContext(
        project_home=project,
        project_name="moss",
        name="moss",
        mode="default",
        instruction=lambda: "the ghost's face",
        memories=lambda: [],
        refresh_memory=_refresh,
        ghost_home=ghost,
    )


def _session(tmp_path: Path, bus: MessageBus) -> DshEmanationSession:
    container = Container()
    container.set(MessageBus, bus)
    session = DshEmanationSession(
        None,  # no dsh; the hint subscription does not need one
        info=EmanationInfo(kind="explorer", name="topic", description="a topic"),
        ctx=_ctx(tmp_path),
        workspace=tmp_path,
        parent_container=container,
        logger=logging.getLogger("test"),
    )
    session.open_messagebox()
    return session


@pytest.mark.asyncio
async def test_a_hint_room_wakes_the_session(tmp_path: Path):
    bus = LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss",
    )
    try:
        session = _session(tmp_path, bus)
        owner = bus.account()
        room = owner.room("table")
        room.add(ACCOUNT, notice_level="hint")

        room.send("hello")

        hint = await session.wait_messagebox_hint(2.0)
        assert hint is not None
        assert "ghost/moss:table" in hint.to_content_string()
        assert "hint" in hint.to_content_string()
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_an_archived_room_does_not_wake_the_session(tmp_path: Path):
    bus = LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss",
    )
    try:
        session = _session(tmp_path, bus)
        owner = bus.account()
        room = owner.room("table")
        room.add(ACCOUNT, notice_level="archive")

        room.send("for the record")

        assert await session.wait_messagebox_hint(0.1) is None
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_read_inbox_drains_unread_inbox_messages_and_lists_other_hint_rooms(tmp_path: Path):
    bus = LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss",
    )
    try:
        session = _session(tmp_path, bus)
        owner = bus.account()
        owner.send(ACCOUNT, "go left")
        room = owner.room("table")
        room.add(ACCOUNT, notice_level="hint")
        room.send("other news")

        messages, others = session.read_inbox()

        assert [message.body for message in messages] == ["go left"]
        assert messages[0].sender == "ghost/moss"
        assert others == ["ghost/moss:table"]
        again, _ = session.read_inbox()
        assert again == []
    finally:
        bus.close()


@pytest.mark.asyncio
async def test_a_system_message_does_not_wake_a_hint_room(tmp_path: Path):
    bus = LocalMessageBus(
        SqliteMessageStore(tmp_path / "messagebox.db"), default_account="ghost/moss",
    )
    try:
        session = _session(tmp_path, bus)
        owner = bus.account()
        room = owner.room("table")
        room.add(ACCOUNT, notice_level="hint")

        room.send("lifecycle line", message_type="system/lifecycle")
        assert await session.wait_messagebox_hint(0.1) is None

        room.send("real news")
        hint = await session.wait_messagebox_hint(2.0)
        assert hint is not None
    finally:
        bus.close()
