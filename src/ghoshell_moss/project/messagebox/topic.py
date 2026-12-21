"""Private topic transport for the message plane.

Topic is an implementation detail: nothing here is exported to the blueprint.
The bridge is a Matrix lifecycle object — ``async with bridge`` subscribes to the
topic and starts one consume task; ``__aexit__`` cancels it and closes the
subscriber. The bus stays synchronous; the bridge is the only async boundary.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable

from pydantic import Field

from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.core.blueprint.message_bus import Message, MessageStore
from ghoshell_moss.core.concepts.topic import (
    Subscriber,
    TopicClosedError,
    TopicModel,
    TopicService,
)

__all__ = ["MessageTopic", "TopicBridge"]


class MessageTopic(TopicModel):
    """The wire form of one stored message — shared with read-only observers.

    Defined once here; the bridge and read-only visualizers use the same schema.
    """

    msg_id: str
    room: str
    sender: str
    audience: list[str] = Field(default_factory=list)
    mentions: list[str] = Field(default_factory=list)
    body: str = ""
    tags: list[str] = Field(default_factory=list)
    message_type: str = ""
    sent_at: float

    @classmethod
    def topic_type(cls) -> str:
        return "messagebox/message"

    @classmethod
    def default_topic_name(cls) -> str:
        return "messagebox"

    @classmethod
    def from_message(cls, message: Message) -> "MessageTopic":
        return cls(
            msg_id=message.msg_id,
            room=message.room,
            sender=message.sender,
            audience=list(message.audience),
            mentions=list(message.mentions),
            body=message.body,
            tags=list(message.tags),
            message_type=message.message_type,
            sent_at=message.created_at,
        )

    def to_message(self) -> Message:
        return Message(
            msg_id=self.msg_id,
            room=self.room,
            sender=self.sender,
            audience=tuple(self.audience),
            mentions=tuple(self.mentions),
            body=self.body,
            tags=tuple(self.tags),
            message_type=self.message_type,
            created_at=self.sent_at,
        )


class TopicBridge:
    """Async lifecycle object: subscribe to the topic and feed the sync bus.

    ``__aenter__`` declares the subscriber, enters it, and starts one consume
    task. The consume loop awaits ``poll_model`` (no polling), appends the remote
    message off-loop with ``asyncio.to_thread``, and calls ``dispatch`` on the
    loop. ``__aexit__`` cancels the task and closes the subscriber.
    """

    def __init__(
        self,
        service: TopicService,
        topic_name: str,
        store: MessageStore,
        dispatch: Callable[[Message], None],
        *,
        maxsize: int = 512,
        logger: LoggerItf | None = None,
    ):
        self._service = service
        self._topic_name = topic_name
        self._store = store
        self._dispatch = dispatch
        self._maxsize = maxsize
        self._logger = logger or get_moss_logger()
        self._subscriber: Subscriber | None = None
        self._task: asyncio.Task | None = None

    async def __aenter__(self) -> "TopicBridge":
        self._subscriber = self._service.subscribe(
            self._topic_name,
            maxsize=self._maxsize,
            model=MessageTopic,
        )
        await self._subscriber.__aenter__()
        self._task = asyncio.create_task(
            self._consume(), name=f"messagebox-topic:{self._topic_name}"
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        subscriber = self._subscriber
        self._subscriber = None
        if subscriber is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await subscriber.close()

    async def _consume(self) -> None:
        assert self._subscriber is not None
        while True:
            try:
                topic = await self._subscriber.poll_model()
            except TopicClosedError:
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception("messagebox: topic poll failed")
                continue
            if topic is None:
                continue
            try:
                message = topic.to_message()
                stored = await asyncio.to_thread(self._store.append, message)
            except Exception:
                self._logger.exception("messagebox: failed to store a remote message")
                continue
            self._dispatch(stored)

    def publish(self, message: Message) -> None:
        """Publish one stored message — sync, safe to call from any thread."""
        self._service.pub(MessageTopic.from_message(message), name=self._topic_name)
