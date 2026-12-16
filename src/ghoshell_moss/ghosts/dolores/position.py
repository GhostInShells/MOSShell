"""Session position — where one session stands inside the ghost.

A position is a reading, not a person: one ghost, one trajectory, several positions. The ego
holds the Shell and faces the world; an emanation is a parallel position forked from it. The
epoch protocol delivers each session's position as the first block of its opening frame and
re-delivers the same block on every epoch rebuild, so a compaction cannot erase where the
session stands. The latest ``<session-position>`` in a record is authoritative — an inherited
prefix may carry older ones as history.

One structure serves both roles: ``address`` is the coordinate (``ego`` or
``emanation/<kind>/<name>``, which for an emanation is also its message-box account), the other
fields are the coordinates the session already holds, and ``paragraphs`` is the kind's own
content. The container is the protocol's; a kind never writes the frame around itself. Keep it
terse — no reassurance, no restatement, and nothing a channel already says: the tag explains
itself.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from ghoshell_moss.message import Message

__all__ = ["SESSION_POSITION_TAG", "SessionPosition"]

SESSION_POSITION_TAG = "session-position"

_ATTRIBUTE_KEYS = ("address", "session_id", "title", "cwd", "writable", "fork")


class SessionPosition(BaseModel):
    """Where a session stands: its address and coordinates, plus the kind's own paragraphs.

    ``address`` is ``ego`` or ``emanation/<kind>/<name>``. ``session_id`` and ``title`` name
    the concrete dsh session this position is running in (filled once the session exists).
    ``cwd`` / ``writable`` / ``fork`` / ``excluded`` are the remaining coordinates, rendered
    only when set. The message-box address is deliberately absent: an emanation's address is
    its account, and the messagebox channel already carries it.
    """

    address: str
    session_id: str = ""
    title: str = ""
    cwd: str = ""
    writable: str = ""
    fork: str = ""
    excluded: list[str] = Field(default_factory=list)
    paragraphs: list[str] = Field(default_factory=list)

    @field_validator("address")
    @classmethod
    def _check_address(cls, value: str) -> str:
        if value == "ego" or (
            value.startswith("emanation/") and value.count("/") == 2 and all(value.split("/"))
        ):
            return value
        raise ValueError("address must be `ego` or `emanation/<kind>/<name>`")

    @property
    def role(self) -> str:
        """``ego`` or ``emanation`` — derived from the address, never stored twice."""
        return "ego" if self.address == "ego" else "emanation"

    def attributes(self) -> dict[str, str]:
        """The protocol attributes — every coordinate that is set, address first."""
        attrs: dict[str, str] = {}
        for key in _ATTRIBUTE_KEYS:
            value = getattr(self, key)
            if value:
                attrs[key] = value
        if self.excluded:
            attrs["excluded"] = ",".join(self.excluded)
        return attrs

    def body(self) -> str:
        """The kind's own paragraphs — plain text, no protocol restatement."""
        parts = [text for text in ((p or "").strip() for p in self.paragraphs) if text]
        return "\n\n".join(parts)

    def as_message(self) -> Message:
        """The protocol container — ``<session-position ...>`` with the body when it has one."""
        message = Message.new(tag=SESSION_POSITION_TAG, attributes=self.attributes())
        body = self.body()
        if body:
            message.with_content(body)
        return message

    def render(self) -> str:
        """The rendered block as text (debug / tests)."""
        return self.as_message().to_content_string()
