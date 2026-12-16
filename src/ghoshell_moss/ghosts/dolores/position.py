"""Session position — where one session stands inside the ghost.

A position is a reading, not a person: one ghost, one trajectory, several positions. The ego
holds the Shell and faces the world; an emanation is a parallel position forked from it. The
epoch protocol delivers each session's position as the first block of its opening frame and
re-delivers the same block on every epoch rebuild, so a compaction cannot erase where the
session stands. The latest ``<session-position>`` in a record is authoritative — an inherited
prefix may carry older ones as history.

One structure serves both roles: ``role`` names which position, the coordinates are the facts
the session itself holds, and ``paragraphs`` is the kind's own content. The container and its
attributes are the protocol's; a kind never writes the frame around itself. The body stays
terse — no reassurance, no restatement: the tag explains itself.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ghoshell_moss.message import Message

__all__ = ["SESSION_POSITION_TAG", "SessionPosition"]

SESSION_POSITION_TAG = "session-position"

_ATTRIBUTE_KEYS = ("name", "kind", "cwd", "writable", "mailbox", "fork")


class SessionPosition(BaseModel):
    """Where a session stands: role, coordinates and its own body paragraphs.

    Both positions hold one of these. ``role`` is ``ego`` (holds the Shell) or ``emanation``
    (a parallel position forked from it). The coordinate fields are optional and rendered as
    attributes only when set; ``paragraphs`` are the kind's own prose placed inside the
    protocol container.
    """

    role: Literal["ego", "emanation"]
    ghost: str
    name: str = ""
    kind: str = ""
    cwd: str = ""
    writable: str = ""
    mailbox: str = ""
    fork: str = ""
    excluded: list[str] = Field(default_factory=list)
    paragraphs: list[str] = Field(default_factory=list)

    def attributes(self) -> dict[str, str]:
        """The protocol attributes — role and ghost first, then every coordinate that is set."""
        attrs: dict[str, str] = {"role": self.role, "ghost": self.ghost}
        for key in _ATTRIBUTE_KEYS:
            value = getattr(self, key)
            if value:
                attrs[key] = value
        if self.excluded:
            attrs["excluded"] = ",".join(self.excluded)
        return attrs

    def body(self) -> str:
        """The protocol lines plus the kind paragraphs — plain text, no reassurance."""
        lines: list[str] = []
        if self.role == "emanation" and self.cwd:
            if self.writable:
                lines.append(
                    f"We run in {self.cwd}: paths resolve against it, reads reach the whole "
                    f"project, and writes stop at {self.writable}. The boundary is already set "
                    f"— do not widen it."
                )
            else:
                lines.append(
                    f"We run in {self.cwd}: paths resolve against it and reads reach the whole "
                    "project. This session cannot write."
                )
        if self.excluded:
            names = ", ".join(f"`{tool}`" for tool in self.excluded)
            lines.append(
                f"Disabled tools: {names} — they stay on the menu; a call returns a refusal."
            )
        for paragraph in self.paragraphs:
            text = (paragraph or "").strip()
            if text:
                lines.append(text)
        return "\n\n".join(lines)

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
