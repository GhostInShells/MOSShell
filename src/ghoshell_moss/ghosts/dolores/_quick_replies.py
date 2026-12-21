"""Quick replies — named CTML snippets the ego can fire by key.

The ghost's ``reply_first`` habit (say a short line before the work) costs a decision, not
tokens: writing ``<say>…</say>`` by hand is cheap, deciding to open the turn with it is not.
A quick reply turns that decision into a lookup: a table of ``key → CTML`` that is shown on
the ghost channel's notice (so the ego sees it without asking) and executed by key.

Two tables exist, one key space:

- **preset** — declared in the startup document, lives for the whole session.
- **temporary** — declared by ``moss_wait_next(quick_replies=[...])`` for the wait it opens;
  replaced by the next ``moss_wait_next`` and consumed (one-shot) when used.

Temporary entries shadow preset entries of the same key. The notice is the budget: it is
rendered into every epoch frame, so it must stay short.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from pydantic import BaseModel, Field, field_validator

__all__ = [
    "QuickReply",
    "QuickReplyDoc",
    "QuickReplies",
    "MAX_NOTICE_LINES",
]

MAX_NOTICE_LINES = 20
"""At most this many entries are rendered on the notice — the rest is pointed at, not listed."""


@dataclass(frozen=True)
class QuickReply:
    """One resolved quick reply: what to show and what to run."""

    key: str
    description: str
    ctml: str


class QuickReplyDoc(BaseModel):
    """The document shape — one entry in the startup yaml or in ``wait_next(quick_replies=[])``.

    A plain string is accepted where the model (or a hand-written yaml) only wants a spoken
    line: it becomes ``<say>the string</say>``.
    """

    description: str = Field(default="", description="What this reply says or does, one line.")
    ctml: str = Field(default="", description="The CTML it fires; empty = `<say>description</say>`.")
    key: str = Field(default="", description="Its key (only for list-shaped declarations).")

    @field_validator("description", "ctml", "key", mode="before")
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        return "" if value is None else value

    def to_quick_reply(self, key: str = "") -> QuickReply:
        resolved_key = (key or self.key).strip()
        text = self.description.strip()
        ctml = self.ctml.strip() or f"<say>{text}</say>"
        return QuickReply(key=resolved_key, description=text or ctml, ctml=ctml)


def coerce_doc(raw: object) -> QuickReplyDoc:
    """Parse one entry written either as a mapping or as a bare string."""
    if isinstance(raw, QuickReplyDoc):
        return raw
    if isinstance(raw, str):
        return QuickReplyDoc(description=raw.strip())
    if isinstance(raw, Mapping):
        return QuickReplyDoc.model_validate(dict(raw))
    return QuickReplyDoc.model_validate(raw)


class QuickReplies:
    """The two tables (preset + temporary) and the key lookup over them."""

    def __init__(self, preset: Iterable[QuickReply] | Mapping[str, QuickReply] = ()) -> None:
        self._preset: dict[str, QuickReply] = {}
        if isinstance(preset, Mapping):
            self._preset = {k: v for k, v in preset.items() if k}
        else:
            for reply in preset:
                if reply.key:
                    self._preset[reply.key] = reply
        self._temp: dict[str, QuickReply] = {}

    # ── lookup ───────────────────────────────────────────────────────────

    def resolve(self, key: str) -> QuickReply | None:
        """Temporary shadows preset."""
        return self._temp.get(key) or self._preset.get(key)

    def take(self, key: str) -> QuickReply | None:
        """Resolve and consume: a temporary entry is one-shot, a preset entry stays."""
        reply = self.resolve(key)
        if reply is not None:
            self.consume(key)
        return reply

    def consume(self, key: str) -> None:
        """Drop a temporary entry after it ran — a preset entry stays."""
        self._temp.pop(key, None)

    def drop(self, key: str) -> QuickReply | None:
        """Remove a failed entry: the temporary one if it shadows, else the preset one."""
        if key in self._temp:
            return self._temp.pop(key)
        return self._preset.pop(key, None)

    def keys(self) -> list[str]:
        seen: dict[str, None] = {}
        for key in (*self._temp.keys(), *self._preset.keys()):
            seen.setdefault(key, None)
        return list(seen.keys())

    # ── mutation ─────────────────────────────────────────────────────────

    def set_temp(self, replies: Iterable[QuickReply]) -> None:
        self._temp = {reply.key: reply for reply in replies if reply.key}

    def clear_temp(self) -> None:
        self._temp = {}

    # ── the notice ───────────────────────────────────────────────────────

    def notice(self) -> str | None:
        """The one-line-each list shown on the ghost channel's notice; None when empty."""
        if not self._preset and not self._temp:
            return None
        lines: list[str] = []
        lines.append("moss_reply_first(quick=KEY) fires the listed CTML:")
        lines.extend(self._render(self._temp, temporary=True))
        lines.extend(self._render(self._preset, temporary=False))
        return "\n".join(lines)

    def _render(self, table: Mapping[str, QuickReply], *, temporary: bool) -> list[str]:
        if not table:
            return []
        entries = list(table.values())
        shown = entries[:MAX_NOTICE_LINES]
        out = [f"{'temporary' if temporary else 'preset'}:"]
        for reply in shown:
            text = f"  {reply.key} · {reply.description} → {reply.ctml}"
            out.append(text)
        if len(entries) > len(shown):
            out.append(f"  (+{len(entries) - len(shown)} more — not listed)")
        return out
