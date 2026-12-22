"""Quick replies — named CTML snippets the ego can fire by key.

The ghost's ``reply_first`` habit (say a short line before the work) costs a decision, not
tokens: writing ``<say>…</say>`` by hand is cheap, deciding to open the turn with it is not.
A quick reply turns that decision into a lookup: a table of ``key → CTML`` that is shown on
the ghost channel's notice (so the ego sees it without asking) and executed by key.

Two slots exist:

- **preset** — declared in the startup document, lives for the whole session; fired by
  ``moss_reply_first(quick=KEY)``.
- **prepared** — one CTML set by ``moss_wait_next(prepare=...)``; fired by a bare
  ``moss_reply_first()`` (no key). One-shot, and replaced or cleared by the next
  ``moss_wait_next``.

The notice is the budget: it is rendered into every epoch frame, so it must stay short.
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


_PREPARED_DESCRIPTION = "the CTML prepared by the last moss_wait_next"


class QuickReplies:
    """The preset table and the single prepared CTML slot."""

    def __init__(self, preset: Iterable[QuickReply] | Mapping[str, QuickReply] = ()) -> None:
        self._preset: dict[str, QuickReply] = {}
        if isinstance(preset, Mapping):
            self._preset = {k: v for k, v in preset.items() if k}
        else:
            for reply in preset:
                if reply.key:
                    self._preset[reply.key] = reply
        self._prepared: QuickReply | None = None

    # ── lookup ───────────────────────────────────────────────────────────

    def resolve(self, key: str) -> QuickReply | None:
        return self._preset.get(key)

    def drop(self, key: str) -> QuickReply | None:
        """Remove a failed preset entry."""
        return self._preset.pop(key, None)

    def keys(self) -> list[str]:
        return list(self._preset.keys())

    # ── prepared slot ────────────────────────────────────────────────────

    @property
    def prepared(self) -> QuickReply | None:
        return self._prepared

    def set_prepared(self, ctml: str) -> None:
        """Set (or clear, when empty) the one CTML the next bare reply_first fires."""
        text = (ctml or "").strip()
        self._prepared = (
            QuickReply(key="prepared", description=_PREPARED_DESCRIPTION, ctml=text)
            if text
            else None
        )

    def take_prepared(self) -> QuickReply | None:
        """Consume the prepared CTML — it is one-shot."""
        reply, self._prepared = self._prepared, None
        return reply

    def clear_prepared(self) -> None:
        self._prepared = None

    # ── the notice ───────────────────────────────────────────────────────

    def notice(self) -> str | None:
        """The list shown on the ghost channel's notice; None when both slots are empty."""
        if not self._preset and self._prepared is None:
            return None
        lines: list[str] = [
            "moss_reply_first(quick=KEY) fires a preset; moss_reply_first() fires the prepared CTML:"
        ]
        if self._prepared is not None:
            lines.append(f"prepared: {self._prepared.ctml}")
        lines.extend(self._render(self._preset))
        return "\n".join(lines)

    def _render(self, table: Mapping[str, QuickReply]) -> list[str]:
        if not table:
            return []
        entries = list(table.values())
        shown = entries[:MAX_NOTICE_LINES]
        out = ["preset:"]
        for reply in shown:
            out.append(f"  {reply.key} · {reply.description} → {reply.ctml}")
        if len(entries) > len(shown):
            out.append(f"  (+{len(entries) - len(shown)} more — not listed)")
        return out
