"""The commit anchor — one typed addition carried by every memento commit.

A memento commit's ``metadata`` is an opaque dict by contract; the ghost's convention for
the session span a commit anchors lives here, once.  The span is a ``DshSessionRef`` stored
under the fixed addition keyword ``ref``::

    {"ref": {"session_id": "…", "start_turn": 0, "end_turn": 3, "end_seq": 42}}

Every writer (the ego memento, a memento control, an emanation) sets it through
``CommitAnchor``, and every reader (anchor resolution, beside debug, explorer pointers,
memento chat) loads it the same way.  The ego's existing history already carries the ``ref``
key, so older commits stay readable: a missing ``end_seq`` falls back to the end turn.

``parse_anchor`` / ``format_anchor`` spell the coordinate the ego-facing surface passes
around: ``owner/coord`` — or a bare ``coord`` that resolves on the default owner.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor, DshSessionRef
from ghoshell_moss.message import Addition

__all__ = ["CommitAnchor", "format_anchor", "parse_anchor"]


class CommitAnchor(Addition):
    """A commit's session anchor — the standard typed addition inside ``metadata``."""

    ref: DshSessionRef

    @classmethod
    def keyword(cls) -> str:
        """The fixed metadata key — the one the ego's existing commits already carry."""
        return "ref"

    @classmethod
    def from_normalize(cls, data: Any, throw: bool = False) -> "CommitAnchor | None":
        if not isinstance(data, dict):
            return None
        try:
            return cls(ref=DshSessionRef.model_validate(data))
        except ValidationError:
            if throw:
                raise
            return None

    def normalize(self) -> Any:
        return self.ref.model_dump(mode="json", exclude_none=True)

    @classmethod
    def of(cls, commit: Any) -> "CommitAnchor | None":
        """Read the anchor from a CommitView, a CommitRef, or a raw metadata dict."""
        if commit is None:
            return None
        if isinstance(commit, dict):
            return cls.from_normalize(commit.get(cls.keyword()))
        ref = getattr(commit, "ref", None)
        metadata = getattr(ref, "metadata", None) if ref is not None else None
        if not isinstance(metadata, dict):
            metadata = getattr(commit, "metadata", None)
        if not isinstance(metadata, dict):
            return None
        return cls.from_normalize(metadata.get(cls.keyword()))

    def put(self, metadata: dict[str, Any]) -> None:
        """Write this anchor into a metadata dict under its fixed key."""
        metadata[self.keyword()] = self.normalize()

    def session_anchor(self) -> DshSessionAnchor:
        """The point anchor at this span's end: exact seq when recorded, else the end turn.

        ``DshSessionAnchor.from_ref`` keeps the turn fallback for older ego commits that
        recorded no ``end_seq``; the seq stays None there and the reader cuts by turn.
        """
        return DshSessionAnchor.from_ref(self.ref, at="end")


def format_anchor(owner: str, coord: str) -> str:
    """``owner/coord`` — the anchor coordinate as the ego-facing surface writes it."""
    return f"{owner}/{coord}"


def parse_anchor(anchor: str) -> tuple[str | None, str]:
    """``owner/coord`` or a bare ``coord`` → ``(owner, coord)``; bad shapes raise ValueError."""
    text = (anchor or "").strip()
    if not text:
        raise ValueError("anchor coordinate must not be empty")
    if "/" in text:
        owner, _, coord = text.partition("/")
        owner = owner.strip()
        coord = coord.strip()
        if not owner or not coord or "/" in coord:
            raise ValueError(f"anchor must be `owner/coord` or `coord`, got {anchor!r}")
        return owner, coord
    return None, text
