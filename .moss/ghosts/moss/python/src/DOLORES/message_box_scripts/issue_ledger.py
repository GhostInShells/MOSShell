"""Issue ledger — the keeper of the ghost's ``agent/issues/moss`` account.

An issue is the outside world knocking: a problem report, a request or a correction
about the ghost, its home or its mechanisms (see ``.features/issues/SKILL.md``).
Anyone may write to the issue account — a message to the bare address
``agent/issues/moss`` lands in its inbox room ``agent/issues/moss:inbox``.

This script is the account's keeper (a ``MessageBoxScript``):

- a message in the inbox that is not a directive opens issue ``#N`` (state ``open``);
- a message starting with ``ack #N`` / ``close #N`` / ``reopen #N`` moves it along
  ``open -> acknowledged -> closed`` (any acceptor may write it; the ghost resolves);
- every transition posts a receipt to the ledger room ``agent/issues/moss:ledger``,
  where the ghost (and anyone added) reads state; the *answer* itself goes in the
  inbox, where the reporter wrote, so the reporter sees it there;
- the ledger itself is a json file under ``<ghost_home>/runtime/issue_ledger.json`` —
  state, not a curated record; it grows on the local machine like the message-box db.

The inbox room's owner view is read-only by design, so receipts live in the ledger
room; on startup the keeper adds the ghost (``ghost/<name>``) to both rooms so it can
read the inbox and the receipts.

Run as its own process::

    .venv/bin/moss codex run .moss/ghosts/moss/python/src/DOLORES/message_box_scripts/issue_ledger.py
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from ghoshell_moss.caps.message_box import MessageBoxScript
from ghoshell_moss.core.blueprint.message_bus import MessageBox, inbox_address

SELF_IDENTITY = "agent/issues/moss"
LEDGER_ROOM = "ledger"

STATE_OPEN = "open"
STATE_ACKNOWLEDGED = "acknowledged"
STATE_CLOSED = "closed"

_DIRECTIVE = re.compile(r"^\s*(ack|acknowledge|close|reopen|list)\b\s*#?(\d*)", re.IGNORECASE)
_VERB_STATE = {
    "ack": STATE_ACKNOWLEDGED,
    "acknowledge": STATE_ACKNOWLEDGED,
    "close": STATE_CLOSED,
    "reopen": STATE_OPEN,
}

ANNOUNCEMENT = (
    "ghost issues — write anything for the ghost (a problem, a request, a correction) "
    "to agent/issues/moss. The keeper posts receipts here: [issue #N] open / "
    "acknowledged / closed. To move an issue, write `ack #N`, `close #N` or "
    "`reopen #N` to agent/issues/moss; `list` prints the ledger."
)
DESCRIPTION = "ghost issues ledger — state receipts for the agent/issues/moss inbox"


def _default_ledger_path() -> Path:
    from ghoshell_moss.core.blueprint.environment import Environment

    try:
        env = Environment.discover(bootstrap=False)
    except Exception:  # noqa: BLE001 — standalone test run without a sealed env
        return Path("issue_ledger.json")
    if not env.no_ghost:
        return env.ghost_home / "runtime" / "issue_ledger.json"
    return env.workspace.runtime().abspath() / "issue_ledger.json"


class IssueLedgerCore:
    """The ledger's data: one json file, no threads, callable from any loop."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._data = self._load()

    # -- persistence --------------------------------------------------------
    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"version": 1, "next_id": 1, "issues": {}}
        except (json.JSONDecodeError, OSError):
            # A broken ledger must not silently vanish: keep the bad file beside it.
            bad = self.path.with_name(self.path.name + ".broken")
            try:
                self.path.replace(bad)
            except OSError:
                pass
            return {"version": 1, "next_id": 1, "issues": {}}
        if not isinstance(data, dict) or not isinstance(data.get("issues"), dict):
            return {"version": 1, "next_id": 1, "issues": {}}
        data.setdefault("next_id", 1)
        return data

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    # -- reads ---------------------------------------------------------------
    def issues(self) -> list[dict[str, Any]]:
        return [self._data["issues"][key] for key in sorted(self._data["issues"], key=int)]

    def summary(self) -> str:
        rows = self.issues()
        if not rows:
            return "[issues] none"
        lines = [f"[issues] {len(rows)} total"]
        for issue in rows:
            first = str(issue.get("body", "")).splitlines()[0][:70]
            lines.append(f"  #{issue['id']} {issue['state']} — {first}")
        return "\n".join(lines)

    # -- writes --------------------------------------------------------------
    def apply(
        self,
        *,
        sender: str,
        body: str,
        seq: int = 0,
        room: str = "",
        now: float | None = None,
    ) -> str | None:
        """Apply one inbox message; return the receipt text (or None when ignored)."""
        text = (body or "").strip()
        if not text or sender == SELF_IDENTITY:
            return None
        at = time.time() if now is None else now

        match = _DIRECTIVE.match(text)
        if match:
            verb = match.group(1).lower()
            number_text = match.group(2)
            if verb == "list":
                return self.summary()
            if not number_text:
                return f"[issues] `{verb}` needs an issue number, e.g. `{verb} #1`"
            number = int(number_text)
            issue = self._data["issues"].get(str(number))
            if issue is None:
                return f"[issue #{number}] not found"
            state = _VERB_STATE[verb]
            previous = issue["state"]
            issue["state"] = state
            issue["updated_at"] = at
            issue["history"].append({"state": state, "by": sender, "at": at, "seq": seq})
            self._save()
            word = {STATE_OPEN: "reopened", STATE_ACKNOWLEDGED: "acknowledged",
                    STATE_CLOSED: "closed"}[state]
            return f"[issue #{number}] {word} by {sender} (was {previous})"

        number = int(self._data.get("next_id", 1))
        self._data["next_id"] = number + 1
        self._data["issues"][str(number)] = {
            "id": number,
            "state": STATE_OPEN,
            "reporter": sender,
            "body": text,
            "room": room,
            "seq": seq,
            "created_at": at,
            "updated_at": at,
            "history": [{"state": STATE_OPEN, "by": sender, "at": at, "seq": seq}],
        }
        self._save()
        summary = text.splitlines()[0].strip()
        if len(summary) > 80:
            summary = summary[:77] + "..."
        return f"[issue #{number}] open — {summary} (reported by {sender})"


class IssueLedger(MessageBoxScript):
    """The ``agent/issues/moss`` account: read the inbox, keep the ledger, post receipts."""

    identity = SELF_IDENTITY

    def __init__(
        self,
        ledger_path: Path | str | None = None,
        poll: float = 1.0,
        ghost: str | None = None,
    ) -> None:
        self._ledger_path = Path(ledger_path) if ledger_path else None
        self.poll = poll
        self._ghost = ghost

    async def run(self, matrix, box: MessageBox) -> None:  # type: ignore[override]
        core = IssueLedgerCore(self._ledger_path or _default_ledger_path())
        inbox = inbox_address(box.address)
        ledger_room = self._prepare_rooms(box, inbox, self._ghost)
        print(f"[issue-ledger] inbox={inbox} ledger={ledger_room} path={core.path}", flush=True)
        while True:
            message = await box.wait(inbox, timeout=self.poll)
            if message is None:
                continue
            self.drain(box, core, inbox, ledger_room)

    def drain(
        self,
        box: MessageBox,
        core: IssueLedgerCore,
        inbox: str,
        ledger_room: str,
        limit: int = 200,
    ) -> int:
        """Read what is unread in the inbox and apply every message."""
        receipts = 0
        for message in box.read(inbox, limit=limit):
            receipt = core.apply(
                sender=message.sender,
                body=message.body,
                seq=message.seq,
                room=message.room,
            )
            if receipt:
                box.send(ledger_room, receipt)
                receipts += 1
        return receipts

    @staticmethod
    def _prepare_rooms(box: MessageBox, inbox: str, ghost: str | None = None) -> str:
        """Create the ledger room and make sure the ghost can read both rooms."""
        room = box.room(LEDGER_ROOM)
        ledger_room = room.address
        if room.description != DESCRIPTION:
            room.set_description(DESCRIPTION)
        if room.announcement != ANNOUNCEMENT:
            room.set_announcement(ANNOUNCEMENT)
        if ghost is None:
            try:
                ghost = MessageBoxScript.ghost_identity()
            except Exception:  # noqa: BLE001 — no ghost in this process: leave the rooms to the caller
                ghost = ""
        if ghost:
            inbox_room = box.room_at(inbox)
            inbox_room.add(ghost, roles=("ghost",), alias="ghost")
            room.add(ghost, roles=("ghost",), alias="ghost")
        return ledger_room


def main() -> None:
    IssueLedger().main("issue-ledger", "Issue ledger for the ghost — agent/issues/moss")


if __name__ == "__main__":
    main()
