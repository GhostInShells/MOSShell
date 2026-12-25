"""CardStore — the single source of truth both faces read and write.

The channel drives it from the model side, the web surface from the human side,
and neither talks to the other directly; every frame the browser sees is derived
from this store. Verdicts are the one place where the two sides must rendezvous:
the channel's background task parks on a future the store hands out, and the web
surface settles it. That future lives here rather than in either face because
"has this card been decided" is card state, not channel or surface state.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from .card import Card, CardState, CardType, Thread

__all__ = ["CardStore", "CardLog", "Mode"]


class Mode:
    """The two global postures. Plain constants — the wire format is the string.

    Approval is the default; trust is scoped (``Thread.auto`` per thread, accepted
    rules per pattern) and, above both, a whole-terminal hand-over the human can
    flip. That last one is not a third mode: it is the same posture with the
    question already answered, and only the human's surface can set it.
    """

    APPROVAL = "approval"
    """Every command waits for a human verdict unless its thread is auto or an
    accepted rule matches. The default."""

    DISABLED = "disabled"
    """The channel's commands drop out of the model's interface entirely."""

    ALL = (APPROVAL, DISABLED)


_TAIL_LINES = 400
"""How many output lines stay in memory per card. The complete record is the
output file; this is only what ``read()`` and a late-connecting client need."""

_MAX_CARDS = 100
"""How many cards stay in memory. The store only evicts settled cards, so a
long-running command is never dropped out from under its process; the audit log
is the durable record once a card leaves memory."""


class CardLog:
    """Append-only audit trail: one JSON line per settled card, date-rotated.

    Lives inside the cell's gitignored runtime dir. It is never replayed — cards
    are ephemeral and the in-memory store is the source of truth; this is the
    historical record that survives eviction and restarts.
    """

    def __init__(self, log_dir: str | Path) -> None:
        self._dir = Path(log_dir)

    def append(self, card: Card) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        day = datetime.fromtimestamp(time.time()).strftime("%Y-%m-%d")
        record = {**card.view(), "logged_at": time.time()}
        with (self._dir / f"{day}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class CardStore:
    """Cards, threads, rules and the global mode.

    :param root: the only subtree commands may run in. A thread's cwd must
        resolve inside it.
    :param outputs_dir: where per-card output files are written. Created on
        demand.
    :param log_dir: where the append-only audit trail goes. None = no audit log.
    """

    def __init__(
        self,
        *,
        root: str | Path,
        outputs_dir: str | Path,
        log_dir: str | Path | None = None,
    ) -> None:
        self._root = Path(root).resolve()
        self._outputs_dir = Path(outputs_dir)
        self._log = CardLog(log_dir) if log_dir is not None else None
        self._threads: dict[str, Thread] = {}
        self._threads["root"] = Thread(name="root", cwd=str(self._root))
        self._cards: dict[int, Card] = {}
        self._order: list[int] = []
        self._rules: list[Card] = []
        # Trust starts on: the host sandbox is the boundary now, and a terminal
        # that asks on every command is friction the model has to narrate around.
        # The human can still flip it off on the surface.
        self._global_trust = True
        self._mode = Mode.APPROVAL
        self._waiters: dict[int, asyncio.Future] = {}
        self._verdicts: dict[int, str] = {}
        self._counter = 0
        self._listeners: list[Callable[[], None]] = []

    def _trim(self) -> None:
        """Evict the oldest settled cards past the cap, never a running one.

        A running card anywhere in the list must not be dropped — its process
        still writes back through ``set_state`` — so eviction scans past unsettled
        cards rather than only popping the front.
        """
        while len(self._order) > _MAX_CARDS:
            for i, cid in enumerate(self._order):
                card = self._cards.get(cid)
                if card is not None and card.settled:
                    self._order.pop(i)
                    self._cards.pop(cid, None)
                    self._waiters.pop(cid, None)
                    self._verdicts.pop(cid, None)
                    break
            else:
                return

    # -- mode ---------------------------------------------------------------

    @property
    def mode(self) -> str:
        return self._mode

    def global_trust(self) -> bool:
        """Whether the human has handed every approval on this terminal over."""
        return self._global_trust

    def set_global_trust(self, on: bool) -> bool:
        """Flip that hand-over. Only the human's surface calls this."""
        self._global_trust = bool(on)
        return self._global_trust

    def set_mode(self, mode: str) -> str:
        if mode not in Mode.ALL:
            raise ValueError(f"unknown mode {mode!r} (one of {list(Mode.ALL)})")
        self._mode = mode
        return self._mode

    @property
    def root(self) -> Path:
        return self._root

    @property
    def outputs_dir(self) -> Path:
        return self._outputs_dir

    def clear_outputs(self) -> int:
        """Drop every output file left by a previous run; returns how many went.

        Card ids restart at 1 in each process, so nothing on disk from an earlier
        run can be referenced by anything — a kept file is only a leak, and a
        grown directory is a memory leak with a slower clock. The audit trail
        lives in ``log_dir`` and is deliberately **not** touched here.
        """
        if not self._outputs_dir.is_dir():
            return 0
        gone = 0
        for path in self._outputs_dir.iterdir():
            if path.is_file():
                path.unlink(missing_ok=True)
                gone += 1
        return gone

    def output_path(self, card_id: int) -> Path:
        """The path the subprocess layer should write this card's full stdout to.

        The channel passes it into ``CaptureSpec(stdout_file=...)`` and, once the
        process ends, keeps the file only if it grew past the threshold. This
        store never touches these files itself — output is a runtime concern.
        """
        return self._outputs_dir / f"card_{card_id}.log"

    # -- threads ------------------------------------------------------------

    def open_thread(self, name: str, cwd: str, description: str = "") -> Thread:
        """Register a named working context. cwd must resolve inside the root."""
        if not name:
            raise ValueError("thread name is required")
        if name in self._threads:
            raise ValueError(f"thread {name!r} already exists")
        resolved = self._resolve_cwd(cwd or str(self._root))
        thread = Thread(name=name, cwd=resolved, description=description)
        self._threads[name] = thread
        return thread

    def get_thread(self, name: str) -> Thread | None:
        return self._threads.get(name)

    def threads(self) -> list[Thread]:
        return list(self._threads.values())

    def set_thread_auto(self, name: str, auto: bool) -> Thread:
        """Flip a thread's per-thread trust. Unknown name raises KeyError."""
        thread = self._threads[name]
        thread.auto = auto
        return thread

    def _resolve_cwd(self, cwd: str) -> str:
        path = Path(cwd)
        if not path.is_absolute():
            path = self._root / path
        resolved = path.resolve()
        if resolved != self._root and self._root not in resolved.parents:
            raise ValueError(
                f"cwd {cwd!r} escapes the root {self._root} — threads must stay inside it"
            )
        return str(resolved)

    # -- cards --------------------------------------------------------------

    def new_card(
        self,
        card_type: CardType,
        *,
        title: str = "",
        description: str = "",
        thread: str = "",
        cwd: str = "",
        level: str = "info",
    ) -> Card:
        self._counter += 1
        card = Card(
            id=self._counter,
            type=card_type,
            title=title,
            description=description,
            thread=thread,
            cwd=cwd,
            level=level,
        )
        self._cards[card.id] = card
        self._order.append(card.id)
        self._trim()
        return card

    def get(self, card_id: int) -> Card | None:
        return self._cards.get(card_id)

    def cards(self) -> list[Card]:
        return [self._cards[i] for i in self._order if i in self._cards]

    def clear(self, keep_running: bool = True) -> int:
        """Drop settled cards from the list — the history, not the work.

        A card that is still awaiting a verdict or still has a process behind it stays:
        clearing the screen must never hide a command that has not finished. What goes
        is the tail of things that already ended, which is the part that turns a
        terminal into a log nobody reads.
        """
        doomed = [c.id for c in self.cards() if c.settled or not keep_running]
        for cid in doomed:
            self._cards.pop(cid, None)
            self._waiters.pop(cid, None)
            self._verdicts.pop(cid, None)
        self._order = [cid for cid in self._order if cid not in set(doomed)]
        return len(doomed)

    def append_content(self, card_id: int, text: str) -> Card:
        card = self._require(card_id)
        card.content += text
        card.updated = time.time()
        return card

    def add_dialogue(self, card_id: int, author: str, text: str) -> Card:
        from .card import Dialogue

        card = self._require(card_id)
        card.dialogue.append(Dialogue(author=author, text=text))
        card.updated = time.time()
        return card

    def add_listener(self, callback: Callable[[], None]) -> None:
        """Fire ``callback`` whenever a card's state changes.

        The node uses this to mirror the store's doing onto its webview
        condition (action / awaiting); the store itself knows nothing of webviews.
        A listener that raises does not fail the state change.
        """
        self._listeners.append(callback)

    def _notify_listeners(self) -> None:
        for callback in list(self._listeners):
            try:
                callback()
            except Exception:
                pass

    def set_state(
        self, card_id: int, state: CardState, *, exit_code: int | None = None
    ) -> Card:
        card = self._require(card_id)
        was_settled = card.settled
        card.state = state
        card.updated = time.time()
        if exit_code is not None:
            card.exit_code = exit_code
        if card.settled:
            card.ended = card.updated
        if not was_settled and card.settled:
            if self._log is not None:
                self._log.append(card)
            self._trim()
        self._notify_listeners()
        return card

    def append_output(self, card_id: int, lines: list[str]) -> Card:
        """Record output lines into the bounded in-memory tail and count.

        No file is written here — the complete record is the subprocess layer's
        ``CaptureSpec(stdout_file=...)`` file, kept or dropped by the channel once
        the process ends (see ``output_path``).
        """
        card = self._require(card_id)
        if not lines:
            return card
        card.output_tail.extend(lines)
        if len(card.output_tail) > _TAIL_LINES:
            del card.output_tail[: len(card.output_tail) - _TAIL_LINES]
        card.output_chars += sum(len(line) for line in lines)
        card.updated = time.time()
        return card

    def output_text(self, card_id: int) -> str:
        return "".join(self._require(card_id).output_tail)

    def set_render(self, card_id: int, code: str) -> Card:
        """Set (or clear) a card's model-written output renderer."""
        card = self._require(card_id)
        card.render = (code or "").strip()
        card.updated = time.time()
        return card

    # -- verdicts -----------------------------------------------------------

    def waiter(self, card_id: int) -> asyncio.Future:
        """The future the channel parks on while a card awaits its verdict.

        The verdict is recorded separately from the future, so a verdict that
        lands before the channel has even parked is not lost: the waiter is
        created already-resolved.
        """
        future = self._waiters.get(card_id)
        if future is None:
            future = asyncio.get_running_loop().create_future()
            self._waiters[card_id] = future
            verdict = self._verdicts.get(card_id)
            if verdict is not None:
                future.set_result(verdict)
        return future

    def settle(self, card_id: int, verdict: str) -> bool:
        """Hand down a verdict on a pending card. False = already decided.

        Guarding here (not only in the UI) is what makes the actions debounce:
        once a card leaves ``awaiting`` every later accept/deny is a no-op.
        """
        card = self._cards.get(card_id)
        if card is None or card.state is not CardState.AWAITING:
            return False
        self._verdicts[card_id] = verdict
        future = self._waiters.get(card_id)
        if future is not None and not future.done():
            future.set_result(verdict)
        return True

    def _require(self, card_id: int) -> Card:
        card = self._cards.get(card_id)
        if card is None:
            raise KeyError(f"no card {card_id}")
        return card

    # -- rules --------------------------------------------------------------

    def activate_rule(self, card_id: int) -> Card:
        """An accepted rule card joins the live rule set."""
        card = self._require(card_id)
        if card.type is not CardType.RULE:
            raise ValueError(f"card {card_id} is not a rule")
        if not card.content.strip():
            raise ValueError(f"rule card {card_id} has an empty pattern")
        re.compile(card.content)
        if card.id not in [c.id for c in self._rules]:
            self._rules.append(card)
        return card

    def rules(self) -> list[Card]:
        return list(self._rules)

    def match_rule(self, command: str) -> Card | None:
        """The first active rule whose pattern matches, or None.

        Rules are untrusted-by-construction — the human accepted each one — so a
        broken pattern is skipped rather than raised.
        """
        for rule in self._rules:
            try:
                if re.search(rule.content, command):
                    return rule
            except re.error:
                continue
        return None

    # -- counting (for notices) --------------------------------------------

    def awaiting(self) -> list[Card]:
        return [c for c in self.cards() if c.state is CardState.AWAITING]

    def running(self) -> list[Card]:
        return [c for c in self.cards() if c.state is CardState.RUNNING]
