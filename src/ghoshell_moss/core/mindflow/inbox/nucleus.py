"""InboxNucleus — the ghost's mailbox, as one sensing unit.

The nucleus has one job: **turn a delivery into a stored message, then decide how loud it
may be.** Everything else is a pull.

The division of labour is the whole design:

- **The sender** posts an ``inbox`` signal into a group address and declares its own
  priority. It knows nothing about tiers, and it never learns whether the ghost looked.
- **The group** carries the governance: tier 1 shows in the state face, tier 2 only hints,
  tier 3 is a silent count. ``min_priority`` / ``max_priority`` bound the impulse.
- **The ghost** pulls with ``read`` / ``peek`` through this nucleus's channel. Reading is
  reading: the cursor moves, there is no acknowledgement round.

Three protocol rules this implementation owes the framework:

- ``add_signal`` never blocks and never does I/O: it enqueues, and one consumer task owns
  the work. Store writes are offloaded to a thread, so a slow disk cannot stall the loop.
- The impulse that announces a delivery is fired **after** the message is stored, never
  before: a hint must never point at something the store does not have.
- The impulse cache follows ``peek`` / ``suppress`` / ``attended`` / ``ignored``: a
  suppressed impulse stays peekable (mindflow re-ranks it later), an attended or ignored
  one is cleared, and a lost one is retried with a bounded backoff.

``as_sustain_channel`` marks this nucleus's surface as always on: the state face (aggregate
+ pinned groups) has to exist before anyone mounts anything.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ghoshell_container import IoCContainer
from typing_extensions import Self

from ghoshell_moss.contracts.logger import LoggerItf, get_moss_logger
from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.core.blueprint.channel_builder import Channel
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.mindflow import (
    ChallengeMode,
    Impulse,
    Nucleus,
    NucleusMeta,
    Signal,
    SignalMeta,
    SignalName,
)
from ghoshell_moss.message import Message

from .models import (
    INBOX_SIGNAL,
    InboxGroup,
    InboxMessage,
    InboxSignalMeta,
    InboxState,
    parse_priority,
    priority_name,
    validate_group_name,
)
from .store import InboxStore, InboxStoreError, LocalInboxStorage

__all__ = [
    "InboxNucleus",
    "InboxNucleusMeta",
    "InboxRecord",
    "inbox_root",
]

_RUNTIME_DIR = "runtime"
#: The runtime cache is git-ignored by convention: a mailbox is delivery state, not an artifact.
_CACHE_DIR = "cache"
_INBOX_DIR = "inbox"
_SAVE_DEBOUNCE_SECONDS = 0.2
#: A lost hint is re-announced after a pause, doubling up to a ceiling: reminder, not spam.
_RETRY_FIRST_SECONDS = 5.0
_RETRY_MAX_SECONDS = 60.0


def inbox_root(env: Environment) -> Path:
    """``<workspace>/runtime/cache/inbox/ghost-{name}`` — one mailbox per ghost."""
    return env.workspace_path.joinpath(
        _RUNTIME_DIR, _CACHE_DIR, _INBOX_DIR, f"ghost-{env.ghost_name}"
    )


@dataclass
class InboxRecord:
    """One group's two halves in memory: the policy and the cursor."""

    group: InboxGroup
    state: InboxState


class InboxNucleus(Nucleus):
    """A mailbox addressed by group, governed by tier, read only when asked."""

    NAME = "inbox"
    DESCRIPTION = "the ghost's mailbox — messages addressed to a group, pulled when you are ready"

    def __init__(
            self,
            store: InboxStore,
            *,
            clock: Callable[[], datetime] | None = None,
            logger: LoggerItf | None = None,
    ) -> None:
        self._store = store
        self._clock = clock or (lambda: datetime.now().astimezone())
        self._logger = logger or get_moss_logger()
        self._records: dict[str, InboxRecord] = {}
        self._loaded = False
        self._running = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._channel: Channel | None = None
        self._fire_impulse: Callable[[Impulse], None] | None = None
        self._queue: asyncio.Queue[Signal] | None = None
        self._consumer: asyncio.Task | None = None
        self._impulse: Impulse | None = None
        self._impulse_group: str | None = None
        self._retry_task: asyncio.Task | None = None
        self._retry_delay: float = 0.0
        self._dirty: set[str] = set()
        self._flush_task: asyncio.Task | None = None

    # ── Nucleus protocol ─────────────────────────────────────────

    def name(self) -> str:
        return self.NAME

    def description(self) -> str:
        return self.DESCRIPTION

    def status(self) -> str:
        """The cold aggregate — counts of groups, never of messages."""
        if not self._records:
            return ""
        return self.aggregate()

    def signals(self) -> list[SignalName]:
        return [INBOX_SIGNAL]

    def with_bus(
            self,
            signal_broadcast: Callable[[Signal], None],
            fire_impulse: Callable[[Impulse], None],
    ) -> None:
        # Only the impulse side is used: the inbox does not relay anyone else's signals.
        self._fire_impulse = fire_impulse

    def add_signal(self, signal: Signal) -> None:
        """Enqueue the delivery — no I/O, no validation, no task per signal.

        The contract is one consumer owning the work; validation and the store write happen
        there, and the loop is never held by a disk.
        """
        queue = self._queue
        if queue is None or not self._running:
            return
        queue.put_nowait(signal)

    def peek(self, no_stale: bool = True) -> Impulse | None:
        impulse = self._impulse
        if impulse is None:
            return None
        if no_stale and impulse.is_stale():
            return None
        return impulse

    def suppress(self, suppress_by: Impulse, suppressed: Impulse | None = None) -> None:
        """A lost arbitration pauses announcements — the impulse itself stays peekable.

        The message is already stored and the hint still names it: mindflow re-ranks the
        cache later, so dropping it here would silently retire an unread message.
        """
        impulse = self._impulse
        if impulse is None:
            return
        if suppressed is not None and suppressed.id != impulse.id:
            return
        delay = min(
            self._retry_delay * 2 if self._retry_delay else _RETRY_FIRST_SECONDS,
            _RETRY_MAX_SECONDS,
        )
        self._retry_delay = delay
        self._schedule_retry(delay)

    def attended(self, impulse: Impulse) -> Impulse | None:
        if self._impulse is not None and impulse.id == self._impulse.id:
            self._clear_impulse()
        return None

    def ignored(self, impulse: Impulse) -> None:
        """An expired impulse is gone — the message is not; the next look still finds it."""
        if self._impulse is not None and impulse.id == self._impulse.id:
            self._clear_impulse()

    def clear(self) -> None:
        """Forget the in-memory view; the files remain the truth and reload on next use."""
        self._records.clear()
        self._dirty.clear()
        self._loaded = False
        self._clear_impulse()
        queue = self._queue
        if queue is not None:
            while True:
                try:
                    queue.get_nowait()
                    queue.task_done()
                except asyncio.QueueEmpty:
                    break

    def is_running(self) -> bool:
        return self._running and self._loop is not None

    async def __aenter__(self) -> Self:
        self._loop = asyncio.get_running_loop()
        self._ensure_loaded()
        self._queue = asyncio.Queue()
        self._running = True
        self._consumer = self._loop.create_task(self._consume(), name="inbox-consumer")
        self._logger.info(
            "inbox: %d group(s) under %s", len(self._records), self._store.root,
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._running = False
        if self._consumer is not None:
            dropped = self._queue.qsize() if self._queue is not None else 0
            if dropped:
                self._logger.warning("inbox: %d queued delivery(ies) dropped at stop", dropped)
            self._consumer.cancel()
            try:
                await self._consumer
            except asyncio.CancelledError:
                pass
            self._consumer = None
        self._clear_impulse()
        await self.flush()
        if self._flush_task is not None:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
            self._flush_task = None

    def as_sustain_channel(self) -> Channel | None:
        """Always on: the state face has to exist before anyone mounts the control surface."""
        if self._channel is None:
            from .channel import build_inbox_channel

            self._channel = build_inbox_channel(self)
        return self._channel

    # ── the arrival path ─────────────────────────────────────────

    async def _consume(self) -> None:
        """One consumer owns every delivery: validate, store, then announce."""
        queue = self._queue
        if queue is None:
            return
        while True:
            signal = await queue.get()
            try:
                await self._handle(signal)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception("inbox: delivery failed")
            finally:
                queue.task_done()

    async def _handle(self, signal: Signal) -> None:
        meta = InboxSignalMeta.from_signal(signal)
        if meta is None:
            return
        group_name = str(meta.group or "").strip()
        title = str(meta.title or "").strip()
        if not group_name or not title:
            self._logger.warning(
                "inbox: delivery rejected — group and title are required (group=%r title=%r)",
                group_name, title,
            )
            return
        try:
            group_name = validate_group_name(group_name)
        except ValueError as error:
            self._logger.warning("inbox: %s", error)
            return

        record = await self._ensure_group(group_name, created_by="delivery")
        message = InboxMessage(
            seq=record.state.last_seq + 1,
            group=group_name,
            sender=str(meta.owner or "unknown"),
            title=title,
            content=str(meta.content or ""),
            priority=priority_name(signal.priority),
            created=signal.created_at,
        )
        try:
            # The disk write is the delivery's existence: never on the loop.
            await asyncio.to_thread(self._store.append, group_name, message)
        except InboxStoreError:
            # Loud: the delivery is lost, and silence here would look like a bug later.
            self._logger.exception(
                "inbox: delivery to %r was not stored (title=%r)", group_name, title,
            )
            return

        record.state.last_seq = message.seq
        record.state.last_title = message.title
        record.state.last_priority = message.priority
        record.state.last_at = message.created
        record.state.updated = self._clock()
        try:
            await asyncio.to_thread(self._store.save_state, group_name, record.state)
        except OSError:
            # The message is on disk; the cursor heals from the message lines later.
            self._logger.exception("inbox: state of %r was not saved", group_name)

        hint = self._build_hint(record.group, message)
        if hint is not None:
            self._announce(hint, group_name)

    def _build_hint(self, group: InboxGroup, message: InboxMessage) -> Impulse | None:
        """The hint an arrival may raise: group + title, bounded by the group's bars."""
        if group.tier == 3:
            return None
        claimed = parse_priority(message.priority)
        if group.min_priority is not None and claimed < parse_priority(group.min_priority):
            return None
        if group.max_priority is not None:
            cap = parse_priority(group.max_priority)
            if claimed > cap:
                claimed = cap
        text = f"inbox · {group.name} · {message.title}"
        return Impulse(
            source=self.NAME,
            priority=claimed,
            # Enqueue: a lost arbitration buffers the hint into the next frame instead of
            # dropping it — the message is already stored either way.
            mode=ChallengeMode.notify.value,
            description=f"inbox {group.name}: {message.title}",
            messages=[Message.new().with_content(text)],
        )

    # ── the impulse cache ────────────────────────────────────────

    def _announce(self, hint: Impulse, group: str) -> None:
        """Hold the hint and fire it — the cache lives until mindflow judges it."""
        self._clear_retry()
        self._impulse = hint
        self._impulse_group = group
        if self._fire_impulse is not None:
            self._fire_impulse(hint)

    def _clear_impulse(self) -> None:
        self._impulse = None
        self._impulse_group = None
        self._retry_delay = 0.0
        self._clear_retry()

    def _schedule_retry(self, delay: float) -> None:
        if self._retry_task is not None and not self._retry_task.done():
            return
        loop = self._loop
        if loop is None or not self._running:
            return
        self._retry_task = loop.create_task(self._retry_after(delay), name="inbox-retry")

    async def _retry_after(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            hint = self._impulse
            if hint is None or not self.is_running() or self._fire_impulse is None:
                return
            self._fire_impulse(hint)
        except asyncio.CancelledError:
            raise

    def _clear_retry(self) -> None:
        if self._retry_task is not None and not self._retry_task.done():
            self._retry_task.cancel()
        self._retry_task = None

    # ── the address book ─────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._records = {}
        for name in self._store.group_names():
            loaded = self._store.read_group(name)
            if loaded is None:
                continue
            group, state = loaded
            self._reconcile(group, state)
            self._records[group.name] = InboxRecord(group=group, state=state)
        self._loaded = True

    def _reconcile(self, group: InboxGroup, state: InboxState) -> None:
        """Heal a lost or stale state file from the messages themselves.

        The state file is a cache of the cursor; the message lines are the truth. A state
        that lags behind the last stored seq would otherwise hand out duplicate seq numbers.
        """
        messages = self._store.read_messages(group.name)
        if not messages:
            return
        last = messages[-1]
        if state.last_seq >= last.seq:
            return
        state.last_seq = last.seq
        if not state.last_title:
            state.last_title = last.title
            state.last_priority = last.priority
        if state.last_at is None:
            state.last_at = last.created
        self._store.save_state(group.name, state)

    async def _ensure_group(self, name: str, *, created_by: str = "") -> InboxRecord:
        record = self._records.get(name)
        if record is not None:
            return record
        now = self._clock()
        group = InboxGroup(name=name, created=now, updated=now)
        state = InboxState(updated=now)
        await asyncio.to_thread(self._store.create_group, group, state)
        record = InboxRecord(group=group, state=state)
        self._records[name] = record
        # One line per lazy creation: a typo'd address must be visible in the log, not
        # silently turned into a group forever.
        self._logger.info("inbox: group %r created lazily (%s)", name, created_by or "unknown")
        return record

    # ── the read surface (called by the channel) ─────────────────

    def has_group(self, name: str) -> bool:
        """Whether this address exists — a read never creates one."""
        self._ensure_loaded()
        return name in self._records

    async def list_groups(self, flag: str = "all") -> list[tuple[InboxGroup, InboxState]]:
        """A cold read of the address book, ordered by weight then recency."""
        self._ensure_loaded()
        rows = list(self._records.values())
        if str(flag or "all").strip().lower() == "unread":
            rows = [row for row in rows if row.state.unread > 0]
        rows.sort(
            key=lambda row: (
                -row.group.weight,
                -(row.state.last_at.timestamp() if row.state.last_at else 0.0),
                row.group.name,
            ),
        )
        return [(row.group, row.state) for row in rows]

    async def read_messages(self, group: str, limit: int = 10) -> tuple[list[InboxMessage], int]:
        """Unread messages, oldest first; the cursor advances to the last one returned.

        Returns ``(messages, unread_before)``. An unknown group reads as empty — a read
        never creates an address. Reading the group also retires its announcement: a hint
        that names an already-read message would be a lie.
        """
        self._ensure_loaded()
        record = self._records.get(group)
        if record is None:
            return [], 0
        unread = record.state.unread
        if unread <= 0:
            return [], 0
        messages = self._store.read_messages(group)
        # Select by seq, not by list position: a skipped corrupt line must not shift the
        # cursor against last_seq and leave a phantom unread message behind.
        taken = [message for message in messages if message.seq > record.state.cursor]
        taken = taken[:max(0, int(limit))]
        if not taken:
            return [], unread
        record.state.cursor = taken[-1].seq
        record.state.updated = self._clock()
        self._schedule_save(group)
        self._retire_hint(group)
        return taken, unread

    async def peek_messages(self, group: str, limit: int = 10) -> list[InboxMessage]:
        """The latest messages, regardless of the cursor. Never moves it."""
        self._ensure_loaded()
        if group not in self._records:
            return []
        if limit <= 0:
            return []
        messages = self._store.read_messages(group)
        return messages[-limit:]

    async def mark_read(self, group: str = "") -> int:
        """Move the cursor to the end; an empty group name means every group.

        Returns how many groups changed.
        """
        self._ensure_loaded()
        if group:
            record = self._records.get(group)
            targets = [record] if record is not None else []
        else:
            targets = list(self._records.values())
        changed = 0
        for record in targets:
            if record.state.cursor >= record.state.last_seq:
                continue
            record.state.cursor = record.state.last_seq
            record.state.updated = self._clock()
            self._schedule_save(record.group.name)
            self._retire_hint(record.group.name)
            changed += 1
        return changed

    def _retire_hint(self, group: str) -> None:
        if self._impulse_group == group and self._impulse is not None:
            self._clear_impulse()

    async def create_group(
            self,
            name: str,
            description: str = "",
            tier: int = 2,
            weight: int = 0,
    ) -> InboxGroup:
        self._ensure_loaded()
        group_name = validate_group_name(name)
        if group_name in self._records:
            raise ValueError(f"group {group_name!r} already exists")
        if tier not in (1, 2, 3):
            raise ValueError(f"tier must be 1, 2 or 3 (got {tier!r})")
        now = self._clock()
        group = InboxGroup(
            name=group_name,
            description=str(description or ""),
            tier=int(tier),
            weight=int(weight),
            created=now,
            updated=now,
        )
        state = InboxState(updated=now)
        await asyncio.to_thread(self._store.create_group, group, state)
        self._records[group_name] = InboxRecord(group=group, state=state)
        return group

    async def update_group(
            self,
            name: str,
            *,
            description: str | None = None,
            tier: int | None = None,
            weight: int | None = None,
            min_priority: str | None = None,
            max_priority: str | None = None,
    ) -> InboxGroup:
        self._ensure_loaded()
        record = self._records.get(name)
        if record is None:
            raise ValueError(f"no group {name!r}")
        group = record.group
        if description is not None:
            group.description = str(description)
        if tier is not None:
            if tier not in (1, 2, 3):
                raise ValueError(f"tier must be 1, 2 or 3 (got {tier!r})")
            group.tier = int(tier)
        if weight is not None:
            group.weight = int(weight)
        if min_priority is not None:
            group.min_priority = None if min_priority.lower() in ("", "none") else priority_name(min_priority)
        if max_priority is not None:
            group.max_priority = None if max_priority.lower() in ("", "none") else priority_name(max_priority)
        group.updated = self._clock()
        await asyncio.to_thread(self._store.save_group, group)
        return group

    async def remove_group(self, name: str) -> None:
        """Delete an empty address. A group that has ever received a message is refused."""
        self._ensure_loaded()
        record = self._records.get(name)
        if record is None:
            raise ValueError(f"no group {name!r}")
        if record.state.last_seq > 0:
            raise ValueError(
                f"group {name!r} holds {record.state.last_seq} message(s); "
                "only an empty group can be removed"
            )
        await asyncio.to_thread(self._store.remove_group, name)
        self._records.pop(name, None)
        self._dirty.discard(name)

    # ── the state face ───────────────────────────────────────────

    def aggregate(self) -> str:
        """``m unread of n groups`` — group counts, never message counts."""
        self._ensure_loaded()
        total = len(self._records)
        unread = sum(1 for record in self._records.values() if record.state.unread > 0)
        return f"{unread} unread of {total} groups"

    def pinned(self) -> dict[str, str | None]:
        """Tier-1 groups as named notice fragments, one fragment per group.

        A fragment disappears (by omission) the moment its group is read — that is the
        lifecycle a named notice exists for, and why this is not one big text block.
        """
        fragments: dict[str, str | None] = {}
        self._ensure_loaded()
        for name, record in self._records.items():
            if record.group.tier != 1 or record.state.unread <= 0:
                continue
            fragments[f"inbox_{name}"] = (
                f"{record.state.unread} unread · last: {record.state.last_title}"
                f" · {record.state.last_priority}"
            )
        return fragments

    # ── persistence of the cursor ────────────────────────────────

    def _schedule_save(self, name: str) -> None:
        self._dirty.add(name)
        if self._flush_task is None or self._flush_task.done():
            loop = self._loop
            if loop is None or not self._running:
                return
            self._flush_task = loop.create_task(self._save_soon(), name="inbox-save")

    async def _save_soon(self) -> None:
        await asyncio.sleep(_SAVE_DEBOUNCE_SECONDS)
        await self.flush()

    async def flush(self) -> None:
        """Write every dirty cursor now — also the stop/clear path's guarantee."""
        dirty = [name for name in self._dirty if name in self._records]
        self._dirty.clear()
        for name in dirty:
            record = self._records.get(name)
            if record is None:
                continue
            try:
                await asyncio.to_thread(self._store.save_state, name, record.state)
            except OSError:
                self._logger.exception("inbox: cursor of %r was not saved", name)

    async def settle(self) -> None:
        """Wait until every queued delivery has been handled.

        Public-internal: tests use it as a barrier, and a caller that has just posted may
        use it before pulling. It does not wait for a retry timer or a debounced save.
        """
        queue = self._queue
        if queue is not None:
            await queue.join()


class InboxNucleusMeta(NucleusMeta):
    """Openbox registration — one mailbox per ghost."""

    def name(self) -> str:
        return InboxNucleus.NAME

    def description(self) -> str:
        return InboxNucleus.DESCRIPTION

    def signals(self) -> Iterable[type[SignalMeta]]:
        return (InboxSignalMeta,)

    def factory(self, container: IoCContainer) -> Nucleus:
        env = container.force_fetch(Environment)
        logger = container.get(LoggerItf)
        # An injected store wins: a ghost may back its mailbox with anything. The local
        # filesystem tree is only the default.
        store = container.get(InboxStore)
        if store is None:
            store = LocalInboxStorage(LocalStorage(inbox_root(env)), logger=logger)
        return InboxNucleus(store, logger=logger)
