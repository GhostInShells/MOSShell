"""Inbox — the acceptance suite, written by the ego against the contract.

Expectations here come from `design/inbox-contract.md`, not from the implementation: these
tests are the independent half of the review. The worker's in-package tests were scaffolding
and are removed after this suite passes.

Contract map:

- §3 signal — meta-only, the sender's priority is a claim
- §4 arrival — store first; §7 lazy create defaults
- §5 tiers — T1 state face, T2 hint, T3 silent count; the aggregate counts groups
- §6 impulse — group + title only, bars filter and cap, no tier-driven escalation
- §8 storage — layout, corrupt line, restart
- §9 channel — groups / read / peek / mark_read / create / update / remove
- §11 acceptance
"""

from __future__ import annotations

import logging
from datetime import datetime

import pytest
from ghoshell_container import Container

from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.mindflow import ChallengeMode, Priority
from ghoshell_moss.core.mindflow.inbox import (
    InboxGroup,
    InboxMessage,
    InboxNucleus,
    InboxNucleusMeta,
    InboxSignalMeta,
    InboxState,
    InboxStore,
    LocalInboxStorage,
    new_inbox_signal,
)

# ── helpers ──────────────────────────────────────────────────


def _store(tmp_path) -> LocalInboxStorage:
    return LocalInboxStorage(LocalStorage(tmp_path))


def _nucleus(store: InboxStore, impulses: list | None = None) -> InboxNucleus:
    nucleus = InboxNucleus(store)
    sink = impulses if impulses is not None else []
    nucleus.with_bus(lambda _signal: None, sink.append)
    return nucleus


async def _drain(nucleus: InboxNucleus) -> None:
    """Barrier: wait until every queued delivery has been handled.

    `add_signal` returns before the store write finishes by design; `settle` is the
    public-internal barrier the nucleus offers for exactly this.
    """
    await nucleus.settle()


def _signal(group: str, title: str, *, owner: str = "ego", content: str = "",
            priority: Priority | None = None):
    return new_inbox_signal(
        group=group, owner=owner, title=title, content=content, priority=priority,
    )


async def _deliver(nucleus: InboxNucleus, group: str, title: str, **kwargs) -> None:
    nucleus.add_signal(_signal(group, title, **kwargs))
    await _drain(nucleus)


# ── §3 signal ────────────────────────────────────────────────


def test_signal_is_meta_only():
    """The whole delivery rides metadata; nothing is pushed through the message protocol."""
    signal = _signal("alpha", "hello", content="the body")
    assert signal.name == "inbox"
    assert signal.messages == []
    meta = InboxSignalMeta.from_signal(signal)
    assert meta is not None
    assert (meta.group, meta.owner, meta.title, meta.content) == (
        "alpha", "ego", "hello", "the body",
    )


def test_signal_default_priority_is_the_framework_baseline():
    assert _signal("alpha", "hello").priority == Priority.INFO


def test_signal_keeps_the_senders_priority():
    assert _signal("alpha", "hello", priority=Priority.WARNING).priority == Priority.WARNING


# ── §4 arrival + §7 lazy create ──────────────────────────────


@pytest.mark.asyncio
async def test_first_delivery_creates_the_group_with_defaults(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await _deliver(nucleus, "alpha", "first", content="body")

        loaded = store.read_group("alpha")
        assert loaded is not None
        group, state = loaded
        assert (group.tier, group.weight, group.description) == (2, 0, "")
        assert group.min_priority is None
        assert group.max_priority is None

        messages = store.read_messages("alpha")
        assert [message.seq for message in messages] == [1]
        assert messages[0].title == "first"
        assert messages[0].content == "body"
        assert messages[0].sender == "ego"
        assert state.last_seq == 1
        assert state.last_title == "first"


@pytest.mark.asyncio
async def test_delivery_without_title_or_group_is_rejected(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await _deliver(nucleus, "alpha", "")
        await _deliver(nucleus, "", "orphan")
        assert store.group_names() == []


@pytest.mark.asyncio
async def test_invalid_group_name_is_rejected(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await _deliver(nucleus, "Bad Name", "hello")
        assert store.group_names() == []


# ── §5 tiers + aggregate ─────────────────────────────────────


@pytest.mark.asyncio
async def test_aggregate_counts_groups_not_messages(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        assert nucleus.aggregate() == "0 unread of 0 groups"

        await nucleus.create_group("alpha")
        await _deliver(nucleus, "alpha", "one")
        await _deliver(nucleus, "alpha", "two")

        # two messages, one group.
        assert nucleus.aggregate() == "1 unread of 1 groups"

        await nucleus.create_group("beta")
        await _deliver(nucleus, "beta", "three")
        assert nucleus.aggregate() == "2 unread of 2 groups"

        await nucleus.mark_read("alpha")
        assert nucleus.aggregate() == "1 unread of 2 groups"


@pytest.mark.asyncio
async def test_tier_one_enters_the_state_face(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await nucleus.create_group("alpha", tier=1)
        await _deliver(nucleus, "alpha", "pinned", priority=Priority.NOTICE)

        fragments = nucleus.pinned()
        assert list(fragments) == ["inbox_alpha"]
        line = fragments["inbox_alpha"]
        assert "1 unread" in line
        assert "pinned" in line
        assert "NOTICE" in line

        await nucleus.mark_read("alpha")
        # the fragment disappears by omission once the group is read.
        assert nucleus.pinned() == {}


@pytest.mark.asyncio
async def test_tier_two_and_three_stay_out_of_the_state_face(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await nucleus.create_group("hinted", tier=2)
        await nucleus.create_group("silent", tier=3)
        await _deliver(nucleus, "hinted", "h")
        await _deliver(nucleus, "silent", "s")

        assert nucleus.pinned() == {}
        assert nucleus.aggregate() == "2 unread of 2 groups"


# ── §6 impulse + bars ────────────────────────────────────────


@pytest.mark.asyncio
async def test_hint_carries_group_and_title_never_the_body(tmp_path):
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await _deliver(nucleus, "alpha", "the title", content="the secret body")

        assert len(impulses) == 1
        hint = impulses[0]
        text = " ".join(message.to_content_string() for message in hint.messages)
        assert "alpha" in text
        assert "the title" in text
        assert "the secret body" not in text


@pytest.mark.asyncio
async def test_hint_is_queued_not_preemptive(tmp_path):
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await _deliver(nucleus, "alpha", "hello")
        assert impulses[0].mode == ChallengeMode.notify.value


@pytest.mark.asyncio
async def test_tier_does_not_raise_the_priority(tmp_path):
    """T1 is a state-face lane, not an escalation lane."""
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await nucleus.create_group("alpha", tier=1)
        await _deliver(nucleus, "alpha", "hello", priority=Priority.BACKGROUND)
        assert impulses[0].priority == Priority.BACKGROUND
        assert impulses[0].priority != Priority.NOTICE


@pytest.mark.asyncio
async def test_tier_three_raises_no_hint_but_stores(tmp_path):
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await nucleus.create_group("silent", tier=3)
        await _deliver(nucleus, "silent", "quiet")
        assert impulses == []
        assert store.read_group("silent")[1].unread == 1


@pytest.mark.asyncio
async def test_min_priority_filters_the_hint(tmp_path):
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await nucleus.create_group("watched")
        await nucleus.update_group("watched", min_priority="NOTICE")

        await _deliver(nucleus, "watched", "low", priority=Priority.INFO)
        assert impulses == []
        assert store.read_group("watched")[1].unread == 1  # stored anyway

        await _deliver(nucleus, "watched", "high", priority=Priority.NOTICE)
        assert len(impulses) == 1


@pytest.mark.asyncio
async def test_max_priority_caps_the_hint(tmp_path):
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await nucleus.create_group("capped")
        await nucleus.update_group("capped", max_priority="NOTICE")
        await _deliver(nucleus, "capped", "loud", priority=Priority.WARNING)
        assert impulses[0].priority == Priority.NOTICE


@pytest.mark.asyncio
async def test_default_bars_pass_the_sender_priority_through(tmp_path):
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await _deliver(nucleus, "alpha", "hello", priority=Priority.WARNING)
        assert impulses[0].priority == Priority.WARNING


# ── §9 pull semantics at the nucleus ─────────────────────────


@pytest.mark.asyncio
async def test_read_takes_unread_oldest_first_and_moves_the_cursor(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        for title in ("one", "two", "three"):
            await _deliver(nucleus, "alpha", title)

        messages, unread = await nucleus.read_messages("alpha", limit=2)
        assert [message.title for message in messages] == ["one", "two"]
        assert unread == 3
        await nucleus.flush()  # cursor saves are debounced; flush makes the file current
        assert store.read_group("alpha")[1].unread == 1

        messages, unread = await nucleus.read_messages("alpha", limit=2)
        assert [message.title for message in messages] == ["three"]
        assert unread == 1

        messages, _ = await nucleus.read_messages("alpha", limit=2)
        assert messages == []


@pytest.mark.asyncio
async def test_peek_shows_latest_without_moving_the_cursor(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        for title in ("one", "two", "three"):
            await _deliver(nucleus, "alpha", title)

        latest = await nucleus.peek_messages("alpha", limit=2)
        assert [message.title for message in latest] == ["two", "three"]
        assert store.read_group("alpha")[1].cursor == 0
        assert store.read_group("alpha")[1].unread == 3


@pytest.mark.asyncio
async def test_read_on_unknown_group_is_empty_and_creates_nothing(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        assert await nucleus.read_messages("ghost", limit=5) == ([], 0)
        assert not nucleus.has_group("ghost")
        assert store.group_names() == []


@pytest.mark.asyncio
async def test_mark_read_single_group_and_everything(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await _deliver(nucleus, "alpha", "a")
        await _deliver(nucleus, "beta", "b")

        assert await nucleus.mark_read("alpha") == 1
        await nucleus.flush()
        assert store.read_group("alpha")[1].unread == 0
        assert store.read_group("beta")[1].unread == 1

        assert await nucleus.mark_read() == 1
        await nucleus.flush()
        assert store.read_group("beta")[1].unread == 0
        assert await nucleus.mark_read() == 0


@pytest.mark.asyncio
async def test_groups_listing_orders_by_weight_then_recency(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await nucleus.create_group("light", weight=0)
        await _deliver(nucleus, "light", "l")
        await nucleus.create_group("heavy", weight=5)
        await _deliver(nucleus, "heavy", "h")
        await nucleus.create_group("empty", weight=0)

        names = [group.name for group, _ in await nucleus.list_groups()]
        assert names == ["heavy", "light", "empty"]

        unread_only = [group.name for group, _ in await nucleus.list_groups("unread")]
        assert unread_only == ["heavy", "light"]


# ── §9 channel surface ──────────────────────────────────────


@pytest.mark.asyncio
async def test_channel_round_trip(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        async with nucleus.as_sustain_channel().bootstrap() as runtime:
            await runtime.refresh_metas()

            assert "no groups yet" in await runtime.execute_command("groups")

            created = await runtime.execute_command(
                "create", kwargs={"name": "alpha", "description": "the test address"},
            )
            assert "created alpha" in created

            await _deliver(nucleus, "alpha", "hello", content="the body")

            listed = await runtime.execute_command("groups")
            assert "alpha" in listed
            assert "1 unread" in listed
            assert "the test address" in listed

            taken = await runtime.execute_command(
                "read", kwargs={"group": "alpha"},
            )
            assert "hello" in taken
            assert "the body" in taken

            assert "0 unread" in await runtime.execute_command("groups")

            peeked = await runtime.execute_command("peek", kwargs={"group": "alpha"})
            assert "hello" in peeked
            assert "cursor untouched" in peeked

            unknown = await runtime.execute_command("read", kwargs={"group": "ghost"})
            assert "no group" in unknown

            removed = await runtime.execute_command("remove", kwargs={"name": "alpha"})
            assert "error" in removed  # the group holds a message

            await runtime.execute_command("mark_read")
            assert "nothing unread" in await runtime.execute_command("mark_read")


@pytest.mark.asyncio
async def test_channel_create_update_remove_lifecycle(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        async with nucleus.as_sustain_channel().bootstrap() as runtime:
            await runtime.refresh_metas()

            await runtime.execute_command(
                "create", kwargs={"name": "cfg", "description": "policy", "tier": 3, "weight": 2},
            )
            duplicate = await runtime.execute_command("create", kwargs={"name": "cfg"})
            assert "error" in duplicate

            updated = await runtime.execute_command(
                "update", kwargs={"name": "cfg", "weight": 9, "min_priority": "NOTICE"},
            )
            assert "weight 9" in updated
            assert "min NOTICE" in updated

            group, _ = store.read_group("cfg")
            assert group.description == "policy"  # untouched
            assert group.tier == 3
            assert group.min_priority == "NOTICE"

            cleared = await runtime.execute_command(
                "update", kwargs={"name": "cfg", "min_priority": "none"},
            )
            assert "no hint bars" in cleared

            assert "removed" in await runtime.execute_command("remove", kwargs={"name": "cfg"})
            assert store.read_group("cfg") is None


# ── §8 storage + corruption ─────────────────────────────────


@pytest.mark.asyncio
async def test_storage_layout(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await _deliver(nucleus, "alpha", "hello")

    root = store.root / "groups" / "alpha"
    assert (root / "group.json").is_file()
    assert (root / "messages.jsonl").is_file()
    assert (root / "state.json").is_file()


@pytest.mark.asyncio
async def test_corrupt_line_does_not_cost_the_group(tmp_path):
    """A skipped line must not leave a phantom unread message behind it."""
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        for title in ("one", "two", "three"):
            await _deliver(nucleus, "alpha", title)

        path = store.root / "groups" / "alpha" / "messages.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[1] = "{ not json"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        messages, _ = await nucleus.read_messages("alpha", limit=10)
        assert [message.seq for message in messages] == [1, 3]

        await nucleus.flush()
        # everything readable was read: no phantom unread may remain.
        assert store.read_group("alpha")[1].unread == 0
        assert nucleus.aggregate() == "0 unread of 1 groups"


# ── §11.4 persistence ───────────────────────────────────────


@pytest.mark.asyncio
async def test_cursor_survives_a_restart(tmp_path):
    store = _store(tmp_path)
    async with _nucleus(store) as nucleus:
        await _deliver(nucleus, "alpha", "one")
        await _deliver(nucleus, "alpha", "two")
        await nucleus.read_messages("alpha", limit=1)

    fresh = _store(tmp_path)
    async with _nucleus(fresh) as nucleus:
        assert nucleus.has_group("alpha")
        messages, _ = await nucleus.read_messages("alpha", limit=10)
        assert [message.title for message in messages] == ["two"]


# ── model-level rules ───────────────────────────────────────


def test_unread_is_derived_not_stored():
    state = InboxState(cursor=2, last_seq=5)
    assert state.unread == 3
    assert "unread" not in state.model_dump()


def test_unknown_tier_falls_back_to_two():
    assert InboxGroup(name="alpha", tier=7).tier == 2
    assert InboxGroup(name="alpha", tier="nonsense").tier == 2


def test_bars_are_normalized_to_priority_names():
    group = InboxGroup(name="alpha", min_priority="notice", max_priority=Priority.WARNING)
    assert group.min_priority == "NOTICE"
    assert group.max_priority == "WARNING"


def test_message_priority_is_stored_as_a_name():
    message = InboxMessage(seq=1, priority="WARNING")
    assert message.priority == "WARNING"
    assert isinstance(message.created, datetime)


# ── nucleus impulse protocol ────────────────────────────────


@pytest.mark.asyncio
async def test_a_suppressed_hint_stays_peekable(tmp_path):
    """Losing the arbitration pauses the announcement; it must not retire an unread message."""
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await _deliver(nucleus, "alpha", "hello")
        hint = impulses[0]

        nucleus.suppress(suppress_by=hint, suppressed=hint)
        assert nucleus.peek() is hint


@pytest.mark.asyncio
async def test_attended_clears_the_hint(tmp_path):
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await _deliver(nucleus, "alpha", "hello")
        hint = impulses[0]

        nucleus.attended(hint)
        assert nucleus.peek() is None


@pytest.mark.asyncio
async def test_ignored_clears_the_hint(tmp_path):
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await _deliver(nucleus, "alpha", "hello")
        hint = impulses[0]

        nucleus.ignored(hint)
        assert nucleus.peek() is None


@pytest.mark.asyncio
async def test_reading_retires_the_hint(tmp_path):
    """A hint that names an already-read message would be a lie."""
    store = _store(tmp_path)
    impulses: list = []
    async with _nucleus(store, impulses) as nucleus:
        await _deliver(nucleus, "alpha", "hello")
        assert nucleus.peek() is not None

        await nucleus.read_messages("alpha", limit=10)
        assert nucleus.peek() is None


# ── injection: the store is a contract, not a class ──────────


@pytest.mark.asyncio
async def test_meta_factory_prefers_an_injected_store(tmp_path):
    injected = LocalInboxStorage(LocalStorage(tmp_path / "injected"))
    container = Container()
    container.set(LoggerItf, logging.getLogger(__name__))
    container.set(Environment, Environment(workspace=tmp_path, project=tmp_path, ghost="inbox-test"))
    container.set(InboxStore, injected)

    nucleus = InboxNucleusMeta().factory(container)
    async with nucleus:
        nucleus.add_signal(_signal("alpha", "hello"))
        await nucleus.settle()
        assert injected.read_group("alpha") is not None
