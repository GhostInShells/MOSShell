"""WhenMindflowIdle's knock and `on_idle`'s one-line spec.

Two protocol promises live here:

- A knock belongs to the ghost's own cognition (role `mind`, so it lands in
  `<percepts><mind>` rather than the user's inputs) and names the hook that raised it
  instead of arriving as anonymous prose.
- The install spec is explicit: `!` is a reminder, `cap:` is a program, empty is clear,
  and a malformed spec is refused rather than silently guessed.
"""

import pytest

from ghoshell_moss.ghosts.dolores.mindset.idle import WhenMindflowIdle, parse_idle_spec


class _Hook(WhenMindflowIdle):
    async def idle(self, ioc):
        return self.knock("hello")


def test_knock_arrives_as_the_ghosts_own_cognition():
    signal = _Hook.knock("hello")
    assert signal.role == "mind"


def test_knock_names_the_hook_and_keeps_the_text():
    message = _Hook.knock("hello").messages[0]
    assert message.meta.tag == "idle_hook"
    assert message.meta.name == "_Hook"
    assert "hello" in message.to_content_string()


def test_knock_without_text_still_names_the_hook():
    message = _Hook.knock().messages[0]
    assert "_Hook" in message.to_content_string()


def test_empty_spec_clears():
    assert parse_idle_spec("   ").kind == "clear"


def test_reminder_spec_carries_duration_and_text():
    spec = parse_idle_spec("!30s look at the journal")
    assert (spec.kind, spec.seconds, spec.text) == ("say", 30.0, "look at the journal")


def test_reminder_units_are_seconds_minutes_hours():
    assert parse_idle_spec("!2m x").seconds == 120.0
    assert parse_idle_spec("!1h x").seconds == 3600.0


def test_cap_spec_parses_literal_kwargs():
    spec = parse_idle_spec('cap:DOLORES.hooks.journal:CheckJournal(window="week", limit=3)')
    assert spec.kind == "cap"
    assert spec.path == "DOLORES.hooks.journal:CheckJournal"
    assert spec.kwargs == {"window": "week", "limit": 3}


def test_cap_spec_without_call_has_empty_kwargs():
    assert parse_idle_spec("cap:DOLORES.hooks.journal:CheckJournal").kwargs == {}


@pytest.mark.parametrize("bad", [
    "!30x text",           # wrong unit
    "!30s",                # no text
    "cap:",                # no address
    'cap:mod:Cls(a=open("x"))',  # not a literal
    "remind me in 30s",    # no marker: would otherwise become reminder prose
])
def test_malformed_spec_is_refused_not_guessed(bad):
    with pytest.raises(ValueError):
        parse_idle_spec(bad)
