"""Behavioural evidence for the agentPresets read face — the envelope args and the return-value
modelling.

Covered:
- ``agentPresets/list`` takes no argument: the envelope args must be ``{}``, not
  ``{"request": None}``.
- ``agentPresets/read``'s only argument is the preset id: the args must be
  ``{"agentPreset": <id>}``.
- a broken declaration in the roster: while ``broken`` holds a value the row stays in the
  roster, kept apart from disappeared.
- dsh omits optional fields (name / description / broken); absent is not the same as broken.

What is pinned here is **the envelope shape sent to dsh** — that is the contract with the
engine, not an internal implementation detail; ``_invoke`` is merely the place it is caught and
examined at.
"""

import logging

import pytest

from ghoshell_dsh.v0_2_0.client import DshClient
from ghoshell_dsh.v0_2_0.types.presets import (
    AgentPresetDocument,
    AgentPresetRoster,
    AgentPresetRow,
)


class _RecordingClient(DshClient):
    """Replace ``_invoke`` with a scripted client: no http, only the envelope and the model
    parsing are checked."""

    def __init__(self, answers: dict[str, dict]) -> None:
        super().__init__("http://dsh.invalid", logging.getLogger("test.presets"))
        self._answers = answers
        self.calls: list[tuple[str, dict]] = []

    async def _invoke(self, method, args, timeout=None):  # type: ignore[override]
        self.calls.append((method, args))
        return self._answers[method]


@pytest.mark.asyncio
async def test_list_is_a_no_arg_verb():
    client = _RecordingClient(
        {"agentPresets/list": {"presets": [{"id": "web", "isDefault": True}]}}
    )
    try:
        roster = await client.agent_presets()
    finally:
        await client.close()

    assert client.calls == [("agentPresets/list", {})]
    assert isinstance(roster, AgentPresetRoster)
    assert [row.id for row in roster.presets] == ["web"]
    assert roster.presets[0].isDefault is True


@pytest.mark.asyncio
async def test_read_sends_the_preset_id_as_the_only_arg():
    client = _RecordingClient(
        {
            "agentPresets/read": {
                "agentPreset": "web",
                "content": "- plugin: a\n- plugin: b\n",
                "name": "Web",
            }
        }
    )
    try:
        document = await client.agent_preset("web")
    finally:
        await client.close()

    assert client.calls == [("agentPresets/read", {"agentPreset": "web"})]
    assert isinstance(document, AgentPresetDocument)
    assert document.agentPreset == "web"
    assert document.content == "- plugin: a\n- plugin: b\n"
    assert document.description is None


def test_a_broken_preset_stays_in_the_roster():
    """A broken declaration stays in the roster — disappeared and broken are two different
    things."""
    roster = AgentPresetRoster.model_validate(
        {
            "presets": [
                {"id": "web", "isDefault": True, "name": "Web", "description": "for the web"},
                {"id": "half", "broken": "missing plugin: x"},
            ]
        }
    )
    assert [row.id for row in roster.presets] == ["web", "half"]
    assert roster.presets[1].broken == "missing plugin: x"
    assert roster.presets[1].name is None
    assert roster.presets[1].isDefault is False


def test_row_defaults_match_what_dsh_may_omit():
    row = AgentPresetRow.model_validate({"id": "silent"})
    assert row.name is None
    assert row.description is None
    assert row.broken is None
    assert row.isDefault is False
