"""SessionPosition — the protocol struct both positions hold.

The container is the protocol's; attributes are the coordinates the session already holds;
body is the kind's own paragraphs. No reassurance, no restatement, no duplicated channel info.
"""

from __future__ import annotations

import pytest

from ghoshell_moss.ghosts.dolores.position import SESSION_POSITION_TAG, SessionPosition


def test_the_ego_position_carries_address_session_and_title():
    position = SessionPosition(
        address="ego",
        session_id="dsh-1",
        title="Ψ · 26-12-16 23:00:00",
        cwd="/project",
    )

    text = position.render()

    assert text.startswith(f'<{SESSION_POSITION_TAG} address="ego"')
    assert 'session_id="dsh-1"' in text
    assert 'title="Ψ · 26-12-16 23:00:00"' in text
    assert 'cwd="/project"' in text
    assert position.role == "ego"
    assert text.endswith("/>")
    assert position.body() == ""


def test_an_emanation_position_carries_coordinates_and_paragraphs():
    position = SessionPosition(
        address="emanation/explorer/alpha",
        session_id="dsh-2",
        title="Δ explorer/alpha",
        cwd="/desk",
        writable="/desk",
        fork="ego-session@42",
        excluded=["shell"],
        paragraphs=["Desk paragraphs."],
    )

    text = position.render()

    assert position.role == "emanation"
    assert 'address="emanation/explorer/alpha"' in text
    assert 'session_id="dsh-2"' in text
    assert 'title="Δ explorer/alpha"' in text
    assert 'cwd="/desk"' in text
    assert 'writable="/desk"' in text
    assert 'fork="ego-session@42"' in text
    assert 'excluded="shell"' in text
    assert "mailbox=" not in text, "the address is the mailbox account; no duplicate"
    assert "writes stop at" not in text, "no prose restating the attributes"
    assert "Disabled tools" not in text
    assert "Desk paragraphs." in text
    assert "misdelivered" not in text
    assert "one of us" not in text
    assert text.endswith(f"</{SESSION_POSITION_TAG}>")


def test_unset_coordinates_are_omitted():
    position = SessionPosition(address="emanation/work/alpha", cwd="/project")

    text = position.render()

    assert 'address="emanation/work/alpha"' in text
    assert 'session_id="' not in text
    assert 'title="' not in text
    assert 'writable="' not in text
    assert 'fork="' not in text
    assert 'excluded="' not in text


def test_the_address_is_validated():
    with pytest.raises(ValueError, match="address"):
        SessionPosition(address="probe/alpha")
    with pytest.raises(ValueError, match="address"):
        SessionPosition(address="emanation/only-two")
