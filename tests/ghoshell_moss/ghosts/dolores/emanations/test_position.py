"""SessionPosition — the protocol struct both positions hold.

The container is the protocol's; attributes are the coordinates the session already holds;
body is the protocol lines plus the kind's own paragraphs. No reassurance, no restatement.
"""

from __future__ import annotations

from ghoshell_moss.ghosts.dolores.position import SESSION_POSITION_TAG, SessionPosition


def test_the_ego_position_is_self_contained_without_a_body():
    position = SessionPosition(
        role="ego",
        ghost="moss",
        name="ego",
        cwd="/project",
        mailbox="ghost/moss",
    )

    text = position.render()

    assert text.startswith(f'<{SESSION_POSITION_TAG} role="ego" ghost="moss"')
    assert 'name="ego"' in text
    assert 'cwd="/project"' in text
    assert 'mailbox="ghost/moss"' in text
    assert text.endswith("/>")
    assert position.body() == ""


def test_an_emanation_position_carries_coordinates_and_paragraphs():
    position = SessionPosition(
        role="emanation",
        ghost="moss",
        name="explorer/alpha",
        kind="explorer",
        cwd="/desk",
        writable="/desk",
        mailbox="emanation/explorer/alpha",
        fork="ego-session@42",
        excluded=["shell"],
        paragraphs=["Desk paragraphs."],
    )

    text = position.render()

    assert 'role="emanation"' in text
    assert 'kind="explorer"' in text
    assert 'name="explorer/alpha"' in text
    assert 'cwd="/desk"' in text
    assert 'writable="/desk"' in text
    assert 'mailbox="emanation/explorer/alpha"' in text
    assert 'fork="ego-session@42"' in text
    assert 'excluded="shell"' in text
    assert "writes stop at /desk" in text
    assert "Disabled tools: `shell`" in text
    assert "Desk paragraphs." in text
    assert "misdelivered" not in text
    assert "one of us" not in text
    assert text.endswith(f"</{SESSION_POSITION_TAG}>")


def test_a_read_only_emanation_renders_the_read_only_scope():
    position = SessionPosition(
        role="emanation",
        ghost="moss",
        name="work/alpha",
        kind="work",
        cwd="/project",
    )

    text = position.render()

    assert "cannot write" in text
    assert "writable=" not in text
