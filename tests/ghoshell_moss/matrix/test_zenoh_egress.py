"""Matrix zenoh egress default — congestion control is BLOCK, never zenoh's silent DROP.

zenoh's own default is DROP (a full transport buffer loses messages silently). Congestion control
is per-put / per-publisher only (`zenoh.Config` has no key for it), so the matrix layer funnels
egress through `zenoh_helper.zenoh_put` / `zenoh_declare_publisher`. These tests pin the default
and the fact that an explicit caller choice still wins.
"""

from ghoshell_moss.depends import depend_matrix

depend_matrix()
import zenoh

from ghoshell_moss.matrix.zenoh_helper import (
    EGRESS_CONGESTION_CONTROL,
    zenoh_declare_publisher,
    zenoh_put,
)


class _FakeSession:
    """Captures the kwargs handed to zenoh.Session — no transport, no network."""

    def __init__(self) -> None:
        self.puts: list[tuple] = []
        self.publishers: list[tuple] = []

    def put(self, key_expr, payload, **kwargs):
        self.puts.append((key_expr, payload, kwargs))
        return "put-sent"

    def declare_publisher(self, key_expr, **kwargs):
        self.publishers.append((key_expr, kwargs))
        return "publisher-declared"


def test_egress_default_is_block():
    assert EGRESS_CONGESTION_CONTROL == zenoh.CongestionControl.BLOCK


def test_put_defaults_to_block_and_an_explicit_choice_wins():
    session = _FakeSession()

    assert zenoh_put(session, "test/key", b"payload") == "put-sent"
    zenoh_put(session, "test/key", b"payload", congestion_control=zenoh.CongestionControl.DROP)

    assert session.puts[0][:2] == ("test/key", b"payload")
    assert session.puts[0][2]["congestion_control"] == zenoh.CongestionControl.BLOCK
    assert session.puts[1][2]["congestion_control"] == zenoh.CongestionControl.DROP


def test_declare_publisher_defaults_to_block():
    session = _FakeSession()

    assert zenoh_declare_publisher(session, "test/key") == "publisher-declared"
    assert session.publishers[0][0] == "test/key"
    assert session.publishers[0][1]["congestion_control"] == zenoh.CongestionControl.BLOCK
