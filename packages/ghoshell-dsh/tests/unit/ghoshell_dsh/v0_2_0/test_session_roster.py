"""session/list and session/rename — reading and writing the roster.

Covered:
- list_sessions rides the ``_request`` envelope and parses projections.values.title out of the
  items.
- rename_session rides the ``request`` envelope (the two typert routes use different argument
  keys): one rename by id.
"""

import asyncio

from ghoshell_dsh.v0_2_0.launcher import DshConnection, DshConnectionConfig


def _conn() -> DshConnection:
    return DshConnection(DshConnectionConfig())


def test_list_sessions_parses_items_and_uses_the_typert_envelope():
    conn = _conn()
    calls: list[tuple[str, object, str]] = []

    async def typert(method, request=None, *, args_key="_request", **kwargs):
        calls.append((method, request, args_key))
        return {
            "items": [
                {
                    "sessionId": "s1",
                    "updatedAt": 1794473812769,
                    "running": True,
                    "blank": False,
                    "cwd": "/proj",
                    "projections": {"values": {"title": "Ψ · 26-11-12 16:56:52"}},
                },
                {"sessionId": "s2", "updatedAt": 1, "running": False, "blank": True},
            ]
        }

    conn.client.typert = typert  # type: ignore[method-assign]
    items = asyncio.run(conn.list_sessions())

    assert [item.sessionId for item in items] == ["s1", "s2"]
    assert items[0].cwd == "/proj"
    assert items[0].projections is not None
    assert items[0].projections.values["title"] == "Ψ · 26-11-12 16:56:52"
    assert items[1].projections is None
    assert calls == [("session/list", {}, "_request")]


def test_rename_session_sends_the_request_under_its_own_key():
    conn = _conn()
    calls: list[tuple[str, object, str]] = []

    async def typert(method, request=None, *, args_key="_request", **kwargs):
        calls.append((method, request, args_key))
        return {}

    conn.client.typert = typert  # type: ignore[method-assign]
    asyncio.run(conn.rename_session("s1", "Ω · 26-11-12 16:56–18:07"))

    assert calls == [
        ("session/rename", {"sessionId": "s1", "title": "Ω · 26-11-12 16:56–18:07"}, "request")
    ]
