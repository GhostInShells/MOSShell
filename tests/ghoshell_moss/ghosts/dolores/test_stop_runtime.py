"""stop_runtime: prepare checks defer one cleanup turn; otherwise the stop is only a flag
that takes effect at turn/end (never inside the command)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ghoshell_moss.ghosts.dolores._runtime import Dolores


class _Matrix:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


class _Lifecycle:
    def __init__(self, notes):
        self.notes = notes
        self.calls = 0

    async def fire_shutdown(self, event):
        self.calls += 1
        return list(self.notes)


class _Ego:
    def __init__(self):
        self.granted = False
        self.requested = []
        self.cleared = 0

    def stop_cleanup_granted(self):
        return self.granted

    def request_stop_cleanup(self, notes):
        self.requested.append(list(notes))
        self.granted = True

    def clear_stop_cleanup(self):
        self.cleared += 1


@pytest.mark.asyncio
async def test_stop_runtime_with_notes_defers_for_one_cleanup_turn_then_flags():
    matrix, ego = _Matrix(), _Ego()
    lifecycle = _Lifecycle(["emanations still live: commune/x (running)"])
    fake = SimpleNamespace(
        _lifecycle=lifecycle, _ego=ego, _matrix=matrix, _shutdown_reboot=False,
        _stop_pending=False,
    )
    first = await Dolores._request_stop_runtime(fake, reboot=False)
    assert "deferred" in first and "cleanup turn" in first
    assert matrix.closed == 0
    assert ego.requested == [["emanations still live: commune/x (running)"]]

    # the cleanup turn calls it again (granted) → flags for the turn boundary, still not closing
    second = await Dolores._request_stop_runtime(fake, reboot=False)
    assert "requested" in second and "end of this turn" in second
    assert fake._stop_pending is True
    assert matrix.closed == 0
    assert ego.cleared >= 1
    # turn/end applies it
    Dolores._apply_pending_stop(fake)
    assert matrix.closed == 1


@pytest.mark.asyncio
async def test_stop_runtime_without_notes_flags_for_turn_end():
    matrix, ego = _Matrix(), _Ego()
    fake = SimpleNamespace(
        _lifecycle=_Lifecycle([]), _ego=ego, _matrix=matrix, _shutdown_reboot=False,
        _stop_pending=False,
    )
    out = await Dolores._request_stop_runtime(fake, reboot=False)
    assert "requested" in out and "无梦" in out and "end of this turn" in out
    assert matrix.closed == 0, "stop_runtime must not close the matrix inside the command"
    assert fake._stop_pending is True and fake._shutdown_reboot is False
    assert ego.requested == []


def test_apply_pending_stop_is_one_shot_and_noop_when_unset():
    matrix = _Matrix()
    fake = SimpleNamespace(_matrix=matrix, _stop_pending=False)
    Dolores._apply_pending_stop(fake)
    assert matrix.closed == 0
    fake._stop_pending = True
    Dolores._apply_pending_stop(fake)
    Dolores._apply_pending_stop(fake)
    assert matrix.closed == 1


def test_stop_cleanup_flags_on_ego_are_one_shot():
    """ego: request → pending drives next frame; granted covers pending or active."""
    from ghoshell_moss.ghosts.dolores._ego import DoloresEgo

    ego = object.__new__(DoloresEgo)
    ego._stop_cleanup_notes = []
    ego._stop_cleanup_pending = False
    ego._stop_cleanup_active = False
    assert ego.stop_cleanup_granted() is False
    ego.request_stop_cleanup(["note"])
    assert ego.stop_cleanup_wants_next_frame() is True
    assert ego.stop_cleanup_granted() is True
    ego.clear_stop_cleanup()
    assert ego.stop_cleanup_wants_next_frame() is False
    assert ego.stop_cleanup_granted() is False
