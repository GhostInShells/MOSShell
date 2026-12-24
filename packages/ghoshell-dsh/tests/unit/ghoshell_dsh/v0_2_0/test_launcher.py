"""Behavioural evidence for DshLauncher's remote stream ingestion — the $events
emit/waterfall/ready dispatch plus the workspace follow stream.

The session/follow ingestion face:
- an `event` frame → SessionEvent.from_dict → session.accept_session_event.
- `assistant-stream` start/chunk frames → a synthesised assistant/chunk event (turn/step filled
  in by the start frame).
- a snapshot frame → fed to session.accept_follow_snapshot (cursor + header); an end frame is
  ignored silently.
- `_open_follow_stream`'s open payload pins the wire contract
  ({args:{address, assistantStream:true}}).
"""

import asyncio
import contextlib
import json
import logging
import sys
import time
import types

import pytest
import websockets

import ghoshell_dsh.v0_2_0.launcher as launcher_mod
from ghoshell_dsh.v0_2_0.launcher import (
    DSH_BINARY_ENV,
    DshConnection,
    DshConnectionConfig,
    DshLauncher,
    DshLauncherConfig,
    resolve_dsh_binary,
)
from ghoshell_dsh.v0_2_0.session import DshSession


class _RpcClient:
    """The dummy client for the $events/result answering face — it records rpc(method, payload)."""

    def __init__(self):
        self.rpc_calls: list[tuple[str, dict]] = []

    async def rpc(self, method, payload):
        self.rpc_calls.append((method, payload))
        return {"ok": True}


def _make_launcher() -> DshLauncher:
    return DshLauncher(DshLauncherConfig())


def _item(value: dict) -> str:
    return json.dumps({"type": "item", "streamId": "moss-events", "value": value})


def _follow_item(session_id: str, value: dict) -> str:
    return json.dumps({"type": "item", "streamId": f"moss-follow-{session_id}", "value": value})


def _workspace_item(value: dict) -> str:
    return json.dumps({"type": "item", "streamId": "moss-workspaces", "value": value})


def _workspace_baseline(items: list[dict]) -> dict:
    return {"type": "baseline", "value": {"items": items, "archivedSessionIds": []}}


class _DummyClient:
    """create_session builds a DshSession without touching the client, so a dummy will do."""

    async def close(self) -> None:
        """The connection calls client.close() on exit; the dummy has nothing to do here."""

    pass


class _FakeWs:
    """A dummy WS that records what is sent, used to pin the stream-opening wire contract."""

    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, raw: str):
        self.sent.append(json.loads(raw))


async def _drain(session: DshSession) -> None:
    """Wait for the session's consume task to work through the frames already queued (a
    white-box check: watch the internal queue drain)."""
    for _ in range(1000):
        if not session._queue:
            return
        await asyncio.sleep(0)
    raise AssertionError("session consume queue did not drain")


@pytest.mark.asyncio
async def test_dispatch_emit_routes_to_handlers():
    launcher = _make_launcher()
    seen: list[tuple[str, list]] = []
    launcher.on_remote_emit(lambda event, args: seen.append((event, args)))
    await launcher._dispatch_raw_frame(
        _item({"type": "emit", "event": "api-session/status", "args": ["s1", True]})
    )
    assert seen == [("api-session/status", ["s1", True])]


@pytest.mark.asyncio
async def test_dispatch_ready_binds_client_id():
    launcher = _make_launcher()
    await launcher._dispatch_raw_frame(
        _item({"type": "ready", "clientId": "c1", "host": {"home": "/x"}})
    )
    assert launcher._remote_client_id == "c1"


@pytest.mark.asyncio
async def test_dispatch_waterfall_sends_result():
    launcher = _make_launcher()
    launcher.client = _RpcClient()
    # Take a ready first to bind the clientId, then take the waterfall.
    await launcher._dispatch_raw_frame(_item({"type": "ready", "clientId": "c1", "host": {}}))
    launcher.on_remote_waterfall(lambda event, request: {"kind": "result", "value": {"ok": True}})
    await launcher._dispatch_raw_frame(
        _item({"type": "waterfall", "event": "approval/request", "eventId": "e1", "agentId": "a1", "request": {}})
    )
    assert launcher.client.rpc_calls == [
        ("$events/result", {"args": {"clientId": "c1", "eventId": "e1", "outcome": {"kind": "result", "value": {"ok": True}}}})
    ]


@pytest.mark.asyncio
async def test_dispatch_waterfall_defaults_to_next():
    """A waterfall with no handler answers next by default (lets it pass) and does not break the
    stream."""
    launcher = _make_launcher()
    launcher.client = _RpcClient()
    await launcher._dispatch_raw_frame(_item({"type": "ready", "clientId": "c1", "host": {}}))
    await launcher._dispatch_raw_frame(
        _item({"type": "waterfall", "event": "approval/request", "eventId": "e2", "agentId": "a1", "request": {}})
    )
    assert launcher.client.rpc_calls[0][0] == "$events/result"
    assert launcher.client.rpc_calls[0][1]["args"]["outcome"] == {"kind": "next"}


@pytest.mark.asyncio
async def test_workspaces_reads_follow_baseline():
    """The workspace/follow baseline frame loads the workspace list (since 0.1.5 there is no
    workspace.list verb)."""
    launcher = _make_launcher()
    await launcher._dispatch_raw_frame(_workspace_item(_workspace_baseline([
        {"workspaceId": "w1", "path": "/tmp/a", "title": "A"},
    ])))
    assert [w.workspaceId for w in await launcher.workspaces()] == ["w1"]


@pytest.mark.asyncio
async def test_workspaces_awaits_baseline():
    """workspaces() waits while the baseline is missing and returns once the frame arrives."""
    launcher = _make_launcher()
    task = asyncio.create_task(launcher.workspaces())
    await asyncio.sleep(0)  # let workspaces() get into its wait
    await launcher._dispatch_raw_frame(_workspace_item(_workspace_baseline([
        {"workspaceId": "w1", "path": "/tmp/a"},
    ])))
    ws = await asyncio.wait_for(task, 1)
    assert [w.workspaceId for w in ws] == ["w1"]


@pytest.mark.asyncio
async def test_workspace_for_path_resolves():
    launcher = _make_launcher()
    await launcher._dispatch_raw_frame(_workspace_item(_workspace_baseline([
        {"workspaceId": "w1", "path": "/tmp/a", "title": "A"},
    ])))
    found = await launcher.workspace_for_path("/tmp/a")
    assert found is not None and found.title == "A"
    assert await launcher.workspace_for_path("/tmp/nonexistent") is None


# ---- the session/follow ingestion face ---- #


@pytest.mark.asyncio
async def test_open_follow_stream_sends_request_payload():
    """The stream-opening payload pins the wire contract: follow(request, signal)'s named args
    hold only the request field."""
    launcher = _make_launcher()
    ws = _FakeWs()
    await launcher._open_follow_stream(ws, "s1")
    assert ws.sent == [{
        "type": "open",
        "streamId": "moss-follow-s1",
        "endpoint": "session/follow",
        "payload": {"args": {"request": {"address": {"kind": "session", "sessionId": "s1"}, "assistantStream": True}}},
    }]


@pytest.mark.asyncio
async def test_open_workspace_stream_sends_empty_args():
    """workspace/follow is a stream verb taking no argument — the open payload has empty args."""
    launcher = _make_launcher()
    ws = _FakeWs()
    await launcher._open_workspace_stream(ws)
    assert ws.sent == [{
        "type": "open",
        "streamId": "moss-workspaces",
        "endpoint": "workspace/follow",
        "payload": {"args": {}},
    }]


@pytest.mark.asyncio
async def test_follow_event_frame_feeds_session():
    """An `event` frame → SessionEvent.from_dict → session.accept_session_event, with the event
    name and payload preserved faithfully."""
    launcher = _make_launcher()
    launcher.client = _DummyClient()
    session = launcher.attach_session("s1")
    seen: list[tuple[str, dict]] = []

    async def on_event(event) -> None:
        seen.append((event.meta.type, event.data))

    session.on_session_event("*", on_event)
    async with session:
        await launcher._dispatch_raw_frame(_follow_item("s1", {
            "type": "event",
            "event": {"type": "tool/call", "seq": 5, "time": 100,
                      "data": {"callId": "c1", "name": "moss_interleaved_ctml"}},
        }))
        await _drain(session)

    assert seen == [("tool/call", {"callId": "c1", "name": "moss_interleaved_ctml"})]


@pytest.mark.asyncio
async def test_follow_assistant_stream_synthesizes_chunk():
    """An assistant-stream chunk frame → a synthesised assistant/chunk (turn/step filled in by the
    start frame), fed to the session."""
    launcher = _make_launcher()
    launcher.client = _DummyClient()
    session = launcher.attach_session("s1")
    seen: list[dict] = []

    async def on_chunk(event) -> None:
        seen.append(event.data)

    session.on_session_event("assistant/chunk", on_chunk)
    async with session:
        await launcher._dispatch_raw_frame(_follow_item("s1", {
            "type": "assistant-stream",
            "frame": {"type": "start", "turn": 2, "step": 3},
        }))
        await launcher._dispatch_raw_frame(_follow_item("s1", {
            "type": "assistant-stream",
            "frame": {"type": "chunk", "time": 200,
                      "chunk": {"type": "text-delta", "index": 0, "text": "<say>"}},
        }))
        await _drain(session)

    assert seen == [{"turn": 2, "step": 3, "chunk": {"type": "text-delta", "index": 0, "text": "<say>"}}]


@pytest.mark.asyncio
async def test_follow_snapshot_and_end_feed_no_events():
    """A snapshot (which only records cursor/header) and an end (a terminator) feed no session
    event — the live flow consumes only event and assistant-stream."""
    launcher = _make_launcher()
    launcher.client = _DummyClient()
    session = launcher.attach_session("s1")
    seen: list[str] = []

    async def on_any(event) -> None:
        seen.append(event.meta.type)

    session.on_session_event("*", on_any)
    async with session:
        await launcher._dispatch_raw_frame(_follow_item("s1", {"type": "snapshot", "cursor": 0, "records": []}))
        await launcher._dispatch_raw_frame(_follow_item("s1", {
            "type": "assistant-stream",
            "frame": {"type": "end"},
        }))
        await _drain(session)

    assert seen == []


# ---- follow stream exclusivity / de-duplication (the 2026-11-12 1008 regression) ---- #
# The host's reaction to a **duplicated streamId on one connection** is not to reject that frame
# but to close the whole mux (1008). So one bypass note calling on a session the ego was already
# following took the ghost's entire downstream transport with it. Three behaviours pin that class
# of accident down at the connection layer: follow=False opens no stream / one session has one
# follow owner / one streamId is opened once per connection.


@pytest.mark.asyncio
async def test_create_session_without_follow_opens_no_stream():
    """follow=False is a pure handle: it opens no stream, registers nothing and sends no frame —
    it must not be able to affect the mux."""
    launcher = _make_launcher()
    launcher.client = _DummyClient()
    ws = _FakeWs()
    launcher._ws = ws
    session = launcher.attach_session("s1", follow=False)
    await asyncio.sleep(0)
    assert ws.sent == []
    await session.close()
    await asyncio.sleep(0)
    assert ws.sent == []
    # It did not take the session's follow right: following afterwards collides with nothing and
    # opens exactly one stream.
    launcher.attach_session("s1")
    await _wait_until(lambda: ws.sent)
    await asyncio.sleep(0)
    assert [m["streamId"] for m in ws.sent] == ["moss-follow-s1"]


@pytest.mark.asyncio
async def test_second_follow_of_the_same_session_is_refused():
    """A session allows one follow owner: a second one would duplicate the streamId, so this
    raises instead of sending the frame."""
    launcher = _make_launcher()
    launcher.client = _DummyClient()
    launcher.attach_session("s1")
    with pytest.raises(RuntimeError) as ei:
        launcher.attach_session("s1")
    assert "1008" in str(ei.value)
    assert "follow=False" in str(ei.value)


@pytest.mark.asyncio
async def test_closing_a_followed_session_releases_its_stream():
    """Closing a followed session sends the host a cancel, after which it can be followed again —
    with a different streamId."""
    launcher = _make_launcher()
    launcher.client = _DummyClient()
    ws = _FakeWs()
    launcher._ws = ws
    session = launcher.attach_session("s1")
    await _wait_until(lambda: ws.sent)
    await session.close()
    await _wait_until(lambda: [m for m in ws.sent if m["type"] == "cancel"])
    # Reopening no longer raises already followed, which means the registration really was
    # released. The host may not have reclaimed the old id yet, hence a new one.
    launcher.attach_session("s1")
    await _wait_until(lambda: len(ws.sent) == 3)
    assert [m["streamId"] for m in ws.sent] == [
        "moss-follow-s1", "moss-follow-s1", "moss-follow-s1-1",
    ]


@pytest.mark.asyncio
async def test_open_follow_stream_is_deduplicated_per_connection():
    """One streamId is opened once per connection; a new connection must open it again (the host
    stops every stream along with the old socket)."""
    launcher = _make_launcher()
    ws = _FakeWs()
    await launcher._open_follow_stream(ws, "s1")
    await launcher._open_follow_stream(ws, "s1")
    assert len(ws.sent) == 1
    other = _FakeWs()
    await launcher._open_follow_stream(other, "s1")
    assert len(other.sent) == 1


class _StrictMux:
    """The smallest stand-in for the host mux: one connection, where a duplicate streamId means a
    1008 that closes the whole socket.

    This copies ``stream-server.js``'s semantics: ``receive()`` throws on a duplicate id, and it
    throws inside the whole socket's receive loop — what closes is the connection, not the one
    stream. The 1008 seen on the real machine is exactly this rule firing.
    """

    def __init__(self) -> None:
        self.opened: list[str] = []
        self.violations: list[str] = []

    async def handle(self, ws) -> None:
        with contextlib.suppress(websockets.exceptions.ConnectionClosed):
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict) or msg.get("type") != "open":
                    continue
                stream_id = str(msg.get("streamId"))
                if stream_id in self.opened:
                    self.violations.append(stream_id)
                    await ws.close(code=1008, reason="invalid Remote stream request")
                    return
                self.opened.append(stream_id)


@pytest.mark.asyncio
async def test_a_unary_handle_next_to_a_followed_session_does_not_kill_the_mux(monkeypatch):
    """One connection shaped like the real thing: the ego's follow stream plus a bypass note's
    one-shot handle.

    The bypass borrows the ego's **own** session id, so it has to be a pure handle
    (follow=False): one more open frame with the same streamId and the host closes the whole mux
    (1008), after which the ghost hears no downstream event at all.
    """
    monkeypatch.delenv("DSH_WEB_TOKEN", raising=False)
    host = _StrictMux()
    server = await websockets.serve(host.handle, "127.0.0.1", 0)
    try:
        port = server.sockets[0].getsockname()[1]
        conn = DshConnection(DshConnectionConfig(host="127.0.0.1", port=port))
        conn.client = _DummyClient()
        async with conn:
            await _wait_until(lambda: "moss-events" in host.opened)
            conn.attach_session("s1")                      # ego: a long-held follow
            await _wait_until(lambda: "moss-follow-s1" in host.opened)
            note = conn.attach_session("s1", follow=False)  # bypass note: a one-shot handle
            await asyncio.sleep(0.05)  # leave room for a frame, if it were going to open a stream
            await note.close()
            await asyncio.sleep(0.05)

        assert host.violations == []
        assert host.opened.count("moss-follow-s1") == 1
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_mux_faults_reach_the_injected_logger(monkeypatch):
    """A dropped link is a WARNING-level event, and it must land on the injected logger.

    Without a logger the launcher falls back to ``logging.getLogger("ghoshell_dsh...")`` — and
    with no handler on the root, a WARNING only reaches the terminal through Python's lastResort.
    So the fault really happens while the main log stays blank, and operations sees a ghost that
    suddenly went deaf (2026-11-12: ``mux connection closed`` appeared only on the terminal).
    """
    monkeypatch.delenv("DSH_WEB_TOKEN", raising=False)

    async def handler(ws) -> None:
        """A fake mux: it drops at once, the way the host closes on a violation."""
        await ws.close(code=1008, reason="invalid Remote stream request")

    server = await websockets.serve(handler, "127.0.0.1", 0)
    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    collector = _Collect()
    logger = logging.getLogger("moss.test.launcher")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(collector)
    try:
        port = server.sockets[0].getsockname()[1]
        conn = DshConnection(DshConnectionConfig(host="127.0.0.1", port=port), logger=logger)
        async with conn:
            await _wait_until(
                lambda: any("mux connection closed" in r.getMessage() for r in records)
            )
    finally:
        logger.removeHandler(collector)
        server.close()
        await server.wait_closed()


# ---- the mux inbound limit (the 2026-10-15 silent-CTML-failure regression) ---- #
# A reconnect payload larger than the library's 1 MiB default must get through — swallow the
# default and the link drops with 1009, the host-side tool (CTML) fails silently with it, and
# bash keeps working because it does not travel the mux, so everything looks fine. A real WS pins
# this down.


async def _wait_until(predicate, timeout: float = 5.0):
    """Poll until the condition holds and return its value; a timeout is a failure (rather than
    guessing the timing with a fixed sleep)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met before timeout")


@pytest.mark.asyncio
async def test_mux_delivers_inbound_frame_over_library_default(monkeypatch):
    """With no inbound limit, a reconnect payload larger than websockets' 1 MiB default must come
    through and be dispatched."""
    monkeypatch.delenv("DSH_WEB_TOKEN", raising=False)
    huge = "x" * (2 * 2**20)
    frame = json.dumps({
        "type": "item", "streamId": "moss-events",
        "value": {"type": "emit", "event": "api-session/status", "args": [huge]},
    })
    assert len(frame) > 2**20, "the test frame must really cross the line, or it proves nothing"

    async def handler(ws) -> None:
        """A fake mux: on the first open it sends the over-the-line frame, then holds the
        connection."""
        sent = False
        async for _raw in ws:
            if sent:
                continue
            sent = True
            await ws.send(frame)

    server = await websockets.serve(handler, "127.0.0.1", 0)
    try:
        port = server.sockets[0].getsockname()[1]
        conn = DshConnection(DshConnectionConfig(host="127.0.0.1", port=port))
        seen: list[tuple[str, list]] = []
        conn.on_remote_emit(lambda event, args: seen.append((event, args)))
        async with conn:
            await _wait_until(lambda: seen)
            assert seen[0][1] == [huge]
    finally:
        server.close()
        await server.wait_closed()


# ── the dsh executable resolution contract: DSH_BINARY env → PATH, and a failed resolution names
# the requested value ───────────────────────────────────────────────────────────────────────

def _fake_exe(tmp_path, name: str) -> str:
    """Create an executable in tmp_path and return its absolute path (so which can hit it, without
    depending on a binary on the host)."""
    exe = tmp_path / name
    exe.write_text("")
    exe.chmod(0o755)
    return str(exe)


def test_resolve_dsh_binary_from_env(tmp_path, monkeypatch):
    """DSH_BINARY takes effect — pinning one ghost to a specific dsh without touching the global
    install (the only version-pinning mechanism)."""
    env_dsh = _fake_exe(tmp_path, "env-dsh")
    monkeypatch.setenv(DSH_BINARY_ENV, env_dsh)
    assert resolve_dsh_binary() == env_dsh


def test_resolve_dsh_binary_path_default(tmp_path, monkeypatch):
    """With the env unset and no kernel package, it falls back to `dsh` on PATH."""
    path_dsh = _fake_exe(tmp_path, "dsh")
    monkeypatch.delenv(DSH_BINARY_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "ghoshell_dolores_kernel", None)
    monkeypatch.setitem(sys.modules, "ghoshell_dolores_kernel.runtime", None)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert resolve_dsh_binary() == path_dsh


def _fake_kernel_package(monkeypatch, binary_path: str | None = None, error: Exception | None = None):
    """Install a fake ``ghoshell_dolores_kernel.runtime`` module into sys.modules."""
    package = types.ModuleType("ghoshell_dolores_kernel")
    runtime = types.ModuleType("ghoshell_dolores_kernel.runtime")

    def bundled_runtime_path():
        if error is not None:
            raise error
        return binary_path

    runtime.bundled_runtime_path = bundled_runtime_path
    package.runtime = runtime
    monkeypatch.setitem(sys.modules, "ghoshell_dolores_kernel", package)
    monkeypatch.setitem(sys.modules, "ghoshell_dolores_kernel.runtime", runtime)


def test_resolve_dsh_binary_prefers_bundled_kernel_over_path(tmp_path, monkeypatch):
    """An importable kernel package supplies its bundled runtime ahead of PATH."""
    kernel_exe = _fake_exe(tmp_path, "kernel-runtime")
    path_dsh = _fake_exe(tmp_path, "dsh")
    monkeypatch.delenv(DSH_BINARY_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    _fake_kernel_package(monkeypatch, kernel_exe)
    assert resolve_dsh_binary() == kernel_exe


def test_resolve_dsh_binary_env_beats_bundled_kernel(tmp_path, monkeypatch):
    """An explicit DSH_BINARY still wins over the kernel package."""
    env_dsh = _fake_exe(tmp_path, "env-dsh")
    kernel_exe = _fake_exe(tmp_path, "kernel-runtime")
    monkeypatch.setenv(DSH_BINARY_ENV, env_dsh)
    _fake_kernel_package(monkeypatch, kernel_exe)
    assert resolve_dsh_binary() == env_dsh


def test_resolve_dsh_binary_falls_back_when_kernel_package_broken(tmp_path, monkeypatch):
    """A broken kernel package import or lookup must not break the fallback to PATH."""
    path_dsh = _fake_exe(tmp_path, "dsh")
    monkeypatch.delenv(DSH_BINARY_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    _fake_kernel_package(monkeypatch, error=RuntimeError("broken runtime"))
    assert resolve_dsh_binary() == path_dsh
    _fake_kernel_package(monkeypatch, str(tmp_path / "missing-runtime"))
    assert resolve_dsh_binary() == path_dsh


def test_resolve_dsh_binary_missing_names_requested(monkeypatch):
    """When resolution fails the error names the requested value and its source — a typo surfaces on
    the spot instead of as a bare FileNotFoundError at spawn time."""
    monkeypatch.setenv(DSH_BINARY_ENV, "/nope/definitely-missing-dsh")
    with pytest.raises(RuntimeError) as ei:
        resolve_dsh_binary()
    assert "/nope/definitely-missing-dsh" in str(ei.value)


def test_launcher_construction_does_not_touch_path(monkeypatch):
    """Building the object must not resolve dsh — a construction that never spawns (a test, say)
    must not depend on dsh being on PATH; resolution waits until spawn."""
    monkeypatch.delenv(DSH_BINARY_ENV, raising=False)
    monkeypatch.setenv("PATH", "")
    DshLauncher(DshLauncherConfig())


def test_printed_web_url_writes_host_port_and_token_back():
    """The URL dsh prints is its own origin — host, port and token are all parsed from it and
    written back into the local config.

    With `--port 0` the configured port is 0 and the real one exists only on that line; leave it
    unread and the mux never connects.
    """
    launcher = DshLauncher(DshLauncherConfig(port=0))
    launcher._maybe_capture_token("dsh web: http://127.0.0.1:54321/?token=abc_DEF-123")
    assert launcher.token() == "abc_DEF-123"
    assert launcher.web_url() == "http://127.0.0.1:54321/?token=abc_DEF-123"
    assert launcher.config.host == "127.0.0.1"
    assert launcher.config.port == 54321
    assert launcher.config.mux_url == "ws://127.0.0.1:54321/api/remote.mux"
    assert launcher.client.base_url == "http://127.0.0.1:54321"


def test_public_web_url_is_not_adopted_as_the_bind_origin():
    """A non-loopback URL is publicUrl's advertisement, not the bind address — it must not be used
    to rebase the mux."""
    launcher = DshLauncher(DshLauncherConfig(host="127.0.0.1", port=0))
    launcher._maybe_capture_token("dsh web: https://app.example.com/ui/?token=abc")
    assert launcher.token() == "abc"
    assert launcher.web_url() == "https://app.example.com/ui/?token=abc"
    assert launcher.config.host == "127.0.0.1"
    assert launcher.config.port == 0
    assert launcher.client.base_url == "http://127.0.0.1:0"


def test_explicit_port_is_kept_when_the_printed_url_agrees():
    """A fixed port is the ordinary path: when the URL agrees with the config, nothing is
    rewritten."""
    launcher = DshLauncher(DshLauncherConfig(host="127.0.0.1", port=23080))
    launcher._maybe_capture_token("dsh web: http://127.0.0.1:23080/?token=tok")
    assert launcher.config.port == 23080
    assert launcher.client.base_url == "http://127.0.0.1:23080"
