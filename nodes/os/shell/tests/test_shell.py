import asyncio
import os
import time

import pytest

from ghoshell_shell.core import ShellCore, Session
from ghoshell_shell.pty import PtySession, Redactor

try:  # the sandbox this test runner lives in may forbid /dev/ptmx
    os.close(os.open("/dev/ptmx", os.O_RDWR))
    PTY_AVAILABLE = True
except OSError:
    PTY_AVAILABLE = False


# -- redactor ---------------------------------------------------------------

def test_redactor_masks_values_across_chunks():
    r = Redactor()
    r.add("s3cr3t")
    a = r.feed("hello s3c")
    b = r.feed("r3t world")
    assert "s3cr3t" not in a + b
    assert "***" in a + b


def test_redactor_leaves_plain_text_untouched():
    r = Redactor()
    assert r.feed("hello world") == "hello world"


# -- fake PTY for the state machine -----------------------------------------

class FakePty:
    def __init__(self, name, command, *, cwd=None, env=None, startup=None, profile="shell",
                 spool_path=None, on_output=None, on_prompt=None, on_secret_prompt=None, on_exit=None, **kw):
        self.name = name
        self.command = command
        self.on_output = on_output
        self.on_prompt = on_prompt
        self.on_secret_prompt = on_secret_prompt
        self.on_exit = on_exit
        self.redactor = Redactor()
        self.clean_lines = []
        self.pending = ""
        self.raw_start = 0
        self._raw = ""
        self.paused = False
        self.sent = []
        self.secrets_sent = []

    def set_inherit_env(self, inherit):
        pass

    def start(self):
        self.on_prompt()

    def sendline(self, text):
        self.sent.append(text)
        self.clean_lines.append(f"$ {text}")
        self.clean_lines.append("out:" + text)
        self._raw += f"$ {text}\nout:{text}\n"
        if self.on_output:
            self.on_output(self._raw)
        if self.on_prompt:
            self.on_prompt()

    def sendcontrol(self, ch):
        self.sent.append("^" + ch)

    def write_secret(self, value):
        self.redactor.add(value)
        self.secrets_sent.append("***")
        self.clean_lines.append("***")
        self._raw += "***\n"
        if self.on_prompt:
            self.on_prompt()

    def interrupt(self):
        self._raw += "[interrupted]"

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def kill(self):
        pass

    def close(self, *, force=False):
        pass

    def snapshot_raw(self):
        return self.raw_start, self._raw

    def raw_since(self, offset):
        return offset, self._raw, False

    def raw_offset(self):
        return self.raw_start + len(self._raw)

    def take_clean(self, cursor, limit=0):
        return len(self.clean_lines), self.clean_lines[cursor:], False

    def clean_count(self):
        return len(self.clean_lines)

    def pending_line(self):
        return ""


def _core(tmp_path, monkeypatch):
    signals = []
    frames = []

    async def broadcast(frame):
        frames.append(frame)

    core = ShellCore(project_home=tmp_path, runtime_dir=tmp_path / "runtime", signaler=signals.append)
    core.broadcast = broadcast
    monkeypatch.setattr("ghoshell_shell.core.PtySession", FakePty)
    return core, signals, frames


async def _open(core, tmp_path, name="dev"):
    await core.open_request(name, "bash", cwd=str(tmp_path))
    res = await core.approve(name, accept=True)
    assert "started" in res
    await asyncio.sleep(0.01)
    assert core.sessions[name].state == "ready"
    return core.sessions[name]


# -- core state machine -----------------------------------------------------

@pytest.mark.asyncio
async def test_open_needs_approval_and_accept_signals(tmp_path, monkeypatch):
    core, signals, frames = _core(tmp_path, monkeypatch)
    msg = await core.open_request("dev", "bash", cwd=str(tmp_path))
    assert "pending approval" in msg
    assert core.sessions["dev"].state == "pending_approval"
    assert any(f.get("type") == "approval.pending" for f in frames)
    res = await core.approve("dev", accept=True)
    assert "started" in res
    await asyncio.sleep(0.01)
    assert core.sessions["dev"].state == "ready"
    assert len(signals) >= 1


@pytest.mark.asyncio
async def test_deny_closes(tmp_path, monkeypatch):
    core, signals, frames = _core(tmp_path, monkeypatch)
    await core.open_request("no", "bash", cwd=str(tmp_path))
    res = await core.approve("no", accept=False, note="nope")
    assert "denied" in res
    assert core.sessions["no"].state == "closed"
    assert signals and "denied" in str(signals[-1])


@pytest.mark.asyncio
async def test_send_settles_and_read_advances_cursor(tmp_path, monkeypatch):
    core, signals, frames = _core(tmp_path, monkeypatch)
    s = await _open(core, tmp_path)
    await core.send("dev", "echo hello_shell")
    await asyncio.sleep(0.02)
    assert any("hello_shell" in ln for ln in s.pty.clean_lines)
    out = await core.read("dev")
    assert "hello_shell" in out
    assert s.unread() == 0
    assert "no new output" in await core.read("dev")


@pytest.mark.asyncio
async def test_human_owns_input_blocks_model_send(tmp_path, monkeypatch):
    core, signals, frames = _core(tmp_path, monkeypatch)
    await _open(core, tmp_path)
    await core.hand_over("dev")
    assert "human owns" in await core.send("dev", "echo blocked")
    await core.take_back("dev")
    assert "sent" in await core.send("dev", "echo allowed")


@pytest.mark.asyncio
async def test_human_pause_cannot_be_resumed_by_model(tmp_path, monkeypatch):
    core, signals, frames = _core(tmp_path, monkeypatch)
    await _open(core, tmp_path)
    await core.pause("dev", "human")
    assert "cannot resume" in await core.resume("dev", "model")
    assert core.sessions["dev"].paused_by == "human"
    assert "paused" in await core.send("dev", "echo x")
    assert "resumed" in await core.resume("dev", "human")
    assert core.sessions["dev"].paused_by is None


@pytest.mark.asyncio
async def test_secret_never_appears_in_raw_clean_or_signals(tmp_path, monkeypatch):
    core, signals, frames = _core(tmp_path, monkeypatch)
    s = await _open(core, tmp_path)
    await core.secret_input("dev", "TOP_SECRET_VALUE", secret_name="pw")
    assert "TOP_SECRET_VALUE" not in s.pty._raw
    assert "TOP_SECRET_VALUE" not in "\n".join(s.pty.clean_lines)
    assert "TOP_SECRET_VALUE" not in await core.read("dev")
    assert all("TOP_SECRET_VALUE" not in ex.input for ex in s.exchanges)
    assert not any("TOP_SECRET_VALUE" in str(x) for x in signals)


def test_session_limit(tmp_path):
    core = ShellCore(project_home=tmp_path, runtime_dir=tmp_path / "rt")
    for i in range(16):
        core.sessions[f"s{i}"] = Session(name=f"s{i}", command="bash")
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(core.open_request("too-many", "bash"))


# -- real PTY (skipped where the sandbox forbids /dev/ptmx) -----------------

@pytest.mark.skipif(not PTY_AVAILABLE, reason="test sandbox forbids opening /dev/ptmx")
def test_pty_echo_and_prompt(tmp_path):
    prompts = []
    import threading

    ev = threading.Event()

    def on_prompt():
        prompts.append(1)
        ev.set()

    p = PtySession("t", "bash", cwd=str(tmp_path), on_prompt=on_prompt, spool_path=tmp_path / "raw.log")
    p.start()
    assert ev.wait(5)
    ev.clear()
    p.sendline("echo hello_pty")
    assert ev.wait(5)
    deadline = time.time() + 3
    while time.time() < deadline and not any("hello_pty" in ln for ln in p.clean_lines):
        time.sleep(0.05)
    assert any("hello_pty" in ln for ln in p.clean_lines)
    p.close(force=True)


# -- first-send readiness (prompt not up yet) --------------------------------

def test_pty_marker_split_across_chunks_is_stripped():
    p = PtySession("t", "bash", profile="shell")
    p._on_prompt = lambda: None
    p._on_ready = lambda: None
    p._ingest("hello\n__MOSS_E")
    p._ingest("OP__ \n$ echo ok\nok\n")
    assert all("__MOSS" not in ln for ln in p.clean_lines)
    assert any("echo ok" in ln for ln in p.clean_lines)
    assert "__MOSS" not in p.pending_line()


def test_pty_marker_is_stripped_from_raw_stream_too():
    """The human page reads the raw stream — the prompt marker is not output."""
    p = PtySession("t", "bash", profile="shell")
    p._on_prompt = lambda: None
    p._on_ready = lambda: None
    p._ingest("hello\n__MOSS_E")
    p._ingest("OP__ \nok\n")
    _, raw = p.snapshot_raw()
    assert "__MOSS" not in raw
    assert "hello" in raw and "ok" in raw


def test_pty_marker_is_detected_as_prompt():
    p = PtySession("t", "bash", profile="shell")
    prompts, readies = [], []
    p._on_prompt = lambda: prompts.append(1)
    p._on_ready = lambda: readies.append(1)
    p._ingest("hello\n__MOSS_EOP__ ")
    assert prompts == [1]
    assert readies == [1]
    assert p.is_ready
    assert all("__MOSS_EOP__" not in ln for ln in p.clean_lines)

def test_pty_queues_input_until_ready():
    p = PtySession("t", "bash", profile="shell")
    sent = []

    class Child:
        def sendline(self, s): sent.append(("line", s))
        def send(self, s): sent.append(("text", s))
        def sendcontrol(self, c): sent.append(("control", c))

    p._child = Child()
    p.sendline("echo first")
    p.write_secret("s3cr3t")
    assert sent == []
    assert p._input_queue and len(p._input_queue) == 2
    p._mark_ready()
    assert p.is_ready
    assert [kind for kind, _ in sent] == ["line", "line"]
    assert p._input_queue == []


@pytest.mark.asyncio
async def test_send_while_starting_queues_then_ready_on_prompt(tmp_path, monkeypatch):
    core, signals, frames = _core(tmp_path, monkeypatch)
    # no prompt yet at start: state stays "starting"
    monkeypatch.setattr(FakePty, "start", lambda self: None)
    await core.open_request("dev", "bash", cwd=str(tmp_path))
    res = await core.approve("dev", accept=True)
    assert "started" in res
    s = core.sessions["dev"]
    assert s.state == "starting"
    res = await core.send("dev", "echo first")
    assert "sent" in res
    assert s.state == "starting"
    assert s.pty.sent == ["echo first"]
    # first prompt flips starting -> ready; it is not a "waiting for input" signal
    await core._on_prompt("dev")
    assert s.state == "ready"
    assert "waiting for input" not in str(signals[-1])
    assert s.exchanges[0].state == "sent"
    # next prompt settles the queued exchange and signals once
    before = len(signals)
    await core._on_prompt("dev")
    assert s.exchanges[0].state == "completed"
    assert len(signals) == before + 1
    assert "waiting for input" in str(signals[-1])
