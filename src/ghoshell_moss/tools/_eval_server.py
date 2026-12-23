"""Generic eval server — stdin/stdout JSON-line protocol.

Receives MODULE_FILE env var, compiles it, and serves exec requests over
JSON-line. Requests carry an ``id`` that is echoed in the response so the
parent can match responses to in-flight requests (pipelining + timeout).

Protocol:
  in  — {"id": "...", "code": "..."}
  out — {"id": "...", "returns": ..., "std_output": ..., "exception": ..., "traceback": ...}

Special codes:
  __SHUTDOWN__  — exit cleanly

Builtins are unrestricted (``builtins=None``): the domain module's own imports
are the declared authorization boundary, surfaced to the model as instruction.
No whitelist — containment is not this layer's job.
"""

import json as _json
import os
import signal as _signal
import sys
import traceback as _traceback
from pathlib import Path

from ghoshell_moss.core.codex.compiler import Compiler
from ghoshell_moss.core.codex.sandbox import Sandbox

# ── SIGINT: abort user code, never a foreign greenlet ──────────────────
#
# The host aborts a running request by sending SIGINT (timeout / cancel).
# Python's default handler raises KeyboardInterrupt in whatever execution
# context is running on the main thread. That is right while it is our own
# code, but some libraries switch into a greenlet of their own on the same
# thread — Playwright's sync API runs its event loop in a dispatcher
# greenlet. An exception raised there kills that greenlet and leaves the
# library wedged forever: every later call spins on the dead greenlet
# instead of returning (and its own timeout cannot fire — the loop is dead).
#
# So raise only when the current greenlet IS the main one; inside any
# foreign greenlet drop the interrupt. The call then ends on its own (its
# own timeout) and the eval loop stays healthy.
try:
    from greenlet import getcurrent as _greenlet_getcurrent
except Exception:  # greenlet is not a dependency of every domain
    _greenlet_getcurrent = None

_main_greenlet = _greenlet_getcurrent() if _greenlet_getcurrent is not None else None


def _on_sigint(signum, frame):
    if _main_greenlet is None or _greenlet_getcurrent() is _main_greenlet:
        raise KeyboardInterrupt
    # os.write: async-signal-safe-ish, and stdout is the JSON-line protocol.
    os.write(2, b"[eval_server] SIGINT dropped: a foreign greenlet is running "
                b"(the call finishes on its own timeout)\n")


_signal.signal(_signal.SIGINT, _on_sigint)

# ── Resolve module file ─────────────────────────────────────────────────

_module_file = os.environ.get("MODULE_FILE")
if not _module_file:
    print(_json.dumps({"error": "MODULE_FILE not set"}), flush=True)
    sys.exit(1)

_module_path = Path(_module_file)
if not _module_path.is_file():
    print(_json.dumps({"error": f"file not found: {_module_file}"}), flush=True)
    sys.exit(1)

_module_name = os.environ.get("MODULE_NAME", _module_path.stem)
_source = _module_path.read_text()

# ── Compile module (full builtins, executes imports/side effects) ──────

try:
    _compiler = Compiler(
        source=_source,
        modulename=_module_name,
        filename=str(_module_path),
        compile_soon=True,
    )
    _compiled = _compiler.compiled
except Exception:
    _json.dump(
        {"error": "module compilation failed", "traceback": _traceback.format_exc()},
        sys.stdout,
    )
    sys.stdout.flush()
    sys.exit(1)

# ── Sandbox (unrestricted builtins) ────────────────────────────────────

# Root sandbox holds the compiled domain objects; builtins=None → full Python
# builtins. The AI exec namespace shares the same __dict__ and inherits them.
_init_sandbox = Sandbox(
    name=_module_name,
    source=_source,
    builtins=None,
)

for _k, _v in _compiled.__dict__.items():
    if not _k.startswith("__"):
        _init_sandbox.set(_k, _v)

_sandbox = Sandbox(
    name=_module_name,
    parent=_init_sandbox,
    source=_source,
)

# ── Eval loop ──────────────────────────────────────────────────────────

print("ready", flush=True)

while True:
    try:
        _line = sys.stdin.readline()
    except KeyboardInterrupt:
        # A SIGINT meant for a running code arrived between requests — ignore it.
        continue
    if not _line:
        break
    _request = _json.loads(_line)

    _code = _request.get("code", "")
    _rid = _request.get("id")

    if _code == "__SHUTDOWN__":
        break

    try:
        _result = _sandbox.exec(_code)
    except KeyboardInterrupt:
        # The host cancelled the code that was running (SIGINT — e.g. its
        # timeout fired). Report it as this request's result and keep serving.
        print(_json.dumps({
            "id": _rid,
            "returns": None,
            "std_output": "",
            "exception": "KeyboardInterrupt: interrupted by the host",
            "traceback": None,
        }), flush=True)
        continue

    _output = {
        "id": _rid,
        "returns": repr(_result.returns) if _result.returns is not None else None,
        "std_output": _result.std_output,
        "exception": _result.exception,
        "traceback": _result.traceback,
    }
    print(_json.dumps(_output), flush=True)

# ── Cleanup ────────────────────────────────────────────────────────────

# Call close()/stop() on domain objects before destroying the sandboxes.
for _k, _v in list(_init_sandbox.module.__dict__.items()):
    if _k.startswith("_"):
        continue
    for _method in ("close", "stop"):
        _m = getattr(_v, _method, None)
        if callable(_m):
            try:
                _m()
            except Exception:
                pass
            break

_sandbox.close()
_init_sandbox.close()
