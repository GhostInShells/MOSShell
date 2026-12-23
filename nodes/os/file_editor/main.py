"""MOSS node cell entry point.

Start:  moss nodes run nodes/os/file_editor
Debug:  python main.py
Port:   --port N, else MOSS_FILE_EDITOR_PORT, else an ephemeral port (0)

One process, two faces over one store: the channel (the ghost's control surface,
projected onto the network) and the web surface (the human's card stream,
verdicts and questions). The human's moves reach the ghost through
``matrix.send_signal_to_ghost``.

Durability is a mirror, not a log: every action that moves the text rewrites the
thread's draft under ``runtime/drafts``, so a node crash loses the history but
not the text. At startup the drafts directory is swept — work nobody claims
within the TTL is removed, the rest are offered for adoption in the notice.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_NODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_NODE_DIR / "src"))

from ghoshell_moss.core.blueprint.matrix import Matrix  # noqa: E402
from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer  # noqa: E402

from ghoshell_file_editor.channel import build_file_editor_channel  # noqa: E402
from ghoshell_file_editor.store import DocStore  # noqa: E402
from ghoshell_file_editor.surface import FileEditorSurface  # noqa: E402

_INDEX_HTML = _NODE_DIR / "index.html"

HOST = "127.0.0.1"
DEFAULT_PORT = 0
"""0 = bind an ephemeral port; the real port is reported back to the model as a
warm ``url`` notice fragment. Web-surface nodes never claim a fixed port unless
``--port`` / ``MOSS_FILE_EDITOR_PORT`` asks them to, so siblings never collide."""


def resolve_port() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--port", type=int, default=0)
    args, _ = parser.parse_known_args()
    if args.port:
        return args.port
    return int(os.getenv("MOSS_FILE_EDITOR_PORT", DEFAULT_PORT))


class _Gate:
    """The 'temporarily disabled' switch shared by channel and surface."""

    def __init__(self) -> None:
        self.enabled = True


async def main(matrix: Matrix) -> None:
    gate = _Gate()

    store = DocStore(
        drafts_dir=matrix.home / "runtime" / "drafts",
        root=matrix.project_home,
    )
    store.sweep()

    surface = FileEditorSurface(
        store,
        send_signal=matrix.send_signal_to_ghost,
        self_identity=matrix.this.address,
        on_toggle=lambda enabled: setattr(gate, "enabled", enabled),
        host=HOST,
        port=resolve_port(),
        html_path=_INDEX_HTML,
    )
    channel = build_file_editor_channel(
        store,
        surface=surface,
        signaler=matrix.send_signal_to_ghost,
        enabled=lambda: gate.enabled,
        surface_url=lambda: surface.url,
    )

    await surface.start()
    print(f"[file_editor] cards at {surface.url} — drafts {store.drafts_dir}", flush=True)
    # Announce this node's page on the mesh so any screen adopts it as a window.
    server = await WebViewServer.serve(
        matrix,
        WebViewDeclaration(
            url=surface.url,
            title="file editor",
            description="a shared copy of some text — every edit becomes a card you can watch",
            icon="editor",
        ),
    )
    _mirror_store_to_webview(store, server, surface.url)
    await matrix.provide_channel(channel)


def _mirror_store_to_webview(store: DocStore, server, url: str) -> None:
    """Mirror the store's doing onto the webview condition — no CTML involved.

    awaiting: an export is waiting for the human to accept → yellow tile with
    its label, a click lands on this node's page.  action: an action is still
    streaming (write/append) → the tile spins green.
    """
    action_tokens: dict[str, str] = {}

    def _sync() -> None:
        pending = store.pending_exports()
        if pending:
            _thread_id, action = pending[-1]
            what = action.label or action.kind
            server.set_awaiting(
                description=f"file editor export awaiting acceptance: {what}",
                url=url,
            )
        else:
            server.clear_awaiting()

        streaming = {
            f"{t.id}:{a.n}": a
            for t in store.threads()
            for a in t.actions
            if a.state == "streaming"
        }
        for key in [k for k in action_tokens if k not in streaming]:
            server.end_action(action_tokens.pop(key))
        for key, action in streaming.items():
            if key not in action_tokens:
                label = action.label or action.kind
                action_tokens[key] = server.begin_action(f"file editor: {label}")

    store.add_listener(_sync)
    _sync()


if __name__ == "__main__":
    Matrix.discover().run(main)
