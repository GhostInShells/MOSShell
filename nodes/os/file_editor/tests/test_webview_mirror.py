"""The node mirrors its store's doing onto the webview condition.

No CTML: an awaiting export pushes the awaiting mark; a streaming action
turns the tile into a spinner through the WebViewServer.
"""
import importlib.util
from pathlib import Path

from ghoshell_file_editor.store import DocStore


def _load_main():
    path = Path(__file__).resolve().parent.parent / "main.py"
    spec = importlib.util.spec_from_file_location("file_editor_main", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeServer:
    def __init__(self):
        self.awaiting = None
        self.actions = {}
        self._n = 0

    def set_awaiting(self, description="", url=None):
        self.awaiting = (description, url)

    def clear_awaiting(self):
        self.awaiting = None

    def begin_action(self, label=None):
        self._n += 1
        token = f"t{self._n}"
        self.actions[token] = label
        return token

    def end_action(self, token):
        self.actions.pop(token, None)


def test_awaiting_export_marks_the_view_and_streaming_action_spins(tmp_path):
    store = DocStore(drafts_dir=tmp_path / "drafts", root=tmp_path)
    server = FakeServer()
    _load_main()._mirror_store_to_webview(store, server, "http://x/editor")
    store.open("t1", "doc")

    action = store.record("t1", "export", "write it", state="awaiting")
    assert server.awaiting == (
        "file editor export awaiting acceptance: write it", "http://x/editor",
    )
    store.finish_export("t1", action.n, "written")
    assert server.awaiting is None

    streamed = store.begin("t1", "write", "write body")
    assert list(server.actions.values()) == ["file editor: write body"]
    store.feed("t1", streamed.n, "hello")
    store.tail("t1", streamed.n)
    assert server.actions == {}
