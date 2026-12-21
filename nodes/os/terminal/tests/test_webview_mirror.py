"""The node mirrors its store's doing onto the webview condition.

No CTML: store state transitions push action / awaiting through the
WebViewServer so a screen can spin the tile or turn it yellow.
"""
import importlib.util
from pathlib import Path

from ghoshell_terminal.card import CardState, CardType
from ghoshell_terminal.store import CardStore


def _load_main():
    path = Path(__file__).resolve().parent.parent / "main.py"
    spec = importlib.util.spec_from_file_location("terminal_main", path)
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


def test_awaiting_card_marks_the_view_and_running_card_spins(tmp_path):
    store = CardStore(root=tmp_path, outputs_dir=tmp_path / "out")
    server = FakeServer()
    _load_main()._mirror_store_to_webview(store, server, "http://x/terminal")

    card = store.new_card(CardType.COMMAND, title="ls -la")
    store.set_state(card.id, CardState.AWAITING)
    assert server.awaiting == (
        f"terminal #{card.id} awaiting approval: ls -la", "http://x/terminal",
    )

    store.set_state(card.id, CardState.RUNNING)
    assert server.awaiting is None
    assert list(server.actions.values()) == ["terminal: ls -la"]

    store.set_state(card.id, CardState.DONE)
    assert server.actions == {}
