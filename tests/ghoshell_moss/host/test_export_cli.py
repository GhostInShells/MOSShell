"""The host exports the CLI into its children's environment; a node does not."""

from __future__ import annotations

from types import SimpleNamespace

from ghoshell_moss.host.impl import Host


class _Project:
    def __init__(self) -> None:
        self.calls = 0

    def bootstrap_cli(self) -> str:
        self.calls += 1
        return "/tmp/.moss/bin"


def test_a_host_cell_exports_the_cli() -> None:
    host = SimpleNamespace(_project=_Project())

    Host.export_cli(host, SimpleNamespace(is_host=True))

    assert host._project.calls == 1


def test_a_node_cell_does_not_export() -> None:
    host = SimpleNamespace(_project=_Project())

    Host.export_cli(host, SimpleNamespace(is_host=False))

    assert host._project.calls == 0
