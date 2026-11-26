"""Discovery tests — a kind is a file, and the file is the source of truth.

Pins the three promises the shape rests on: a broken file cannot take the scan down, an
unchanged file is not recompiled (hot reload is explicit, not accidental), and a duplicate
kind is a visible error rather than a scan-order dependency. The root builder is tested at
the end: enabled decides existence, autostart decides sustain vs. virtual.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from ghoshell_container import Container

from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.core.blueprint.ghost import GhostHome
from ghoshell_moss.ghosts.dolores.configs import DoloresConfigStore
from ghoshell_moss.ghosts.dolores.emanation.discovery import (
    EmanationDiscovery,
    load_config,
)
from ghoshell_moss.ghosts.dolores.emanation.module import build_emanation_channel

_KIND_SOURCE = '''
from ghoshell_moss.ghosts.dolores.emanation.module import EmanationMeta


class {cls}(EmanationMeta):
    """{doc}"""

    def factory(self, container):
        from ghoshell_moss.core.blueprint.states_channel import new_prime_channel

        return new_prime_channel(name=self.kind(), description=self.default_description())


{name} = {cls}()
'''

_TWO_KINDS = '''
"""Two declarations in one file — legal, and each is discovered on its own."""

from ghoshell_moss.ghosts.dolores.emanation.module import EmanationMeta


class ProbeEmanation(EmanationMeta):
    """A probe."""

    def factory(self, container):
        from ghoshell_moss.core.blueprint.states_channel import new_prime_channel

        return new_prime_channel(name=self.kind(), description=self.default_description())


class ReviewEmanation(EmanationMeta):
    """A reviewer."""

    def factory(self, container):
        from ghoshell_moss.core.blueprint.states_channel import new_prime_channel

        return new_prime_channel(name=self.kind(), description=self.default_description())


probe = ProbeEmanation()
review = ReviewEmanation()
'''


def _write_kind(root: Path, filename: str, cls: str = "ProbeEmanation",
                name: str = "probe", doc: str = "A probe.") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / filename
    path.write_text(_KIND_SOURCE.format(cls=cls, name=name, doc=doc))
    return path


def test_directory_scan_finds_every_declaration(tmp_path: Path):
    _write_kind(tmp_path, "one.py", "ProbeEmanation", "probe")
    _write_kind(tmp_path, "two.py", "ReviewEmanation", "review")

    entries = EmanationDiscovery(roots=[tmp_path]).discover()

    assert {entry.kind for entry in entries} == {"probe", "review"}
    assert all(not entry.is_error for entry in entries)
    assert all(entry.found_at.parent == tmp_path for entry in entries)


def test_one_file_may_declare_two_kinds(tmp_path: Path):
    (tmp_path / "pair.py").write_text(_TWO_KINDS)

    entries = EmanationDiscovery(roots=[tmp_path]).discover()

    assert {entry.kind for entry in entries} == {"probe", "review"}


def test_broken_file_does_not_stop_the_scan(tmp_path: Path):
    (tmp_path / "broken.py").write_text("raise RuntimeError('boom')\n")
    _write_kind(tmp_path, "good.py", "ProbeEmanation", "probe")

    entries = EmanationDiscovery(roots=[tmp_path]).discover()

    kinds = {entry.kind for entry in entries if not entry.is_error}
    assert kinds == {"probe"}
    errors = [entry for entry in entries if entry.is_error]
    assert len(errors) == 1
    assert errors[0].found_at.name == "broken.py"


def test_unchanged_file_is_not_recompiled(tmp_path: Path):
    _write_kind(tmp_path, "one.py")
    discovery = EmanationDiscovery(roots=[tmp_path])

    first = discovery.discover()[0]
    second = discovery.discover()[0]

    assert first.meta is second.meta


def test_changed_file_is_recompiled(tmp_path: Path):
    path = _write_kind(tmp_path, "one.py", "ProbeEmanation", "probe")
    discovery = EmanationDiscovery(roots=[tmp_path])
    first = discovery.discover()[0]
    assert first.kind == "probe"

    path.write_text(_KIND_SOURCE.format(
        cls="ReviewEmanation", name="review", doc="A reviewer with a longer docstring.",
    ))
    second = discovery.discover()[0]

    assert second.kind == "review"
    assert second.meta is not first.meta


def test_duplicate_kind_is_an_error_not_a_scan_order_choice(tmp_path: Path):
    _write_kind(tmp_path, "one.py", "ProbeEmanation", "probe")
    _write_kind(tmp_path, "another.py", "ProbeEmanation", "probe")

    entries = EmanationDiscovery(roots=[tmp_path]).discover()

    kinds = [entry.kind for entry in entries if not entry.is_error]
    errors = [entry for entry in entries if entry.is_error]
    assert kinds == ["probe"]
    assert len(errors) == 1
    assert "duplicate" in str(errors[0].error)


def test_file_without_a_declaration_is_legal(tmp_path: Path):
    (tmp_path / "helper.py").write_text("VALUE = 1\n")

    assert EmanationDiscovery(roots=[tmp_path]).discover() == []


def test_load_config_falls_back_when_the_store_rejects_the_file(tmp_path: Path):
    _write_kind(tmp_path, "one.py")
    meta = EmanationDiscovery(roots=[tmp_path]).discover()[0].meta

    class _BrokenStore:
        def get_or_create(self, conf):
            raise ValueError("old schema")

    loaded = load_config(meta, _BrokenStore())  # type: ignore[arg-type]

    # The declaration is the fallback: a stale file must not stop the boot, and must not be
    # overwritten either (the store raised before any write).
    assert loaded is meta


# ── root assembly ──────────────────────────────────────────────────


class _FakeHome:
    def __init__(self, path: Path) -> None:
        self._path = path

    def home(self) -> Path:
        return self._path

    def home_meta_dir(self) -> Path:
        return self._path / ".dolores"


def _build(tmp_path: Path, *, enabled: bool, autostart: bool):
    kinds = tmp_path / "python/src/DOLORES/emanations"
    _write_kind(kinds, "probe.py")
    store = DoloresConfigStore(
        LocalStorage(tmp_path / ".dolores/configs"), mode_name="", materialize=True,
    )
    config_path = Path(store.get_config_path("emanation_probe"))
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump({"enabled": enabled, "autostart": autostart}))

    container = Container()
    container.set(GhostHome, _FakeHome(tmp_path))
    container.set(DoloresConfigStore, store)
    return build_emanation_channel(container, package="")


def test_disabled_kind_does_not_create_the_root(tmp_path: Path):
    assert _build(tmp_path, enabled=False, autostart=True) is None


def test_autostart_kind_is_a_sustain_child(tmp_path: Path):
    root = _build(tmp_path, enabled=True, autostart=True)

    assert root is not None
    assert "probe" in root.children()
    assert root.virtual_children() == {}


def test_non_autostart_kind_is_a_virtual_child(tmp_path: Path):
    root = _build(tmp_path, enabled=True, autostart=False)

    assert root is not None
    assert "probe" not in root.children()
    assert "probe" in root.virtual_children()
