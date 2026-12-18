"""Prompt registry contract tests — declared keys, key/path bijection, slots, seed-only seeding."""

from pathlib import Path

import pytest

from ghoshell_moss.ghosts.dolores.mindset.prompter import (
    PromptError,
    PromptManager,
    PromptSpec,
    SlotMismatchError,
    UnknownPromptError,
)


def _manager(tmp_path: Path, defaults: list[PromptSpec] | None = None) -> PromptManager:
    return PromptManager(
        tmp_path / "prompts",
        defaults=defaults or [
            PromptSpec(key="memento.note", slots={"coord": "predecessor coordinate", "prior": "prior notes"}),
            PromptSpec(key="memento.chat"),
        ],
    )


def test_key_maps_to_one_file_under_the_root(tmp_path: Path):
    manager = _manager(tmp_path)

    assert set(manager.spec("memento.note").slots) == {"coord", "prior"}
    # dotted key -> hyphenated file, one-to-one
    assert manager.path_of("memento.note") == tmp_path / "prompts" / "memento-note.md"


def test_seed_materializes_and_renders(tmp_path: Path):
    manager = _manager(tmp_path, defaults=[
        PromptSpec(
            key="memento.note",
            slots={"coord": "predecessor coordinate", "prior": "prior notes"},
            seed="coord={{coord}}\nprior={{prior}}",
        ),
    ])

    assert (tmp_path / "prompts" / "memento-note.md").is_file()
    assert manager.get("memento.note").content.startswith("coord=")
    assert manager.render("memento.note", coord="1-2", prior="...") == "coord=1-2\nprior=..."


def test_seed_only_writes_when_the_file_is_absent(tmp_path: Path):
    """Seeding is seed-only: an existing file is the ghost's own and edits survive."""
    first = _manager(tmp_path, defaults=[PromptSpec(key="memento.note", seed="first")])
    assert first.get("memento.note").content == "first"

    path = first.path_of("memento.note")
    path.write_text("edited by the ghost", encoding="utf-8")
    second = _manager(tmp_path, defaults=[PromptSpec(key="memento.note", seed="second")])
    assert second.get("memento.note").content == "edited by the ghost"

    path.unlink()
    third = _manager(tmp_path, defaults=[PromptSpec(key="memento.note", seed="third")])
    assert third.get("memento.note").content == "third"


def test_unknown_key_is_an_error(tmp_path: Path):
    manager = _manager(tmp_path)

    with pytest.raises(UnknownPromptError):
        manager.get("memento.missing")


def test_missing_file_and_slot_mismatch(tmp_path: Path):
    manager = _manager(tmp_path)
    with pytest.raises(PromptError):
        manager.get("memento.note")  # declared, but no seed and no file

    manager2 = _manager(tmp_path, defaults=[
        PromptSpec(key="memento.note", slots={"coord": "c", "prior": "p"}, seed="{{coord}}"),
    ])
    with pytest.raises(SlotMismatchError):
        manager2.render("memento.note", coord="1-2")  # `prior` is declared but missing

    manager2.path_of("memento.note").unlink()
    manager3 = _manager(tmp_path, defaults=[
        PromptSpec(key="memento.note", slots={"coord": "c", "prior": "p"}, seed="{{coord}} {{unknown}}"),
    ])
    with pytest.raises(SlotMismatchError):
        manager3.render("memento.note", coord="1-2", prior="p")


@pytest.mark.parametrize("key", ["bad-key", "bad/key", ""])
def test_invalid_key_is_rejected(tmp_path: Path, key: str):
    manager = _manager(tmp_path)

    with pytest.raises(ValueError):
        manager.path_of(key)


def test_provider_resolves_from_the_registered_ghost_home(tmp_path: Path):
    """The manager root comes from the registered ghost home, not the environment."""
    from ghoshell_container import Container

    from ghoshell_moss.core.blueprint.ghost import GhostHome
    from ghoshell_moss.ghosts.dolores.mindset.prompter import (
        DefaultPrompterKeys,
        PromptManagerProvider,
    )

    class _GhostHomeStub:
        def home(self) -> Path:
            return tmp_path

        def home_meta_dir(self) -> Path:
            return tmp_path / ".dolores"

    con = Container(name="prompt-manager-provider-test")
    con.register(PromptManagerProvider())
    con.set(GhostHome, _GhostHomeStub())

    manager = con.force_fetch(PromptManager)

    assert manager.spec("memento.note").key == "memento.note"
    assert "Record the span" in manager.get(DefaultPrompterKeys.MEMENTO_NOTE).content
    assert manager.root == tmp_path / ".dolores" / "prompts"
    assert (tmp_path / ".dolores" / "prompts" / "memento-note.md").is_file()
