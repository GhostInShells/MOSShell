"""The machine credential file — stored once, loaded once, never inherited."""

import os
import stat

from ghoshell_moss.core.blueprint.credentials import (
    fingerprint,
    load_credentials,
    read_credentials,
    set_credential,
    strip_credentials,
)


def test_set_and_read_round_trip(tmp_path):
    path = tmp_path / "creds"

    set_credential("DEMO_TOKEN", "s3cret", path)

    assert read_credentials(path) == {"DEMO_TOKEN": "s3cret"}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_set_replaces_one_entry_and_keeps_the_others(tmp_path):
    path = tmp_path / "creds"
    set_credential("A", "1", path)
    set_credential("B", "2", path)
    set_credential("A", "9", path)

    assert read_credentials(path) == {"A": "9", "B": "2"}


def test_a_value_may_contain_equals(tmp_path):
    path = tmp_path / "creds"
    set_credential("TOKEN", "a=b=c", path)

    assert read_credentials(path)["TOKEN"] == "a=b=c"


def test_comments_and_blanks_are_ignored(tmp_path):
    path = tmp_path / "creds"
    path.write_text("# a comment\n\nTOKEN=1\n", encoding="utf-8")

    assert read_credentials(path) == {"TOKEN": "1"}


def test_load_fills_only_what_the_shell_did_not_export(tmp_path, monkeypatch):
    path = tmp_path / "creds"
    set_credential("FROM_FILE", "file", path)
    set_credential("FROM_SHELL", "file", path)
    monkeypatch.setenv("FROM_SHELL", "shell")
    monkeypatch.delenv("FROM_FILE", raising=False)

    load_credentials(path)

    assert os.environ["FROM_FILE"] == "file"
    assert os.environ["FROM_SHELL"] == "shell"  # an explicit export outranks the file
    monkeypatch.delenv("FROM_FILE")


def test_the_child_environment_drops_what_the_file_declares(tmp_path):
    path = tmp_path / "creds"
    set_credential("SECRET", "value", path)
    env = {"SECRET": "value", "PATH": "/bin"}

    strip_credentials(env, list(read_credentials(path)))

    assert env == {"PATH": "/bin"}


def test_a_name_must_look_like_an_env_var(tmp_path):
    for bad in ("", "with space", "A=B", "semi;colon"):
        try:
            set_credential(bad, "v", tmp_path / "creds")
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} must be refused")


def test_the_fingerprint_is_short_and_stable():
    assert fingerprint("abc") == fingerprint("abc")
    assert len(fingerprint("abc")) == 8
    assert "abc" not in fingerprint("abc")


def test_environment_loads_the_file_and_hides_it_from_child_env(tmp_path, monkeypatch):
    """The closed loop: set → the process can read it → a child's env does not carry it."""
    from ghoshell_moss.core.blueprint.environment import Environment

    path = tmp_path / "creds"
    set_credential("DEMO_CHILD_SECRET", "v", path)
    monkeypatch.setenv("MOSS_CREDENTIAL_FILE", str(path))
    monkeypatch.delenv("DEMO_CHILD_SECRET", raising=False)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    env = Environment(workspace=workspace, project=tmp_path, ghost="creds-test")
    try:
        assert os.environ["DEMO_CHILD_SECRET"] == "v"  # discovery put it in this process
        assert "DEMO_CHILD_SECRET" not in env.dump_cell_env()
    finally:
        monkeypatch.delenv("DEMO_CHILD_SECRET")
