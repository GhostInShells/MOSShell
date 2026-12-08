"""Machine-level credentials — one file, loaded once, kept out of child environments.

A credential is the person's, not the project's: the file lives in the home directory
(`~/.moss_env`), never inside a workspace that gets copied or committed. MOSS reads it at
environment discovery and puts the values into ``os.environ`` so every provider resolves
its ``$VAR`` references; when it builds the environment for a child cell it drops those
names again, and the child reads the same file for itself.

What this deliberately does **not** claim: secrecy. There is no sandbox, so a process the
model runs can open the file. The properties worth holding are the other three — the value
never enters the context, never enters a log or an environment dump, and lives in exactly
one place that can be revoked.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

__all__ = [
    "CREDENTIAL_FILE_NAME",
    "DEFAULT_CREDENTIAL_FILE",
    "credential_file",
    "credential_names",
    "fingerprint",
    "load_credentials",
    "read_credentials",
    "set_credential",
    "strip_credentials",
]

CREDENTIAL_FILE_NAME = ".moss_env"
"""A sibling of ``~/.moss``, not a child: discovery walks up to ``~/.moss`` for a workspace,
and a credential file inside that tree would be mistaken for ghost-home content."""

DEFAULT_CREDENTIAL_FILE = Path.home() / CREDENTIAL_FILE_NAME


def credential_file() -> Path:
    """The file this machine reads — ``$MOSS_CREDENTIAL_FILE`` overrides it for CI and containers."""
    override = os.environ.get("MOSS_CREDENTIAL_FILE", "").strip()
    return Path(override).expanduser() if override else DEFAULT_CREDENTIAL_FILE


def read_credentials(path: Path | None = None) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines; comments and blanks are ignored, the value keeps any further ``=``."""
    file = path or credential_file()
    try:
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    values: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if key:
            values[key] = value.strip()
    return values


def credential_names(path: Path | None = None) -> list[str]:
    """The names this machine declares — the list a child environment must not inherit."""
    return list(read_credentials(path))


def load_credentials(path: Path | None = None) -> list[str]:
    """Put the file's values into ``os.environ``, *without* overriding what the shell exported.

    Fill-only on purpose: an explicit ``export`` for one run outranks the file, so overriding
    a credential never requires editing it.
    """
    values = read_credentials(path)
    for key, value in values.items():
        if key not in os.environ:
            os.environ[key] = value
    return list(values)


def strip_credentials(env: dict[str, str], names: list[str] | None = None) -> dict[str, str]:
    """Remove the declared credential names from a copied environment, in place.

    The child does not lose the ability to call a model: it runs its own environment
    discovery and reads the same file. What it loses is the accidental inheritance.
    """
    for key in names if names is not None else credential_names():
        env.pop(key, None)
    return env


def set_credential(name: str, value: str, path: Path | None = None) -> Path:
    """Write or replace one entry, ``0600``. The value never goes through argv or a log."""
    key = name.strip()
    if not key or "=" in key or not key.replace("_", "").isalnum():
        raise ValueError(f"credential name must be an env-var style name: {name!r}")
    if not value:
        raise ValueError("credential value must not be empty")
    file = path or credential_file()
    values = read_credentials(file)
    values[key] = value
    file.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{k}={v}\n" for k, v in values.items())
    # Write through a private temp file so the secret is never world-readable, even briefly.
    temp = file.with_name(file.name + ".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, body.encode("utf-8"))
    finally:
        os.close(fd)
    os.replace(temp, file)
    os.chmod(file, 0o600)
    return file


def fingerprint(value: str) -> str:
    """A short digest for listings — enough to tell two keys apart, useless as a key."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
