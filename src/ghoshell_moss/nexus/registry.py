"""The local nexus registry — name -> {url, pid, scope} in the workspace runtime cache.

One file per live nexus, at ``<workspace>/runtime/cache/nexus/<name>.json``. The file is
written by ``moss nexus serve`` after its HTTP server is listening and removed when the
process exits; a stale file (dead pid) is ignored on read and cleaned on the next serve.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

__all__ = ["NexusRegistry", "REGISTRY_RELATIVE_DIR"]

REGISTRY_RELATIVE_DIR = Path("runtime") / "cache" / "nexus"


class NexusRegistry:
    """The workspace-local name registry for running nexuses."""

    def __init__(self, workspace: Path):
        self._dir = Path(workspace) / REGISTRY_RELATIVE_DIR

    @property
    def directory(self) -> Path:
        return self._dir

    def entry_path(self, name: str) -> Path:
        return self._dir / f"{name}.json"

    def write(self, name: str, entry: dict[str, Any]) -> Path:
        """Atomically write the entry for ``name`` (temp file + replace)."""
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self.entry_path(name)
        fd, tmp = tempfile.mkstemp(dir=str(self._dir), prefix=f".{name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(entry, file, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        return path

    def read(self, name: str) -> dict[str, Any] | None:
        """Read the entry for ``name``; None when absent or unreadable."""
        path = self.entry_path(name)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None

    def remove(self, name: str) -> None:
        try:
            self.entry_path(name).unlink()
        except FileNotFoundError:
            pass

    def list(self) -> dict[str, dict[str, Any]]:
        """Every readable entry, keyed by name."""
        entries: dict[str, dict[str, Any]] = {}
        if not self._dir.is_dir():
            return entries
        for path in sorted(self._dir.glob("*.json")):
            try:
                entries[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
        return entries

    @staticmethod
    def is_alive(pid: Any) -> bool:
        """Whether ``pid`` names a live process (os.kill(pid, 0) probe)."""
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return False
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def live_entries(self) -> dict[str, dict[str, Any]]:
        """Entries whose pid is still alive."""
        return {
            name: entry for name, entry in self.list().items()
            if self.is_alive(entry.get("pid"))
        }
