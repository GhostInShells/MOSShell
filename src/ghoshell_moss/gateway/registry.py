"""Workspace-local gateway discovery.

One gateway per workspace, published at ``<workspace>/runtime/cache/gateway.yml``
(``.moss/runtime/cache/gateway.yml``): ``{host, port, url, pid, project_id}``.
The file is written when the HTTP server is listening and removed on exit; a
stale file (dead pid) is ignored on read and cleaned on the next serve.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

__all__ = ['GatewayRegistry', 'GATEWAY_RELATIVE_PATH']

GATEWAY_RELATIVE_PATH = Path('runtime') / 'cache' / 'gateway.yml'


class GatewayRegistry:
    """Read / write the per-workspace gateway entry."""

    def __init__(self, workspace: Path):
        self._workspace = Path(workspace)
        self._path = self._workspace / GATEWAY_RELATIVE_PATH

    @property
    def path(self) -> Path:
        return self._path

    def read(self) -> dict[str, Any] | None:
        """Read the entry; ``None`` when absent, unreadable, or its pid is dead."""
        try:
            entry = yaml.safe_load(self._path.read_text(encoding='utf-8'))
        except (FileNotFoundError, OSError, yaml.YAMLError):
            return None
        if not isinstance(entry, dict):
            return None
        if not self.is_alive(entry.get('pid')):
            return None
        return entry

    def write(self, entry: dict[str, Any]) -> Path:
        """Atomically write the entry (temp file + replace)."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self._path.parent), prefix='.gateway.', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as file:
                yaml.safe_dump(entry, file, allow_unicode=True)
            os.replace(tmp, self._path)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        return self._path

    def remove(self, *, pid: int | None = None) -> None:
        """Remove the entry (only when it belongs to ``pid``, when given)."""
        if pid is not None:
            try:
                entry = yaml.safe_load(self._path.read_text(encoding='utf-8'))
            except (FileNotFoundError, OSError, yaml.YAMLError):
                entry = None
            if isinstance(entry, dict) and entry.get('pid') not in (None, pid):
                return
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass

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
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
