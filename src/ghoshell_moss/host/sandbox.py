"""Host sandbox — wrap the MOSS host worker in an OS file-write boundary.

The boundary is the host's file-write boundary: writes are allowed under the project home
(which contains the workspace and the ghost home), the temp directories, and ``/dev/null``;
everything else is denied. Reads and network stay open. The confinement is inherited by every
descendant of the worker (nodes, dsh, shells), so a child cannot widen it by spawning.

Shape follows the ``subprocess-sandbox`` research: a thin argv wrapper over OS primitives —
macOS Seatbelt (``sandbox-exec -p <profile> -- <argv>``) and Linux bubblewrap (``bwrap ...``).
A platform without a usable runner raises :class:`SandboxUnavailable` (fail closed; the caller
can still opt out with ``--sandbox=off``).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

__all__ = [
    "SandboxUnavailable",
    "build_sandbox_argv",
    "default_writable_roots",
    "sandbox_available",
]

# A write grant for the unavoidable special files: /dev/null is opened for writing by every
# shell redirection.
_SBPL_SPECIAL_WRITES = ('/dev/null',)


class SandboxUnavailable(RuntimeError):
    """No usable OS confinement runner on this platform."""


def _sbpl_string(path: str) -> str:
    escaped = path.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _seatbelt_argv(argv: list[str], roots: list[Path]) -> list[str]:
    forms = ["(version 1)", "(allow default)", "(deny file-write*)"]
    forms.append(
        "(allow file-write* " + " ".join(
            f"(literal {_sbpl_string(p)})" for p in _SBPL_SPECIAL_WRITES
        ) + ")"
    )
    if roots:
        forms.append(
            "(allow file-write* " + " ".join(
                f"(subpath {_sbpl_string(str(root))})" for root in roots
            ) + ")"
        )
    return ["sandbox-exec", "-p", " ".join(forms), "--", *argv]


def _bwrap_argv(argv: list[str], roots: list[Path]) -> list[str]:
    args = [
        "bwrap",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--unshare-pid",
        "--proc", "/proc",
        "--die-with-parent",
        "--tmpfs", "/tmp",
    ]
    for root in roots:
        args.extend(["--bind", str(root), str(root)])
    args.append("--")
    args.extend(argv)
    return args


def sandbox_available(platform: str | None = None) -> bool:
    """Whether this platform has a confinement runner available on PATH."""
    platform = platform or sys.platform
    if platform == "darwin":
        return shutil.which("sandbox-exec") is not None
    if platform.startswith("linux"):
        return shutil.which("bwrap") is not None
    return False


def build_sandbox_argv(
        argv: list[str],
        writable_roots: list[Path],
        *,
        platform: str | None = None,
) -> list[str]:
    """Return the argv that runs ``argv`` under the host's file-write boundary."""
    platform = platform or sys.platform
    # Seatbelt matches resolved paths — canonicalize every root before emitting it.
    roots: list[Path] = []
    for raw in writable_roots:
        try:
            resolved = Path(raw).expanduser().resolve()
        except OSError:
            continue
        if resolved not in roots:
            roots.append(resolved)
    if platform == "darwin":
        if shutil.which("sandbox-exec") is None:
            raise SandboxUnavailable(
                "sandbox-exec (Seatbelt) not found — rerun with --sandbox=off to skip confinement",
            )
        return _seatbelt_argv(argv, roots)
    if platform.startswith("linux"):
        if shutil.which("bwrap") is None:
            raise SandboxUnavailable(
                "bwrap (bubblewrap) not found — rerun with --sandbox=off to skip confinement",
            )
        return _bwrap_argv(argv, roots)
    raise SandboxUnavailable(
        f"no sandbox runner for platform {platform!r} — rerun with --sandbox=off to skip confinement",
    )


def default_writable_roots(project_path: Path, workspace_path: Path, ghost_home: Path) -> list[Path]:
    """The boundary: project home (+ workspace/ghost home inside it), temp dirs."""
    candidates: list[Path] = [project_path, workspace_path, ghost_home]
    candidates.append(Path(tempfile.gettempdir()))
    candidates.append(Path("/tmp"))
    roots: list[Path] = []
    for raw in candidates:
        try:
            resolved = Path(raw).expanduser().resolve()
        except OSError:
            continue
        if resolved not in roots:
            roots.append(resolved)
    return roots
