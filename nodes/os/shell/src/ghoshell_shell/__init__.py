"""os/shell node — persistent PTY sessions as a webview node."""

from .channel import build_shell_channel
from .core import ShellCore
from .surface import ShellSurface

__all__ = ["ShellCore", "ShellSurface", "build_shell_channel"]
