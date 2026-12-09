"""The Dolores Agent Class — the open-box base for code-defined agents.

A ghost-home agent is one class: the class's module docstring is the agent's prompt, its
``agent_*`` methods are the ops a caller may invoke, and everything else is ordinary Python.
The runtime (driver, session, prompt layers) stays behind this class — a subclass imports
nothing from the mechanism.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from ghoshell_moss.agents.blueprint.agentic_class import (
    AgentConfig,
    AgentCtx,
    AgentRecursionError,
    agent_method,
    in_agent_execution,
)
from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.ghosts.dolores.agent.driver import DoloresAgentClassDriver

__all__ = ["DoloresAgentClass"]

_OP_PREFIX = "agent_"
_EFFORTS = ("off", "low", "high", "max")


def _project_home() -> Path:
    """The project home the agent's workspace may not escape."""
    return Path(Environment.discover(bootstrap=True).project_path).resolve()


def _config_of(cls: type) -> AgentConfig:
    workspace = getattr(cls, "workspace", None)
    return AgentConfig(
        effort=str(getattr(cls, "effort", "low") or "low"),
        workspace=str(workspace) if workspace is not None else None,
        readonly=bool(getattr(cls, "readonly", True)),
        preset=str(getattr(cls, "preset", "") or ""),
        model=str(getattr(cls, "model", "") or ""),
        session_id=str(getattr(cls, "session_id", "") or ""),
        timeout=float(getattr(cls, "timeout", 600.0)),
        max_attempts=int(getattr(cls, "max_attempts", 10)),
        archive_after_close=bool(getattr(cls, "archive_after_close", True)),
    )


def _validate_effort(cls: type) -> None:
    effort = getattr(cls, "effort", "low")
    if effort not in _EFFORTS:
        raise ValueError(
            f"{cls.__name__}.effort must be one of {_EFFORTS}, got {effort!r}"
        )


def _validate_workspace(cls: type) -> None:
    """A class-level workspace is checked here; an instance-level one at the first call."""
    workspace = getattr(cls, "workspace", None)
    if workspace is None:
        return
    if not isinstance(workspace, (str, Path)):
        raise TypeError(
            f"{cls.__name__}.workspace must be a str or Path, got {type(workspace).__name__}"
        )
    home = _project_home()
    path = Path(workspace).expanduser()
    if not path.is_absolute():
        path = home / path
    path = path.resolve()
    if not path.is_relative_to(home):
        raise ValueError(
            f"{cls.__name__}.workspace {path} is outside the project home {home}"
        )


def _wrap_ops(cls: type) -> None:
    for name, value in list(vars(cls).items()):
        if not name.startswith(_OP_PREFIX):
            continue
        if not inspect.isfunction(value) or not inspect.iscoroutinefunction(value):
            raise TypeError(
                f"{cls.__name__}.{name}: an agent op must be a plain `async def` "
                f"named `{_OP_PREFIX}*`"
            )
        setattr(cls, name, agent_method(value))


class DoloresAgentClass(CAP):
    """Define one agent as a class: its ``agent_*`` methods are its ops.

    Subclass contract:

    - ``async def agent_<name>(...)`` is an op; every other method is ordinary Python and
      the agent can still call it from generated code.
    - The defining module's docstring is the agent's prompt; class and method docstrings are
      the caller's API.
    - ``__context__()`` supplies static context, rendered once per session; ``__notice__()``
      supplies what changed, rendered before every call. Both are optional; empty text is
      not rendered.
    - ``workspace`` / ``readonly`` / ``effort`` / ``preset`` / ``model`` / ``session_id`` /
      ``timeout`` / ``max_attempts`` / ``archive_after_close`` are class-level defaults;
      ``reflect_source`` / ``reflect_interface`` are reflection hints. Only ``workspace`` and
      ``readonly`` may be overridden per instance; the workspace must stay inside the project
      home.
    - An instance cannot be constructed inside an agent call (``__run__`` / ``__debug__``);
      build agents outside and hold them. Calling ops on existing instances is fine.
    - Do not override ``__new__``: it binds the runtime to the instance.
    """

    workspace: str | Path | None = None
    readonly: bool = True
    effort: str = "low"
    preset: str = ""
    model: str = ""
    session_id: str = ""
    timeout: float = 600.0
    max_attempts: int = 10
    archive_after_close: bool = True
    reflect_source: list[Any] = []
    reflect_interface: list[Any] = []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _validate_effort(cls)
        _validate_workspace(cls)
        _wrap_ops(cls)

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if in_agent_execution():
            raise AgentRecursionError(
                f"{cls.__name__} cannot be constructed inside an agent call: "
                "build agents outside __run__/__debug__, or hold an instance"
            )
        instance = object.__new__(cls)
        ctx: AgentCtx = AgentCtx(_config_of(cls), driver_type=DoloresAgentClassDriver)
        ctx.modulename = cls.__module__
        ctx.class_name = cls.__name__
        ctx.class_doc = inspect.getdoc(cls) or ""
        ctx.file = inspect.getsourcefile(cls)
        ctx.reflect_source = list(getattr(cls, "reflect_source", []) or [])
        ctx.reflect_interface = list(getattr(cls, "reflect_interface", []) or [])
        ctx.bind(instance)
        return instance
