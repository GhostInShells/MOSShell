"""Ghost agent blueprint — persistent intelligent agent with continuous memory and reflexivity."""

from pathlib import Path
from typing import AsyncIterable, Callable, Any, Literal, Protocol, runtime_checkable
from ghoshell_container import IoCContainer, Contracts, Provider
from typing_extensions import Self
from abc import ABC, abstractmethod
from ghoshell_moss.core.blueprint.mindflow import Mindflow, NucleusMeta, Thinking
from ghoshell_moss.core.blueprint.channel_builder import Channel, ChannelFactory
from ghoshell_moss.message import Message
from pydantic import BaseModel, Field

__all__ = ['Ghost', 'GhostMeta', 'GhostEvent', 'GhostHome', 'Logos', 'REBOOT_EXIT_CODE']

REBOOT_EXIT_CODE = 42
"""The host worker's exit code meaning "come back up" — the supervisor restarts it."""


@runtime_checkable
class GhostHome(Protocol):
    """A ghost with a filesystem home.

    Structural, not an ABC: a ghost without a home is still a valid ghost. Components that
    persist meta assets (configs, prompts) resolve this protocol from the IoC instead of
    discovering the environment, so the path travels with the instance, not with the process.
    """

    def home(self) -> Path:
        """The ghost home — this instance's persistent directory."""
        ...

    def home_meta_dir(self) -> Path:
        """The mechanism directory under the home (configs, prompts, ...)."""
        ...


class GhostMeta(ABC):
    """
    Ghost 的 Bootstrapper — 文件即配置，自解释可注册单元.

    放在约定目录下，通过 manifests 机制被系统自动发现。
    携带元信息（name, nuclei, contracts）让系统在实例化前就能理解其协议。
    通过 factory(container) 产出 Ghost 运行时实例。
    """

    @abstractmethod
    def name(self) -> str:
        """
        Ghost 的名称, 用于被其它场景读取.
        """
        pass

    @abstractmethod
    def nuclei_metas(self) -> list[NucleusMeta]:
        """
        返回可以自解释, 但依赖运行时的 Nucleus Meta
        """
        pass

    @classmethod
    def version(cls) -> str:
        """
        返回 Ghost 版本号.
        """
        return ''

    @classmethod
    def prototype(cls) -> str:
        """
        返回 Ghost 型号.
        """
        prototype_name = cls.__name__
        if prototype_name.endswith('Meta'):
            prototype_name = prototype_name[:-4]
        return prototype_name

    @property
    def identifier(self) -> str:
        """约定的 RESTFul 风格 locator. """
        if version := self.version():
            return f"prototypes/{self.prototype()}-{version}/ghosts/{self.name()}"
        else:
            return f"prototypes/{self.prototype()}/ghosts/{self.name()}"

    @abstractmethod
    def description(self) -> str:
        """
        Ghost 的描述.
        """
        pass

    def contracts(self) -> Contracts:
        """
        定义 Ghost 的各种依赖.
        方便在架构运行时理解它是否可以集成.
        通常用于启动时检查.
        """
        return Contracts([

        ])

    def providers(self) -> list[Provider]:
        """
        ghost 可以提供自身所需的依赖, 在启动前完成注册.
        如果环境中有注册 container.bound(contract) is True, 则优先用 moss 环境里的注册.
        """
        return []

    @abstractmethod
    def factory(self, container: IoCContainer) -> "Ghost":
        """
        通过环境提供的 IoC 容器, 完成 Ghost 运行时的初始化.
        它许多能力需要通过 Runtime 提供 (实际上依赖了 Moss 运行时环境提供的 session/conversation store 等各种依赖.
        """
        pass

Logos = str

class GhostEvent(BaseModel):
    """An out-of-band event on the logos stream, interleaved with ``Logos`` (``str``) deltas.

    ``event`` is a namespaced type name (e.g. ``dsh/tool/call``) so consumers can dispatch by name
    without colliding across ghosts. ``payload`` is transport-opaque — the producer decides its
    shape and the consumer (typically a debug surface) renders it. The runtime routes ``str`` to the
    logos broadcast and ``GhostEvent`` to the structured ``'ghost-event'`` output; see ``Ghost.think``.
    """

    event: str = Field(description="namespaced event type name")
    content: str = Field(
        default="",
        description="one-line human-readable summary of this event — the only field a "
                    "surface needs if all it does is say what is happening",
    )
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="transport-opaque, JSON-serializable event payload; empty when the "
                    "event carries nothing but its own name and summary",
    )


class Ghost(ABC):
    """
    Ghost 的运行时实例，由 GhostMeta.factory(container) 产出.

    它是一个自解释的 Adapter — 大部分方法是 hook（有默认返回值），
    不是 abstractmethod。hook 存在本身 = code as prompt：
    让模型知道"这个能力在框架中可被扩展"。

    必须实现的 abstractmethod 只有少数几个：
    think(), system_prompt(), __aenter__, __aexit__.

    两个拓扑接口 —— ``instruction()`` 与 ``memories()`` —— 是可化身、可重入的边界：
    任何新的 session / 躯体只靠它们就能重建这个 ghost 的上下文，不去够实现内部的副本。
    """

    @property
    @abstractmethod
    def meta(self) -> GhostMeta:
        """
        仍然持有自身的 Meta 信息.
        """
        pass

    @abstractmethod
    def system_prompt(self) -> str:
        """
        描述 Ghost 的指令.

        可以理解为其它 Agent 项目里的 SystemPrompt, Instruction, Soul.md 等等.
        这里倾向于通过三种信息构成:
        - existence: ghost 的存在主义描述.
        - purpose: ghost 的目标. 基于 existence 派生.
        - alignment: ghost 的行为, 风格等对齐状态.
        """
        pass

    def instruction(self) -> str:
        """The ghost's instruction — the canonical topological interface.

        ``system_prompt`` is the historical name; ``instruction`` is what a re-entrant
        session or another body asks for when it needs "who is this ghost" without
        reaching into the implementation. Defaults to ``system_prompt``; a ghost that
        assembles its prompt differently may override it.
        """
        return self.system_prompt()

    def memories(self) -> list[Message]:
        """
        Ghost 的动态记忆.

        The other half of the topological pair: a re-entrant session or another body
        builds its context from ``instruction()`` + ``memories()`` alone. Returns the
        ``<memory>`` container (or loose messages) — never a private closure.
        """
        return []

    def channel(self) -> Channel | ChannelFactory | None:
        """
        Ghost 反身性控制的 Channel
        如果提供出来, 会以 'ghost' 为 channel 名注册到 Shell 中.
        从而能够让这个 ghost 去控制它. Ghost 的启动时间在 Shell 之前.
        """
        return None

    def mindflow(self) -> Mindflow | None:
        """
        Ghost 定义自身的 Mindflow. 如果返回 None 的话, 会使用 MOSS 架构提供的默认 mindflow 实现.
        Mindflow 不要自己去启动, 交给 MOSS 架构启动.
        """
        return None

    @abstractmethod
    def think(self, thinking: Thinking) -> AsyncIterable[Logos | GhostEvent]:
        """Drive one articulate cycle from the given ``thinking`` and stream its output.

        Yields two kinds of items, interleaved: ``Logos`` (``str``) deltas — the ghost's
        spoken/acted text, streamed to the logos broadcast — and ``GhostEvent`` out-of-band
        events, routed to the structured ``'ghost-event'`` output.
        """
        pass

    @abstractmethod
    async def __aenter__(self) -> Self:
        """
        定义自身的生命周期.
        可能不需要, 也可以通过这个生命周期做一些特殊的管理.
        """
        pass

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """结束自身生命周期."""
        pass

    # ── lifecycle hooks ──────────────────────────────

    async def startup(self) -> None:
        """Lifecycle hook (born) — called by GhostRuntime after wiring is complete.

        Fired after ``ghost.__aenter__`` and mindflow wiring (nuclei running, signal routing
        registered, main loops started). The ghost may here self-activate — e.g. read a mode
        startup document and emit a self-wake signal. Default no-op; overridden by ghosts
        that boot with an initial action.
        """
        return None

    def shutdown_exit_code(self) -> int:
        """Exit code the host process uses after a graceful close (0 = normal).

        Override to return ``REBOOT_EXIT_CODE`` when `ghost.shutdown(reboot=True)` was
        asked: the supervisor restarts the worker instead of leaving it dead.
        """
        return 0

    # ── observability surface ──────────────────────────────
    #
    # Three verbs, three directions — one purpose: let debuggers see what the ghost sees.
    #
    #   on_*      — register a callback. The ghost emits something; external code
    #               registers to be notified (ghost is the source, pushes out).
    #               e.g. on_error(cb): runtime registers to learn about internal failure.
    #   handle_*  — notification hook. GhostRuntime calls it to tell the ghost
    #               something happened (ghost is the sink). Default no-op; ghost
    #               authors override to record internal state.
    #               e.g. handle_thinking_exit(thinking, error).
    #   inspect_* — state query. Pulled by REPL / scripts / GhostRuntime itself.
    #               Ghost authors override to expose internals.
    #
    # These are NOT lifecycle hooks. Lifecycle hooks (born / wake / sleep / die)
    # will carry semantic weight for ghost state transitions. Observability
    # verbs are purely diagnostic — removing them changes no behavior.
    #
    # Naming is deliberately constrained to these three prefixes. Before adding a
    # new surface, ask: is it a callback registration (on_*), a notification hook
    # (handle_*), or a state query (inspect_*)? If neither, it does not belong here.

    def handle_thinking_exit(
            self,
            thinking: Thinking,
            error: BaseException | None,
    ) -> None:
        """Called after think() completes, success or failure.

        error is non-None if thinking raised. Together with the ``thinking`` context, this is
        enough to replay the cycle for deterministic reproduction.
        """
        ...

    def on_error(self, callback: Callable[[Exception], None]) -> None:
        """Register an error callback — the ghost fires it when it detects an internal error.

        Prevents silent failure: internal faults (dsh process exit, RPC failure, ...)
        are otherwise only visible in logs. The runtime registers here to surface them
        as error output.

        :param callback: invoked with the detected Exception.
        """
        ...

    def inspect_state(self) -> dict:
        """Ghost internal runtime state snapshot.

        No fixed schema — each ghost prototype decides what to expose.
        Suitable for counters, mode flags, cache sizes, anything that lives
        inside the ghost instance and helps diagnose misbehavior.
        """
        return {}

    def inspect_context(self) -> dict:
        """Last articulate context window snapshot.

        Returns the messages actually sent to the model in the most recent
        think() call, as a serializable dict. Lets the debugger see
        exactly what the model saw in a given cycle.

        Recommended structure (but not enforced):
            {
                "system": str,          # system prompt assembled for that cycle
                "messages": [...]       # conversation history / percepts as dicts
            }

        Default returns {}. Ghost authors override this by capturing and storing the context
        before the model call (see ``handle_thinking_exit``).
        """
        return {}

    def inspect_controller(self) -> object | None:
        """Return a controller object to expose in the TUI REPL, or None.

        When non-None, GhostRuntime will register this object under the key
        "ghost" in the REPLRegistrar tool_objects dict. Every public method
        becomes a /ghost.<method>() command in the TUI.

        Ghost authors should narrow the return type in their subclass:

            def inspect_controller(self) -> "MyGhostController | None":
                return self._controller

        This makes the subclass fully introspectable without inheriting any
        fixed controller interface from the ABC.

        Not called in non-TUI contexts (scripts, tests). Returning a controller
        has no side effects outside the TUI session.
        """
        return None
