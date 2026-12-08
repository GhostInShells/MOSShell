"""WhenMindflowIdle — the hook a ghost installs to act while nothing else is happening.

This module carries MOSS's position on capability and safety, because it is the surface that
hands the ghost's own runtime back to it.

MOSS is built for people who are not programmers. A runtime constraint such people cannot
audit protects nobody: it does not stop a model that means to work around it, and it makes
the human believe a boundary exists where none does. So the choice here is **no harness**.
The real boundaries are ``home/user`` on disk and the hardware itself; anything a process
could do, an idle hook may do too. Review of dangerous action belongs to the *system bypass*
— an auditor watching LLM requests and matrix traffic from outside — not to a check this
process runs on itself, which it could always skip.

Write one as a class in the ghost's code space::

    from ghoshell_moss.ghosts.dolores.mindset.idle import WhenMindflowIdle

    class CheckJournal(WhenMindflowIdle):
        async def idle(self, ioc):
            ...

Install it from the ghost channel::

    <ghost:on_idle>cap:DOLORES.hooks.check_journal:CheckJournal(window="week")</ghost:on_idle>

A reminder needs no class at all::

    <ghost:on_idle>!30s look at the journal</ghost:on_idle>

An empty body clears the installed hook, and a replacement that fails leaves none — the
intent to replace was expressed. ``idle()`` runs once per mindflow idle window: the
window closes when a real signal arrives and the run is cancelled with it, so the hook
never competes with attention. It returns a ``Signal`` to deliver, or ``None`` to stay
silent; signal names and their tiers are listed by ``moss manifests signals``.
"""

from __future__ import annotations

import ast
import asyncio
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ghoshell_moss.code_as_prompt import CAP

if TYPE_CHECKING:
    from ghoshell_container import IoCContainer

    from ghoshell_moss.core.blueprint.mindflow import Signal
    from ghoshell_moss.ghosts.dolores._ego import EgoState
    from ghoshell_moss.ghosts.dolores.context import DoloresContext

__all__ = ["WhenMindflowIdle", "parse_idle_spec"]


class WhenMindflowIdle(CAP, ABC):
    """One hook, run once each time the mindflow goes idle.

    ``__init__`` is the subclass's own: `on_idle` passes its ``kwargs`` straight through as
    keyword arguments. Every value has to be expressible as a literal — a string, number,
    bool, None, list or dict — because the installation call is written by hand in CTML;
    nothing richer can cross that boundary. A hook that needs to remember something between
    windows keeps it on the instance; a module global survives a reload and lies.
    """

    @abstractmethod
    async def idle(self, ioc: "IoCContainer") -> "tuple[WhenMindflowIdle | None, Signal | None]":
        """Run one idle window: return ``(next_hook, signal)``.

        ``next_hook`` is the operator for the **next** window — return ``self`` to stay,
        another hook to transition, or ``None`` to clear the slot. A transition is the hook's
        own move, not an install: it does not ask ``dispose()``. The signal is delivered after
        the transition is recorded, so the next window already runs the new operator.

        ``ioc`` is the live runtime: any contract bound there is reachable, and a hook that
        needs something new asks the container rather than having its signature grow. Raising
        reports a broken hook — the installer removes it and turns the exception into a
        ``notify`` signal, so the ghost learns why it stopped.
        """
        ...

    def description(self) -> str:
        """One line that rides the `when_idle` notice beside this hook's class name.

        Empty means the class name says enough. Return whatever tells two installations of
        the same class apart — the interval, the text, the target.
        """
        return ""

    def dispose(self) -> bool:
        """Whether this hook may be removed — asked before a replacement or a clear.

        True (the default) lets the installer drop it, which is right for a hook that holds
        nothing worth protecting. Answer False while work must not be cut mid-way: the
        installer then keeps this hook and reports the refusal instead of removing it.
        """
        return True

    # ── the two addresses worth not spelling out ─────────────────────

    @classmethod
    def ego_state(cls, ioc: "IoCContainer") -> "EgoState":
        """Where the ego is now — turn, branch, whether a thinking transaction is running."""
        from ghoshell_moss.ghosts.dolores._ego import EgoState

        return ioc.force_fetch(EgoState)

    @classmethod
    def context(cls, ioc: "IoCContainer") -> "DoloresContext":
        """The ghost's fixed face — home, name, mode, and the memory closures."""
        from ghoshell_moss.ghosts.dolores.context import DoloresContext

        return ioc.force_fetch(DoloresContext)

    @classmethod
    def knock(cls, text: str = "") -> "Signal":
        """The default signal: a background knock, carried in a message named after the hook.

        A bare string arrives as anonymous prose — the ego reads a sentence with no idea who
        said it. So the message is a container: tag `idle_hook`, `name` the hook's class; empty
        text falls back to that name, and no timestamp rides it. `role="mind"` routes it as the
        ghost's own cognition, so it lands in `<percepts><mind>` instead of the user's inputs.

        It still goes through `new_knock_signal`, the same constructor `mindflow.idle-knock`
        uses — the signal's role and tier stay that factory's business, not this class's.
        """
        from ghoshell_moss.message import Message
        from ghoshell_moss.core.mindflow.knock_nucleus import new_knock_signal

        name = cls.__name__
        return new_knock_signal(
            Message.new(tag="idle_hook", name=name).with_content(text or name),
            role="mind",
        )


class SayLater(WhenMindflowIdle):
    """The `!` form — the runtime's hidden default, not a CAP family.

    Sleep ``seconds`` of quiet, then deliver ``text`` back to yourself as a knock. A real
    signal arriving first cancels the run, so nothing is said — this is "remind me if
    nothing happens", not a timer that fires regardless. It is a reminder, so it fires once:
    after that the instance stays installed but silent, and ``description()`` says so.
    """

    def __init__(self, seconds: float, text: str) -> None:
        self._seconds = max(0.0, float(seconds))
        self._text = text
        self._fired = False

    def description(self) -> str:
        state = " · fired" if self._fired else ""
        return f"{self._seconds:g}s → {self._text}{state}"

    async def idle(self, ioc):
        if self._fired or not self._text:
            return self, None
        await asyncio.sleep(self._seconds)
        self._fired = True
        return self, self.knock(self._text)


@dataclass
class IdleSpec:
    """What one `on_idle` body means — the parsed form of the command's spec string."""

    kind: str  # "clear" | "say" | "cap"
    seconds: float = 0.0
    text: str = ""
    path: str = ""
    kwargs: dict = field(default_factory=dict)


_SAY_SPEC = re.compile(
    r"^!\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[smh])\s+(?P<text>.+)$",
    re.DOTALL,
)
_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0}


def parse_idle_spec(spec: str) -> IdleSpec:
    """Parse the one argument of `on_idle`.

    Three forms, in one string:

    - empty — clear the installed hook;
    - ``!<n><s|m|h> <text>`` — a reminder, the runtime's hidden default hook;
    - ``cap:<module:Class>(k=v, ...)`` — a hook class from the code space; the parenthesised
      part is keyword arguments, and every value must be a Python literal.

    Everything is explicit: a malformed spec raises ``ValueError`` instead of guessing, so a
    mistyped cap address can never silently become reminder prose.
    """
    spec = spec.strip()
    if not spec:
        return IdleSpec(kind="clear")
    if spec.startswith("!"):
        match = _SAY_SPEC.match(spec)
        if match is None:
            raise ValueError('a reminder looks like "!30s some words" (units: s, m, h)')
        seconds = float(match.group("value")) * _UNITS[match.group("unit")]
        return IdleSpec(kind="say", seconds=seconds, text=match.group("text").strip())
    if spec.startswith("cap:"):
        return _parse_cap_spec(spec[len("cap:"):].strip())
    raise ValueError(
        'idle hook spec must be "!<n><s|m|h> <text>" or "cap:<module:Class>(kwargs)"'
    )


def _parse_cap_spec(body: str) -> IdleSpec:
    """`<module:Class>` plus an optional Python call's keyword arguments."""
    if not body:
        raise ValueError("cap: needs a module:Class address")
    if "(" not in body:
        return IdleSpec(kind="cap", path=body)
    path, _, tail = body.partition("(")
    path = path.strip()
    tail = tail.rstrip()
    if not path:
        raise ValueError("cap: needs a module:Class before '('")
    if not tail.endswith(")"):
        raise ValueError(f"cap: call is not closed: {body!r}")
    args = tail[:-1].strip()
    kwargs: dict = {}
    if args:
        try:
            call = ast.parse(f"f({args})", mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"cap: cannot parse arguments: {exc.msg}") from None
        if not isinstance(call, ast.Call) or call.args:
            raise ValueError("cap: only keyword arguments are supported")
        for keyword in call.keywords:
            if keyword.arg is None:
                raise ValueError("cap: **kwargs is not supported")
            try:
                kwargs[keyword.arg] = ast.literal_eval(keyword.value)
            except ValueError:
                raise ValueError(f"cap: argument {keyword.arg!r} is not a literal") from None
    return IdleSpec(kind="cap", path=path, kwargs=kwargs)
