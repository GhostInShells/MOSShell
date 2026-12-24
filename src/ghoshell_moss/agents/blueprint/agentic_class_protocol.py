"""The agentic-class protocol — the prompt, envelope, block parser and compiler.

This is the transport-agnostic half of an ``AgentClassDriver``: what the agent is told,
how a call is framed, how its answer is parsed, and how the generated ``__run__`` /
``debug`` code is compiled into a facsimile of the defining module. Drivers differ only
in *where the carrier lives* (an in-process dsh session, a remote hive behind the
gateway); the protocol they speak is this file.

The contract is described on :mod:`ghoshell_moss.agents.blueprint.agentic_class`.
"""

from __future__ import annotations

import hashlib
import inspect
import linecache
import re
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from ghoshell_moss.core.codex.compiler import Compiler

from ._agentic_class_helpers import reflect_blocks
from .agentic_class import (
    AgentCtx,
    AgentMethod,
    AgentMethodProtocolError,
    AgentMethodReentryError,
    AgentMethodUnavailableError,
)

__all__ = [
    "PROTOCOL_INTRO",
    "DEFAULT_CANCEL_REASON",
    "GENERATION_ERRORS",
    "ParsedAnswer",
    "parse_answer",
    "returns_text",
    "strip_fence",
    "compile_generated",
    "compile_answer",
    "prepare_sandbox",
    "sync_instance_config",
    "module_for",
    "module_digest",
    "source_message",
    "context_message",
    "notice_message",
    "call_message",
    "safe_repr",
    "protocol_retry",
    "execution_retry",
]

PROTOCOL_INTRO = """You implement interaction under the MOSShell Agent Class Protocol
(`ghoshell_moss.agents.blueprint.agentic_class`).

The protocol makes a Python class the interface. Its agent runtime is bound to one live
instance; the caller drives it by invoking an `@agent_method` on that instance, and you
execute inside the method call — operating the object's attributes and functions directly
and returning the method's value. Because your answer is Python rather than a prompt-shaped
reply, you can build strongly typed data structures, and a multi-agent task can express
loops, data exchange and branching as ordinary Turing-complete Python instead of a low-code
layer or another harness.

What you are given:
- Your runtime protocol is the source of the class's module, printed next. Its module
  docstring is your prompt; every name that module imports is available to you. Class and
  method docstrings are the caller's API, not your brief.
- The class is already instantiated. `self` is the live object: its attributes are real
  state, shared with the caller and carried across calls. The session is your memory.
- The caller opens each request by invoking one agent method. You run inside that call and
  return that method's value.
- If the class declares `__context__`, its text follows the source once, as static context.
  If it declares `__notice__`, its text arrives with each call, as the changing part of the
  world.

A call arrives as one `<call>` message naming the method and carrying its args and kwargs.
Answer it with exactly one of these three blocks, and nothing else:

<run>
async def __run__(self, ...the method's parameters) -> <its return annotation>:
    ...
</run>
Compiled into a facsimile of the module and called with the live instance; the return value
is the method's value, passed through unchanged.

<debug>
async def debug(self, ...the method's parameters) -> str:
    ...
</debug>
Run against the real instance and arguments; the string it returns comes back as
<debug-result>, and you may then answer with <run>. Use it to see live values; keep it free
of side effects.

<raw>
the exact text to return
</raw>
For a method annotated `-> str`, prefer this: the text is returned verbatim with nothing
compiled. Use <run> only when the text must be computed from `self` or the arguments.

The block is the whole answer: its opening tag comes first, and nothing follows its closing
tag. A turn without exactly one block fails the call; there is no other syntax.

Rules:
- The signature must match exactly; parameter names, kinds and defaults are checked.
- Do not invoke another `@agent_method` on the same instance — inline the logic in this <run>.
- Protocol and execution errors retry; on an irreversible side effect, raise
  AgentMethodAbortError to stop retrying.

Assume this mechanism is already running. Spend the turn on the call, not on re-deriving the
framework: the source you were given is the protocol, <debug> is how you see live state, and
the protocol's implementation only matters when something is actually broken."""

DEFAULT_CANCEL_REASON = "the caller cancelled this call"

GENERATION_ERRORS = (
    SyntaxError,
    IndentationError,
    NameError,
    UnboundLocalError,
    ImportError,
    ModuleNotFoundError,
    AttributeError,
    TypeError,
    AgentMethodProtocolError,
    AgentMethodReentryError,
)


# --------------------------------------------------------------------------- #
# Answer parsing
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ParsedAnswer:
    run: str | None = None
    debug: str | None = None
    raw: str | None = None
    error: str | None = None


# One syntax, three blocks, and the block is the whole answer. Anchoring on the first tag and
# closing on the last matching tag keeps quoted tags inside the payload from counting as a second
# block — the parser never scans for the other kinds. No `raw:` prefix, no `<|run|>`, no bare
# fence.
_OPEN_RE = re.compile(r"\A\s*<(run|debug|raw)>", re.IGNORECASE)


def strip_outer_fence(text: str) -> str:
    """Tolerate one markdown fence wrapping the whole answer; it is presentation, not syntax."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) >= 2 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_answer(text: str | None) -> ParsedAnswer:
    if not text:
        return ParsedAnswer()
    body = strip_outer_fence(text)
    opened = _OPEN_RE.match(body)
    if opened is None:
        return ParsedAnswer()
    kind = opened.group(1).lower()
    matched = re.fullmatch(rf"<{kind}>(.*)</{kind}>", body, re.DOTALL | re.IGNORECASE)
    if matched is None:
        return ParsedAnswer(
            error=(
                f"<{kind}> must be the whole answer: nothing before its opening tag, "
                f"and its closing tag must be the last thing"
            )
        )
    payload = matched.group(1)
    if kind == "raw":
        # Verbatim: only the newline the tag itself introduced is removed.
        if payload.startswith("\r\n"):
            payload = payload[2:]
        elif payload.startswith("\n"):
            payload = payload[1:]
        if payload.endswith("\r\n"):
            payload = payload[:-2]
        elif payload.endswith("\n"):
            payload = payload[:-1]
        return ParsedAnswer(raw=payload)
    return ParsedAnswer(**{kind: strip_fence(payload)})


def returns_text(method: AgentMethod) -> bool:
    """Whether the op's value is plain text — the only shape `<raw>` can honestly answer."""
    annotation = inspect.signature(method).return_annotation
    return annotation is str or annotation == "str"


def strip_fence(code: str) -> str:
    code = code.strip()
    if not code.startswith("```"):
        return code
    lines = code.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- #
# Compilation
# --------------------------------------------------------------------------- #


def compile_generated(
    namespace: ModuleType,
    code: str,
    name: str,
    expected_signature: inspect.Signature | None = None,
) -> Any:
    try:
        compiled = compile(code, f"<agentic_class:{namespace.__name__}>", "exec")
        exec(compiled, namespace.__dict__)  # noqa: S102 — executing the answer is the contract
    except (SyntaxError, IndentationError) as exc:
        raise AgentMethodProtocolError(f"generated code does not compile: {exc}") from exc
    fn = namespace.__dict__.get(name)
    if fn is None:
        raise AgentMethodProtocolError(f"generated code did not define {name}")
    if not inspect.iscoroutinefunction(fn):
        raise AgentMethodProtocolError(f"generated {name} is not an async def")
    if expected_signature is not None:
        actual = inspect.signature(fn)
        if _signature_shape(actual) != _signature_shape(expected_signature):
            raise AgentMethodProtocolError(
                f"signature mismatch: expected {expected_signature}, got {actual}"
            )
    return fn


def _signature_shape(signature: inspect.Signature) -> tuple[tuple[str, Any, str], ...]:
    return tuple(
        (parameter.name, parameter.kind, _default_repr(parameter.default))
        for parameter in signature.parameters.values()
    )


def _default_repr(value: Any) -> str:
    if value is inspect.Parameter.empty:
        return "<empty>"
    return safe_repr(value)


def compile_answer(
    ctx: AgentCtx,
    code: str,
    name: str,
    expected: inspect.Signature | None = None,
) -> Any:
    if ctx.sandbox is None:
        raise AgentMethodProtocolError("agentic class: the module facsimile is not prepared")
    return compile_generated(ctx.sandbox, code, name, expected)


# --------------------------------------------------------------------------- #
# Module, facsimile and message builders
# --------------------------------------------------------------------------- #


def sync_instance_config(ctx: AgentCtx, target: object) -> None:
    """An instance field overrides the class-level default, read once before the session.

    The base class validates a class-level ``workspace`` at definition time; an instance
    value can only be checked here, because ``__new__`` runs before ``__init__``.
    """
    patch: dict[str, Any] = {}
    workspace = getattr(target, "workspace", None)
    if workspace is not None:
        patch["workspace"] = str(workspace)
    readonly = getattr(target, "readonly", None)
    if readonly is not None:
        patch["readonly"] = bool(readonly)
    if not patch:
        return
    if all(getattr(ctx.config, key) == value for key, value in patch.items()):
        return
    ctx.config = ctx.config.model_copy(update=patch)


def module_for(ctx: AgentCtx, target: object) -> ModuleType:
    module = sys.modules.get(ctx.modulename)
    if module is None:
        module = inspect.getmodule(target)
    if module is None:
        raise AgentMethodUnavailableError(
            f"agentic class: cannot find the module of {type(target).__name__}"
        )
    return module


def module_digest(module: ModuleType) -> str:
    file = getattr(module, "__file__", None)
    if file:
        linecache.checkcache(file)
    try:
        source = inspect.getsource(module)
    except Exception:
        source = ""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:12] if source else "nosource"


def prepare_sandbox(ctx: AgentCtx, target: object) -> ModuleType:
    """Ensure ``ctx.sandbox`` is a facsimile of the defining module; returns the module."""
    module = module_for(ctx, target)
    if not ctx.modulename:
        ctx.modulename = module.__name__
    digest = module_digest(module)
    if ctx.sandbox is None or getattr(ctx, "_sandbox_digest", "") != digest:
        ctx.sandbox = Compiler(
            source="",
            origin=module,
            modulename=module.__name__,
            filename=f"<agentic_class:{module.__name__}>",
        ).compiled
        ctx._sandbox_digest = digest  # type: ignore[attr-defined]
    return module


def source_message(ctx: AgentCtx, module: ModuleType) -> str:
    try:
        source = inspect.getsource(module)
    except Exception:
        source = f"# source unavailable for {module.__name__}"
    block = f"Your protocol source — `{module.__name__}`:\n\n```python\n{source}\n```"
    reflected = reflect_blocks(ctx)
    return f"{block}\n\n{reflected}" if reflected else block


async def context_message(ctx: AgentCtx, target: object) -> str:
    context = (await ctx.context_call(target)).strip()
    if not context:
        return ""
    return f"<context>\n{context}\n</context>"


async def notice_message(ctx: AgentCtx, target: object) -> str:
    notice = (await ctx.notice_call(target)).strip()
    if not notice:
        return ""
    return f"<notice>\n{notice}\n</notice>"


async def call_message(
    ctx: AgentCtx,
    target: object,
    method: AgentMethod,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    call_id: str,
) -> str:
    """The per-turn envelope: what changed (notice) and what is being called.

    Nothing static — no source, no context, no class or method signature — travels here. The id
    is the ownership proof: the driver checks it against the turn's own input.
    """
    notice = await notice_message(ctx, target)
    call = (
        f'<call id="{call_id}" method="{method.__name__}">\n'
        f"args: {safe_repr(args)}\n"
        f"kwargs: {safe_repr(kwargs)}\n"
        f"</call>"
    )
    return f"{notice}\n{call}" if notice else call


def safe_repr(value: Any) -> str:
    try:
        text = repr(value)
    except Exception:
        text = f"<unrepresentable {type(value).__name__}>"
    if len(text) > 4000:
        return text[:4000] + f"... ({len(text)} chars)"
    return text


# --------------------------------------------------------------------------- #
# Retry messages
# --------------------------------------------------------------------------- #


def protocol_retry(detail: object, previous: str, token: str) -> str:
    return (
        f'<protocol-error id="{token}">\n'
        f"{detail}\n"
        "</protocol-error>\n"
        "Your previous answer was:\n"
        f"{previous[:1200]}\n"
        "Start the answer with <run>, <debug> or <raw>; the block must be the whole answer."
    )


def execution_retry(exc: BaseException, token: str) -> str:
    import traceback

    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    if len(text) > 4000:
        text = text[-4000:]
    hint = ""
    if isinstance(exc, AgentMethodReentryError):
        hint = "\nDo not call @agent_method methods on the same instance; implement the method directly."
    return (
        f'<run-error id="{token}">\n'
        f"{text}\n"
        "</run-error>\n"
        "The implementation raised. Fix it and answer with a new <run> block."
        f"{hint}"
    )
