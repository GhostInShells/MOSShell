"""The dsh case hive — cases on a memento store, carried by dsh sessions.

This is the first implementation of ``agents/blueprint/case.py`` on top of the dsh engine.
It does **not** reuse ``DshAgents``: a case carrier has a different life (it is driven by a
case loop, writes its own commits, never raises a dsh signal), and sharing the roster would
make one of the two meanings win. It reuses the carrier class ``DshAgentSession`` — that is
the adapter to one engine session, not the collection.

## Layout

A hive owns one directory::

    <cell>/.hive/
        .dsh/          # the engine home (owned by dsh's launcher)
        cases/         # the memento store: ``branches/<id>/`` is one case

The memento store *is* the case collection: the roster is read from it, never kept in
memory. A case directory holds ``CASE.md`` (prompt face), ``case.meta.json`` (control face)
and ``tmp/`` (the durable mirror of the carrier's scratch directory).

## The verb set

``draft`` writes the documents, ``bind`` defines a **new** carrier, ``autopilot`` continues the
case. The default start is a *reboot*: with no live carrier, ``autopilot`` resumes the session
the last commit names — the engine loads it back into memory on the follow stream — and only
``bind`` creates a session that has to be taught the case again. ``pause`` stops a run from
outside; a violation or an exhausted budget stops it from inside. Both write a ``run.end``
commit; only ``pause`` leaves the carrier attached.

## Commits

| commit | metatype | metadata |
|---|---|---|
| a finished step | ``""`` | ``operation``, ``session_ref``, ``session_seq``, ``usage`` |
| a carrier was bound | ``init`` | ``session_ref``, ``preset``, ``workspace``, ``tmp_dir`` |
| a run started | ``run.start`` | ``run`` |
| a run ended | ``run.end`` | ``run`` |
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import time
from datetime import datetime, timezone
from uuid import uuid4
from pathlib import Path
from typing import Any

import frontmatter

from ghoshell_dsh.blueprint.anchor import DshSessionAnchor
from ghoshell_dsh.v0_2_0.types.sessions import SessionCreateParams

from ghoshell_moss.agents.blueprint.agent import (
    AgentPhase,
    AgentPreset,
    AgentSession,
    AgentSessionEvent,
    MessageMode,
)
from ghoshell_moss.agents.blueprint.case import (
    AutopilotRequest,
    BindRequest,
    Case,
    CaseAgent,
    CaseAgentManager,
    CaseBrief,
    CaseCommit,
    CaseDefinition,
    CaseMeta,
    CaseProtocol,
    CaseState,
    CommitCallback,
    Level,
    Next,
    Operation,
    ProtocolTemplate,
    Run,
    Usage,
)
from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.mindflow.notify_nucleus import new_notify_signal
from ghoshell_moss.memento import (
    Branch,
    BranchAddr,
    CommitMessage,
    CommitView,
    Memento,
    new_local_memento,
)
from ghoshell_moss.message import Message

from .agent import DshAgentSession
from .hive import DshHive

__all__ = ["DshCase", "DshCaseAgent", "DshCaseAgentHive", "DshCaseAgentManager", "DshCaseCommit"]

CASE_DOCUMENT = "CASE.md"
CASE_META = "case.meta.json"
CASE_TMP = "tmp"
PROTOCOL_DIR = "protocols"

_CONTINUE = "continue: take the next step."
"""What the loop says to wake the carrier for its next step. The protocol, not the task, is
what makes this sentence stable: a continuation carries no new information."""

_SNAPSHOT_WAIT = 5.0
"""How long a new or resumed carrier waits for the engine's follow snapshot.

Both paths need it: after ``session_create`` the cwd is only known from the snapshot, and after
a reboot the snapshot is also the proof that the named session still exists.
"""

_LEVEL_PRIORITY = {
    Level.BACKGROUND: Priority.BACKGROUND,
    Level.INFO: Priority.INFO,
    Level.NOTICE: Priority.NOTICE,
    Level.WARNING: Priority.WARNING,
}
"""The case author's attention level, mapped onto the project's signal ladder.

The mapping lives here — the implementation — and not in the blueprint: a word says how loudly
it wants to be heard, the runtime decides what a step costs to interrupt.
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _addr(branch: Branch) -> BranchAddr:
    """The branch's durable address: identity, display name and ordinal."""
    return BranchAddr(
        branch_id=branch.ref.branch_id,
        branch_name=branch.ref.name,
        branch_index=branch.index,
    )


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #


def _write_brief(path: Path, brief: CaseBrief, owner: str, created: datetime) -> None:
    """Write ``CASE.md``: the prompt face, frontmatter plus the brief as body."""
    metadata = {
        "name": brief.name,
        "description": brief.description,
        "owner": owner,
        "created": created.isoformat(),
        "protocol": brief.protocol.model_dump(mode="json"),
    }
    post = frontmatter.Post(brief.content, **metadata)
    path.write_text(frontmatter.dumps(post), encoding="utf-8")


def _read_brief(path: Path) -> CaseBrief:
    post = frontmatter.loads(path.read_text(encoding="utf-8"))
    protocol = post.metadata.get("protocol")
    return CaseBrief(
        name=str(post.metadata.get("name") or ""),
        description=str(post.metadata.get("description") or ""),
        content=post.content,
        protocol=CaseProtocol.model_validate(protocol or {}),
    )


def _write_meta(path: Path, meta: CaseMeta) -> None:
    path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")


def _read_meta(path: Path) -> CaseMeta:
    return CaseMeta.model_validate_json(path.read_text(encoding="utf-8"))


def _render_priming(brief: CaseBrief, manifest: str, history: str) -> str:
    """The text a *new* carrier receives when the case is bound.

    This is the one place the case is taught: a bind creates a session that knows nothing, so
    the brief, the protocol, where the case stands and what is in scratch all have to be here.
    A reboot does not repeat it — it resumes the session that already read this.
    """
    return "\n".join(
        [
            "# Delegation",
            "",
            "You are the carrier of an ongoing case, not a new task. The trajectory below is",
            "what the case has already done; this session is the carrier it continues through.",
            "",
            "## The case",
            "",
            (brief.content.strip() or brief.description.strip() or "(no brief written)"),
            "",
            "## Protocol",
            "",
            brief.protocol.instruction(),
            "",
            "## Steps already taken",
            "",
            history,
            "",
            "## Files in your scratch directory",
            "",
            manifest,
        ]
    )


def _render_history(case: Case, limit: int = 20) -> str:
    """The case's steps so far, folded to headlines plus a short body each."""
    steps = [item for item in case.commits(limit=200) if item.operation is not None]
    if not steps:
        return "(none yet — this is the first run)"
    lines: list[str] = []
    for commit in steps[-limit:]:
        lines.append(f"- {commit.coord} {commit.headline}")
        body = "\n".join(commit.message.splitlines()[1:]).strip().replace("\n", " ")
        if body:
            lines.append(f"  {body[:300]}")
    return "\n".join(lines)


def _render_reboot(
    *,
    name: str,
    last_step: CommitView | None,
    last_run: dict[str, Any] | None,
    scratch: Path,
    trigger: str,
) -> str:
    """The boundary marker a resumed carrier receives before it continues.

    A reboot resumes the session, so the conversation above is the real history; repeating the
    delegation here would be a second, folded copy of it. The reminder says only what the model
    cannot see for itself — that the process restarted, and where the trace stopped — then hands
    the floor back with the ordinary trigger.
    """
    step_line = "none yet"
    if last_step is not None:
        title = last_step.title
        step_line = f"{last_step.coord} — {title}" if title else last_step.coord
    stop = ""
    if isinstance(last_run, dict):
        stop = str(last_run.get("stop") or "")
    if last_step is not None:
        instruction = (
            "Continue this case: one step per reply, the first line an op word from your "
            "protocol. Do not restate or redo the last step."
        )
    else:
        instruction = (
            "Begin this case: one step per reply, the first line an op word from your protocol."
        )
    return "\n".join(
        [
            "<system_reminder>",
            f'The carrier for case "{name}" was rebuilt after a restart. The conversation '
            "above is your real history; nothing was folded or lost.",
            "",
            f"- Last recorded step: {step_line}",
            f"- Last run: {stop or 'none yet'}",
            f"- Scratch directory: {scratch}",
            "",
            instruction,
            "</system_reminder>",
            trigger,
        ]
    )


def _off_record_prompt(coord: str, question: str) -> str:
    """The prompt a bypass question carries: what this is, and what it may not do.

    The plugin's `readonly` already removes the tools menu — the mechanical half. This is the
    other half: a model that is told it is in an off-record question answers instead of reaching
    for one.
    """
    return (
        "<system_reminder>This is an off-record question about step "
        f"{coord}. You are not taking a turn: nothing is written back, and no tool can run. "
        "Answer in prose; do not call a tool.</system_reminder>\n"
        f"{question}"
    )


def _manifest(tmp_dir: Path) -> str:
    if not tmp_dir.is_dir():
        return "(empty)"
    names = sorted(
        item.relative_to(tmp_dir).as_posix() for item in tmp_dir.rglob("*") if item.is_file()
    )
    return "\n".join(f"- {name}" for name in names) if names else "(empty)"


def _mirror(source: Path, target: Path) -> None:
    """Make ``target`` a mirror of ``source``: copy what changed, remove what is gone.

    Copy-only would make the durable ``tmp/`` grow without bound — a scratch file the agent
    deletes would stay in the copy forever, and the copy runs after every step. Removal is part
    of what "mirror" means here, in both directions.
    """
    if not source.is_dir():
        return
    target.mkdir(parents=True, exist_ok=True)
    keep: set[Path] = set()
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        keep.add(relative)
        destination = target / relative
        if item.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
    for item in sorted(target.rglob("*"), key=lambda path: len(path.parts), reverse=True):
        if item.relative_to(target) in keep:
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                item.unlink()


# --------------------------------------------------------------------------- #
# The op line
# --------------------------------------------------------------------------- #


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_operation(text: str, protocol: CaseProtocol) -> Operation:
    """Read one reply as one step. A violation is a step that cannot be read — never an exception.

    The syntax is ``CommitMessage``'s (one parser for stored notes and model replies); the
    word must come from the case's own protocol: an unknown word is a violation exactly
    like an unreadable line, because the loop cannot know what follows it.
    """
    message = CommitMessage.parse(_strip_fence(text))
    if not message.op:
        return Operation(op="", title=message.content, next=Next.BREAK, violation=True)
    operator = protocol.op(message.op)
    if operator is None:
        return Operation(
            op=message.op, target=message.target, title=message.content,
            next=Next.BREAK, violation=True,
        )
    return Operation(
        op=message.op, target=message.target, title=message.content,
        next=operator.next, violation=False,
    )


def _no_answer_stop(reason: str) -> str:
    """Why a turn that produced no step ended — the reason, not a guess."""
    if reason in ("error", "aborted", "blocked", "max-tokens", "interrupted"):
        return reason
    return "no_answer"


def _tokens(payload: dict[str, Any]) -> int:
    """One step's token cost, in the engine's own accounting.

    ``TokenUsage`` keeps the counts disjoint (uncached input, output, cache read/write), so the
    standard total is their sum; ``totalTokens`` is used when the adapter reports it.
    """
    message = payload.get("message")
    if not isinstance(message, dict):
        return 0
    usage = message.get("usage")
    if not isinstance(usage, dict):
        return 0
    total = usage.get("totalTokens")
    if isinstance(total, int):
        return total
    parts = ("inputTokens", "outputTokens", "cacheReadTokens", "cacheWriteTokens")
    return sum(int(usage.get(key) or 0) for key in parts)


# --------------------------------------------------------------------------- #
# The trace
# --------------------------------------------------------------------------- #


class DshCaseCommit(CaseCommit[str]):
    """One commit of a case's branch, read as a step or a system record."""

    def __init__(self, view: CommitView) -> None:
        self._view = view
        self._operation = Operation.from_commit_ref(view.ref)

    @property
    def view(self) -> CommitView:
        return self._view

    @property
    def operation(self) -> Operation | None:
        return self._operation

    @property
    def session_ref(self) -> str | None:
        value = self._view.ref.metadata.get("session_ref")
        return value if isinstance(value, str) and value else None


# --------------------------------------------------------------------------- #
# The durable half
# --------------------------------------------------------------------------- #


class DshCase(Case):
    """A case as its branch directory holds it."""

    def __init__(self, branch: Branch) -> None:
        self._branch = branch

    @property
    def name(self) -> str:
        """The branch's name — the address callers use for this case."""
        return self._branch.ref.name

    @property
    def directory(self) -> Path:
        return self._branch.path

    @property
    def document(self) -> Path:
        return self._branch.path / CASE_DOCUMENT

    @property
    def tmp(self) -> Path:
        return self._branch.path / CASE_TMP

    @property
    def brief(self) -> CaseBrief:
        return _read_brief(self.document)

    @property
    def meta(self) -> CaseMeta:
        return _read_meta(self._branch.path / CASE_META)

    @property
    def branch(self) -> Branch:
        return self._branch

    def commits(self, limit: int = 50) -> list[CaseCommit]:
        view = self._branch.view(n=limit)
        return [DshCaseCommit(item) for item in view.latest]


# --------------------------------------------------------------------------- #
# The living half
# --------------------------------------------------------------------------- #


class _Turn:
    """One finished turn, as the loop receives it.

    ``reason`` is the engine's own turn-end reason (``completed`` / ``error`` / ``aborted`` …).
    It is kept because "the turn ended without an answer" and "the turn failed" look identical
    from the text alone, and only one of them is a model output problem.
    """

    __slots__ = ("text", "tokens", "reason")

    def __init__(self, text: str, tokens: int, reason: str = "") -> None:
        self.text = text
        self.tokens = tokens
        self.reason = reason


class DshCaseAgent(CaseAgent[str]):
    """One case's carrier and the observation that feeds its loop."""

    def __init__(
        self, name: str, case: DshCase, carrier: DshAgentSession, scratch: Path
    ) -> None:
        self._name = name
        self._case = case
        self._carrier = carrier
        self._scratch = scratch
        self._hooks: list[CommitCallback] = []
        self._queue: asyncio.Queue[_Turn] = asyncio.Queue()
        self._pending_text = ""
        self._pending_tokens = 0
        self._running = False
        self._run: Run | None = None
        self._task: asyncio.Task[None] | None = None
        self._disposers = [
            carrier.on_turn_end(self._on_turn_end),
            carrier.on_session_event(self._on_event),
        ]

    # -- the observation ----------------------------------------------------------------- #

    def _on_turn_end(self, text: str, event: AgentSessionEvent) -> None:
        self._pending_text = text

    def _on_event(self, event: AgentSessionEvent) -> None:
        if event.event_name == "assistant/message":
            self._pending_tokens += _tokens(event.payload)
            return
        if event.phase is not AgentPhase.idle:
            return
        # A turn closed. Whether it had an answer or not, the loop must hear about it: a turn
        # that produced no answer is still a turn that is over, and waiting for one that never
        # comes is how a loop hangs. The idle event carries the turn's reason in its description.
        reason = event.description if event.event_name == "turn/end" else ""
        turn = _Turn(self._pending_text, self._pending_tokens, reason)
        self._pending_text = ""
        self._pending_tokens = 0
        self._queue.put_nowait(turn)

    # -- CaseAgent ------------------------------------------------------------------------- #

    @property
    def name(self) -> str:
        return self._name

    @property
    def case(self) -> Case:
        return self._case

    @property
    def session(self) -> AgentSession | None:
        return self._carrier

    @property
    def carrier(self) -> DshAgentSession:
        return self._carrier

    def is_running(self) -> bool:
        return self._running

    def on_commit(self, callback: CommitCallback) -> Callable[[], None]:
        self._hooks.append(callback)

        def _dispose() -> None:
            with contextlib.suppress(ValueError):
                self._hooks.remove(callback)

        return _dispose

    # -- internals -------------------------------------------------------------------------- #

    def _emit(self, commit: DshCaseCommit) -> None:
        for hook in list(self._hooks):
            try:
                result = hook(commit)
                if asyncio.iscoroutine(result):
                    asyncio.create_task(result)
            except Exception:  # noqa: BLE001 — a consumer's bug never touches the trace
                pass

    def _drain(self) -> None:
        while not self._queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()

    async def _close(self) -> None:
        self._running = False
        for dispose in self._disposers:
            with contextlib.suppress(Exception):
                dispose()
        self._disposers.clear()
        self._hooks.clear()
        with contextlib.suppress(Exception):
            await self._carrier.close()


# --------------------------------------------------------------------------- #
# The collection
# --------------------------------------------------------------------------- #


class DshCaseAgentManager(CaseAgentManager[str]):
    """Cases on one memento store, carried by dsh sessions."""

    def __init__(self, hive: DshHive, store: Path) -> None:
        self._hive = hive
        self._store = Path(store)
        # The case store is one memento owner: write permission is its write block, so the
        # manager takes the block on its first write and holds it for its own lifetime.
        self._store.mkdir(parents=True, exist_ok=True)
        logger = hive.logger if hive is not None else logging.getLogger("moss.dsh_cases")
        self._memento: Memento = new_local_memento(self._store, owner=self._store.name, logger=logger)
        self._block_held = False
        self._cases: dict[str, DshCase] = {}
        self._agents: dict[str, DshCaseAgent] = {}
        self._chats: set[asyncio.Task[None]] = set()

    def _writable(self) -> Memento:
        """The store inside its write block — entered on first use, held until ``close_store``.

        A hive that only reads cases never takes the gate, so a read-only store still opens.
        The block is one owner's one writer: entering it twice is an error, which is why this
        flips a flag instead of wrapping each write.
        """
        if not self._block_held:
            self._memento.__enter__()
            self._block_held = True
        return self._memento

    def close_store(self) -> None:
        """Release the store's write block, if this manager took it."""
        if self._block_held:
            self._block_held = False
            self._memento.close()

    # -- the store -------------------------------------------------------------------------- #

    @property
    def memento(self) -> Memento:
        return self._memento

    def _load(self, name: str) -> DshCase:
        case = self._cases.get(name)
        if case is not None:
            return case
        branch = self._memento.get_branch(name)
        if branch is None:
            raise NameError(f"case {name!r} does not exist")
        case = DshCase(branch)
        self._cases[name] = case
        return case

    def list_cases(self, state: CaseState | None = None) -> list[Case]:
        cases: list[Case] = []
        for ref in self._memento.list_branches():
            case = self._load(ref.name)
            if state is not None and case.meta.state is not state:
                continue
            cases.append(case)
        return cases

    def get(self, case_name: str) -> Case:
        return self._load(case_name)

    # -- protocols -------------------------------------------------------------------------- #

    def _protocol_dir(self) -> Path:
        return self._store / PROTOCOL_DIR

    async def protocols(self) -> list[ProtocolTemplate]:
        directory = self._protocol_dir()
        if not directory.is_dir():
            return []
        return [
            ProtocolTemplate.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(directory.glob("*.json"))
        ]

    async def save_protocol(self, template: ProtocolTemplate) -> None:
        directory = self._protocol_dir()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{template.name}.json").write_text(
            template.model_dump_json(indent=2), encoding="utf-8"
        )

    def _resolve_protocol(self, value: CaseProtocol | str) -> CaseProtocol:
        if isinstance(value, CaseProtocol):
            return value
        path = self._protocol_dir() / f"{value}.json"
        if not path.is_file():
            raise KeyError(f"protocol {value!r} is not stored in this hive")
        return ProtocolTemplate.model_validate_json(path.read_text(encoding="utf-8"))

    # -- documents -------------------------------------------------------------------------- #

    def _set_state(self, case: DshCase, state: CaseState, reason: str = "") -> CaseMeta:
        meta = case.meta
        meta = meta.model_copy(update={"state": state, "reason": reason, "updated": _now()})
        _write_meta(case.directory / CASE_META, meta)
        return meta

    async def draft(self, definition: CaseDefinition) -> Case:
        if self._memento.get_branch(definition.name) is not None:
            raise NameError(f"case {definition.name!r} already exists")
        protocol = self._resolve_protocol(definition.protocol)
        created = _now()
        branch = self._writable().create_branch(
            definition.name, definition.description, metatype="case",
        )
        brief = CaseBrief(
            name=definition.name,
            description=definition.description,
            content=definition.content,
            protocol=protocol,
        )
        _write_brief(branch.path / CASE_DOCUMENT, brief, definition.owner, created)
        meta = CaseMeta(
            state=CaseState.draft,
            owner=definition.owner,
            address=_addr(branch),
            created=created,
            updated=created,
        )
        _write_meta(branch.path / CASE_META, meta)
        (branch.path / CASE_TMP).mkdir(exist_ok=True)
        case = DshCase(branch)
        self._cases[definition.name] = case
        return case

    # -- carriers ---------------------------------------------------------------------------- #

    def _preset_snapshot(self, preset_id: str) -> AgentPreset:
        if not preset_id:
            return AgentPreset(id="")
        try:
            return self._hive.preset(preset_id).model_copy(deep=True)
        except KeyError:
            return AgentPreset(id=preset_id)

    def _last_init(self, case: DshCase) -> dict[str, Any]:
        for ref in reversed(case.branch.commits()):
            if ref.metatype == "init" and isinstance(ref.metadata, dict):
                return ref.metadata
        return {}

    def _last_session_ref(self, case: DshCase) -> str | None:
        """The session the trace names last — the locator a reboot resumes.

        Every step records the session that produced it and every ``init`` the session it bound,
        so a case that ever had a carrier always has a pointer, even when the carrier is dead.
        """
        for ref in reversed(case.branch.commits()):
            metadata = ref.metadata if isinstance(ref.metadata, dict) else {}
            session_ref = metadata.get("session_ref")
            if isinstance(session_ref, str) and session_ref:
                return session_ref
        return None

    def _last_step(self, case: DshCase) -> CommitView | None:
        """The newest commit that carries an operation — where the case actually stopped."""
        for ref in reversed(case.branch.commits()):
            if Operation.from_commit_ref(ref) is not None:
                return case.branch.get_commit(ref.seq)
        return None

    def _last_run(self, case: DshCase) -> dict[str, Any] | None:
        for ref in reversed(case.branch.commits()):
            if ref.metatype == "run.end" and isinstance(ref.metadata, dict):
                run = ref.metadata.get("run")
                return run if isinstance(run, dict) else None
        return None

    def _dangling_run(self, case: DshCase) -> dict[str, Any] | None:
        """The last ``run.start`` that no ``run.end`` closed — a process that died mid-run.

        The engine repairs its own session on resume (it appends interrupted-turn closers).
        This is the other half, which only the case layer can see: without it the trace keeps
        claiming a run is open forever, and "what is left of the budget" derives from a run that
        will never end.
        """
        pending: dict[str, Any] | None = None
        for ref in case.branch.commits():
            if ref.metatype == "run.start":
                run = ref.metadata.get("run") if isinstance(ref.metadata, dict) else None
                pending = run if isinstance(run, dict) else None
            elif ref.metatype == "run.end":
                pending = None
        return pending

    def _close_dangling_run(self, case: DshCase) -> None:
        """Record the end a hard kill could not write. Idempotent: a closed run stays closed."""
        run = self._dangling_run(case)
        if run is None:
            return
        try:
            closed = Run.model_validate(run).model_copy(
                update={"ended": _now(), "stop": "interrupted"}
            )
        except Exception:  # noqa: BLE001 — a malformed record is not worth inventing a second one
            self._hive.logger.warning(
                "case %s: leaving a malformed open run untouched", case.name, exc_info=True
            )
            return
        case.branch.commit(
            message="run end: interrupted",
            metatype="run.end",
            metadata={"run": closed.model_dump(mode="json")},
        )
        self._hive.logger.info("case %s: closed a run interrupted by a restart", case.name)

    async def _reboot(self, case: DshCase) -> DshCaseAgent:
        """Reattach a case to the session its trace names — the default way it continues.

        This is not a bind. A bind defines a *new* carrier; a reboot resumes the one the last
        commit points at, and the engine loads it back into memory on the follow stream (the
        same path a prompt takes, so no new interface is needed). The one thing that cannot be
        restored is a session somebody archived: its log is still readable, but the engine's
        pre-step gate rejects every turn. That is a fast failure, not a reason to guess.
        """
        session_ref = self._last_session_ref(case)
        if session_ref is None:
            raise RuntimeError(
                f"case {case.name!r} was never bound — call `bind` to define a carrier"
            )
        connection = self._hive.connection
        if await connection.session_archived(session_ref):
            raise RuntimeError(
                f"case {case.name!r}: session {session_ref} is archived — "
                "call `bind` to define a new carrier"
            )
        session = connection.attach_session(session_ref, self._hive.logger)
        await session.__aenter__()
        if not await session.wait_follow_snapshot(timeout=_SNAPSHOT_WAIT):
            await session.close()
            raise RuntimeError(
                f"case {case.name!r}: session {session_ref} could not be restored — "
                "call `bind` to define a new carrier"
            )
        init = self._last_init(case)
        workspace = str(init.get("workspace") or "")
        place = None
        if workspace:
            with contextlib.suppress(KeyError):
                place = self._hive.workspace(workspace)
        cwd = await session.cwd() or (place.path if place is not None else "")
        preset = await session.agent_preset() or str(init.get("preset") or "")
        carrier = DshAgentSession(
            session,
            hive=self._hive.name,
            engine=f"{self._hive.engine_name}@{self._hive.version}",
            name=case.name,
            preset=self._preset_snapshot(preset),
            cwd=cwd,
            workspace_id=place.id if place is not None else "",
        )
        scratch_text = str(init.get("tmp_dir") or "")
        scratch = Path(scratch_text) if scratch_text else Path(cwd) / ".case-tmp" / case.name
        if not scratch.exists():
            # The scratch directory survived the restart in the common case; only an empty one
            # is rebuilt from the durable mirror. Copying over a live scratch would delete work
            # the last step did not get to mirror.
            scratch.mkdir(parents=True, exist_ok=True)
            _mirror(case.tmp, scratch)
        agent = DshCaseAgent(case.name, case, carrier, scratch)
        self._agents[case.name] = agent
        self._close_dangling_run(case)
        return agent

    async def _archive_last_session(self, case: DshCase) -> None:
        """Give an idle case's session back to the workspace — the other half of ``_retire``.

        A case whose carrier is gone still owns the session its last step names. Resolving it
        used to leave that session in the active set forever, because only a live carrier was
        retired. Archiving never takes the log away: ``chat`` keeps working on every step, and
        ``bind`` is what a caller does when they want a new session instead.
        """
        session_ref = self._last_session_ref(case)
        if session_ref is None:
            return
        try:
            await self._hive.connection.archive_session(session_ref, stop=True)
        except Exception:  # noqa: BLE001 — the case still resolves; the miss is logged, not hidden
            self._hive.logger.warning(
                "case %s: could not archive session %s", case.name, session_ref, exc_info=True
            )

    async def bind(self, request: BindRequest) -> CaseAgent[str]:
        case = self._load(request.case_name)
        previous = self._agents.pop(request.case_name, None)
        if previous is not None:
            await self._retire(previous, reason="rebind")
        self._close_dangling_run(case)

        init = self._last_init(case)
        workspace = request.workspace or str(init.get("workspace") or "")
        if not workspace:
            raise ValueError(
                f"case {case.name!r} was never bound: pass `workspace` to bind it the first time"
            )
        preset = request.preset or str(init.get("preset") or "")
        config = request.config if request.config is not None else init.get("config")
        tmp_dir = request.tmp_dir or str(init.get("tmp_dir") or "")

        place = self._hive.workspace(workspace)
        create = SessionCreateParams(agentPreset=preset or None)
        if place.id:
            create.workspaceId = place.id
        else:
            create.cwd = place.path or None
        value = await self._hive.connection.client.session_create(create)
        session_id = str(value.sessionId)

        session = self._hive.connection.attach_session(session_id, self._hive.logger)
        await session.__aenter__()
        await session.wait_follow_snapshot(timeout=_SNAPSHOT_WAIT)
        cwd = await session.cwd() or place.path
        carrier = DshAgentSession(
            session,
            hive=self._hive.name,
            engine=f"{self._hive.engine_name}@{self._hive.version}",
            name=case.name,
            preset=self._preset_snapshot(preset),
            cwd=cwd,
            workspace_id=place.id,
        )
        carrier.prime(preset=preset, cwd=cwd, workspace_id=place.id, readonly=request.readonly)
        if request.readonly:
            await session.set_policy(sandbox="read-only")
        if isinstance(config, dict) and config:
            await carrier.configure(config)

        scratch = Path(tmp_dir) if tmp_dir else Path(cwd) / ".case-tmp" / case.name
        scratch.mkdir(parents=True, exist_ok=True)
        _mirror(case.tmp, scratch)

        brief = case.brief
        priming = _render_priming(brief, _manifest(scratch), _render_history(case))
        await carrier.send(
            Message.new(tag="delegation").with_content(priming), mode=MessageMode.inject
        )

        case.branch.commit(
            message=f"init: {preset or 'default'} · {workspace}",
            metatype="init",
            metadata={
                "session_ref": session_id,
                "preset": preset,
                "workspace": workspace,
                "tmp_dir": str(scratch),
                "config": config if isinstance(config, dict) else None,
            },
        )
        agent = DshCaseAgent(case.name, case, carrier, scratch)
        self._agents[case.name] = agent
        self._set_state(case, CaseState.open, "")
        return agent

    async def _retire(self, agent: DshCaseAgent, reason: str = "") -> None:
        await self._stop_loop(agent, reason or "closed")
        with contextlib.suppress(Exception):
            await agent.carrier.cancel(reason)
        try:
            # A carrier that is gone still occupies the workspace's session list; archiving is
            # how a finished case gives its seat back. The log stays readable by id.
            await agent.carrier.engine_session.archive_session(stop=True)
        except Exception:  # noqa: BLE001 — the case still retires; the miss is logged, not hidden
            self._hive.logger.warning(
                "case %s: could not archive session %s", agent.name, agent.carrier.session_id,
                exc_info=True,
            )
        await agent._close()
        self._agents.pop(agent.name, None)

    async def _stop_loop(self, agent: DshCaseAgent, stop: str) -> None:
        """Stop the driving task and let its own ``finally`` close the run record."""
        task = agent._task
        if task is None or task.done():
            agent._running = False
            return
        if agent._run is not None and not agent._run.stop:
            agent._run.stop = stop
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    # -- the loop ---------------------------------------------------------------------------- #

    def _signal(self, agent: DshCaseAgent, commit: DshCaseCommit) -> None:
        """Push one step to the issuer when the step's word asks to be heard.

        The level is the case author's intent, declared per word; a word without one is recorded
        and never pushes — reading is the issuer's act. The container carries the address only
        (case, coord, word), because a signal is a nudge to go read, not a copy of the trace.
        """
        sender = self._hive.send_signal
        operation = commit.operation
        if sender is None or operation is None or not operation.op:
            return
        operator = agent.case.brief.protocol.op(operation.op)
        if operator is None or operator.level is None:
            return
        container = Message.new(
            tag=self._hive.name,
            attributes={"case": agent.name, "coord": commit.coord, "op": operation.op},
            timestamp=True,
        ).with_content(commit.headline)
        signal = new_notify_signal(
            container,
            priority=_LEVEL_PRIORITY[operator.level],
            next=True,
            description=f"{agent.name} · {operation.op}",
        )
        try:
            sender(signal)
        except Exception:  # noqa: BLE001 — a signal that cannot be sent must not kill the loop
            self._hive.logger.debug("case %s: step signal dropped", agent.name, exc_info=True)


    async def _write_step(self, agent: DshCaseAgent, turn: _Turn) -> DshCaseCommit:
        case = agent.case
        operation = parse_operation(turn.text, case.brief.protocol)
        # The engine's own coordinate at the turn's end: the anchor a later `chat` asks from.
        # Without it, "ask this step" would silently mean "ask the session's current end".
        seq: int | None = None
        with contextlib.suppress(Exception):
            seq = (await agent.carrier.engine_session.anchor()).seq
        ref = case.branch.commit(
            message=turn.text,
            metadata={
                "operation": operation.model_dump(mode="json"),
                "session_ref": agent.carrier.session_id,
                "session_seq": seq,
                "usage": Usage(tokens=turn.tokens).model_dump(mode="json"),
            },
        )
        view = case.branch.get_commit(ref.seq)
        if view is None:  # pragma: no cover — a commit that just landed must be readable
            raise RuntimeError(f"case {case.name!r}: commit {ref.seq} is not readable")
        return DshCaseCommit(view)

    async def _loop(self, agent: DshCaseAgent, run: Run, first_message: str) -> None:
        case = agent.case
        deadline = (
            time.monotonic() + run.budget.seconds if run.budget.seconds is not None else None
        )
        used = 0
        try:
            await agent.carrier.send(
                Message.new(tag="kickoff").with_content(first_message), mode=MessageMode.enqueue
            )
            while True:
                timeout: float | None = None
                if deadline is not None:
                    timeout = deadline - time.monotonic()
                    if timeout <= 0:
                        run.stop = "exhausted"
                        break
                try:
                    turn = await asyncio.wait_for(agent._queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    run.stop = "exhausted"
                    break

                if not turn.text.strip():
                    # A turn that ended without an answer is not a step: nothing is written,
                    # and the loop stops rather than waiting for a turn that already happened.
                    run.stop = _no_answer_stop(turn.reason)
                    break

                commit = await self._write_step(agent, turn)
                used += turn.tokens
                _mirror(agent._scratch, case.tmp)
                agent._emit(commit)
                self._signal(agent, commit)

                operation = commit.operation
                if operation is None or operation.violation:
                    run.stop = "violation"
                    break
                if operation.next is Next.BREAK:
                    run.stop = operation.op or "break"
                    break
                if run.budget.tokens is not None and used >= run.budget.tokens:
                    run.stop = "exhausted"
                    break
                await agent.carrier.send(
                    Message.new(tag="continue").with_content(_CONTINUE), mode=MessageMode.enqueue
                )
        except asyncio.CancelledError:
            if not run.stop:
                run.stop = "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001 — the loop must close its run and say why
            run.stop = f"error: {exc}"
        finally:
            run.ended = _now()
            with contextlib.suppress(Exception):
                case.branch.commit(
                    message=f"run end: {run.stop or 'ended'}",
                    metatype="run.end",
                    metadata={"run": run.model_dump(mode="json")},
                )
            agent._running = False
            agent._run = None
            agent._task = None

    async def autopilot(self, request: AutopilotRequest) -> CaseAgent[str]:
        case = self._load(request.case_name)
        agent = self._agents.get(request.case_name)
        if agent is not None and agent.is_running():
            raise RuntimeError(f"case {request.case_name!r} is already running")
        reborn = agent is None
        if agent is None:
            agent = await self._reboot(case)
        try:
            first_run = not any(ref.metatype == "run.start" for ref in case.branch.commits())
            trigger = (
                f"begin: {case.name} — take the first step; one step per reply."
                if first_run
                else f"continue: {case.name} — pick up where you stopped; one step per reply."
            )
            first_message = trigger
            if reborn:
                # A resumed session keeps the real conversation; the reminder only marks the
                # boundary the model cannot see (the process restarted) and says where the trace
                # stopped.
                first_message = _render_reboot(
                    name=case.name,
                    last_step=self._last_step(case),
                    last_run=self._last_run(case),
                    scratch=agent._scratch,
                    trigger=trigger,
                )
            run = Run(started=_now(), budget=request.budget)
            case.branch.commit(
                message=f"{trigger} (rebuilt carrier)" if reborn else trigger,
                metatype="run.start",
                metadata={"run": run.model_dump(mode="json")},
            )
        except Exception:
            # A half-built autopilot must not leave a resumed session attached to nothing.
            if reborn:
                with contextlib.suppress(Exception):
                    await agent._close()
                self._agents.pop(case.name, None)
            raise
        agent._drain()
        agent._run = run
        agent._running = True
        agent._task = asyncio.create_task(self._loop(agent, run, first_message))
        return agent

    # -- stops ------------------------------------------------------------------------------- #

    async def pause(self, case_name: str, reason: str = "") -> None:
        agent = self._agents.get(case_name)
        if agent is None:
            raise NameError(f"case {case_name!r} has no carrier to pause")
        await self._stop_loop(agent, "paused")
        detail = reason.strip()
        reminder = "The issuer paused this case."
        if detail:
            reminder += f" Reason: {detail}"
        reminder += " The run has ended; do not start a turn until the next run begins."
        with contextlib.suppress(Exception):
            await agent.carrier.cancel(reminder)

    async def resolve(self, case_name: str, reason: str = "") -> None:
        case = self._load(case_name)
        agent = self._agents.get(case_name)
        if agent is not None:
            await self._retire(agent, reason=reason or "resolved")
        else:
            self._close_dangling_run(case)
            await self._archive_last_session(case)
        self._set_state(case, CaseState.resolved, reason)

    async def close(self, case_name: str, reason: str = "") -> None:
        case = self._load(case_name)
        agent = self._agents.get(case_name)
        if agent is not None:
            await self._retire(agent, reason=reason or "closed")
        else:
            self._close_dangling_run(case)
            await self._archive_last_session(case)
        self._set_state(case, CaseState.cancelled, reason)
        with contextlib.suppress(Exception):
            self._writable().archive_branch(case_name)
        self._cases.pop(case_name, None)

    # -- reading ----------------------------------------------------------------------------- #

    def read(self, case_name: str, commit_coord: str = "", limit: int = 10) -> list[CaseCommit]:
        case = self._load(case_name)
        if commit_coord:
            view = self._memento.resolve_commit(commit_coord)
            return [DshCaseCommit(view)] if view is not None else []
        return [DshCaseCommit(item) for item in case.branch.view(n=limit).latest]

    async def chat(self, case_name: str, commit_coord: str, question: str) -> str:
        """Dispatch one question about a step; the answer arrives as a signal.

        Returns a receipt, not an answer: a model call is seconds long, and a command that waits
        for it is a command that can time out for no reason the caller can see. The receipt names
        the exchange — the signal that carries the answer is tagged with the same id, so ``chat``
        and its result are one pair even when several are in flight.

        The commit carries the session that produced it, so the question is answered on that
        session's own context — same model, same history. A live carrier is asked directly; a
        stored one is replayed by the plugin at the anchored seq.
        """
        view = self._memento.resolve_commit(commit_coord)
        if view is None:
            raise NameError(f"no commit at {commit_coord!r}")
        session_ref = view.ref.metadata.get("session_ref")
        if not isinstance(session_ref, str) or not session_ref:
            raise ValueError(f"commit {commit_coord!r} was not produced by a carrier")
        seq = view.ref.metadata.get("session_seq")
        chat_id = f"chat-{uuid4().hex[:8]}"
        task = asyncio.create_task(
            self._answer(
                case_name=case_name,
                coord=commit_coord,
                chat_id=chat_id,
                session_ref=session_ref,
                seq=seq if isinstance(seq, int) else None,
                question=question,
            )
        )
        self._chats.add(task)
        task.add_done_callback(self._chats.discard)
        return chat_id

    async def _answer(
        self,
        *,
        case_name: str,
        coord: str,
        chat_id: str,
        session_ref: str,
        seq: int | None,
        question: str,
    ) -> None:
        """Run the question to completion, then deliver it — answer or failure, both as signals."""
        anchor = DshSessionAnchor(session_id=session_ref, seq=seq)
        prompt = _off_record_prompt(coord, question)
        try:
            agent = self._agents.get(case_name)
            if agent is not None and agent.carrier.session_id == session_ref:
                reply = await agent.carrier.engine_session.chat_off_record(
                    prompt, anchor=anchor, readonly=True
                )
            else:
                session = self._hive.connection.attach_session(session_ref, self._hive.logger)
                try:
                    reply = await session.chat_off_record(
                        prompt, anchor=anchor, readonly=True
                    )
                finally:
                    with contextlib.suppress(Exception):
                        await session.close()
            text = reply.text.strip()
            if not text and reply.tool_calls:
                # Off-record means nothing runs: a model that answers with a tool call has not
                # answered, and the caller must see what it asked for instead of a blank.
                asked = "; ".join(
                    f"{call.name}({call.arguments[:200]})" for call in reply.tool_calls
                )
                text = f"(the model asked to run a tool instead of answering: {asked})"
            elif not text:
                text = "(the model returned no text)"
        except Exception as exc:  # noqa: BLE001 — a failed question is a result, not a crash
            text = f"failed: {type(exc).__name__}: {exc}"
        self._chat_signal(case_name, coord, chat_id, text)

    def _chat_signal(self, case_name: str, coord: str, chat_id: str, text: str) -> None:
        """Deliver one answer, addressed back to the question that asked for it."""
        sender = self._hive.send_signal
        if sender is None:
            self._hive.logger.debug("case %s: no signal sender; chat %s dropped", case_name, chat_id)
            return
        container = Message.new(
            tag=self._hive.name,
            attributes={"case": case_name, "coord": coord, "chat": chat_id},
            timestamp=True,
        ).with_content(text)
        signal = new_notify_signal(
            container,
            priority=Priority.NOTICE,
            next=True,
            description=f"{case_name} · {chat_id}",
        )
        try:
            sender(signal)
        except Exception:  # noqa: BLE001 — a signal that cannot be sent must not kill the task
            self._hive.logger.debug("case %s: chat signal dropped", case_name, exc_info=True)

    # -- presentation ------------------------------------------------------------------------ #

    def as_channel(self) -> Channel | None:
        from .case_channel import new_cases_channel

        return new_cases_channel(self)


# --------------------------------------------------------------------------- #
# The place
# --------------------------------------------------------------------------- #


class DshCaseAgentHive(DshHive):
    """A dsh hive whose cases live in ``<root>/.hive/cases``.

    The engine home and the case store are one directory: ``.hive``. The store *is* the case
    collection — the roster is read from memento, never kept in memory.
    """

    def __init__(self, *args: Any, cases_root: str | Path, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cases_root = Path(cases_root)
        self._case_manager = DshCaseAgentManager(self, self._cases_root)

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            await super().__aexit__(exc_type, exc, tb)
        finally:
            # The case store's write block is the manager's, so it is released with the hive.
            self._case_manager.close_store()

    @property
    def memento(self) -> Memento:
        return self._case_manager.memento

    @property
    def cases(self) -> DshCaseAgentManager:
        return self._case_manager
