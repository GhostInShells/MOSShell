"""Engrams — long-lived governance fields of directories: ego writes, zero-context reads.

An engram is a directory the ghost keeps governing for the long term (journal, people,
existence, skills, cap ...). The directory's own files (``GROUND.md`` / ``AGENTS.md`` and what
they cite) are the truth; the engram line in the ``engram`` memento owner is only the ledger of
updates. The line is local append-only state — it is **not** committed to git (its backup is a
physical compressed backup, not a repo that rewrites the same file forever).

Address: the directory itself. The branch name is derived from the path relative to its home
(``scope.branch_name``), so re-opening the same directory always lands on the same line, and a
copied project or moved ghost home keeps the same address.

Two verbs, two different context contracts:

- ``read(path, question)`` — a **zero-context** session: fresh conversation (no ego prefix),
  read-only, cwd = the directory, its ground rendered as the opening face. It answers from the
  directory and returns only its final answer; it writes nothing.
- ``write(path, text__=claim, anchor=None)`` — an **ego-projected** session: by default it forks
  the ego's next step edge, so the writer carries the ego's authorization and context; an
  explicit ``owner/coord`` anchor forks another anchor, ``""`` starts fresh. It is writable only
  under the directory (claimed through the workspace arbiter for the run) and its final answer
  is composed into the engram line as the update record.

An engram is opened with a description — the governance expectation is part of it (e.g.
"journal — ego writes its own body only").
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field

from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.deepseek_harness.v0_2_0 import (
    DshConnection,
    DshSessionAnchor,
    DshSessionRef,
)
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.blueprint import (
    EmanationInfo,
    EmanationLoop,
    EmanationLoopState,
    EmanationMeta,
    EmanationModule,
    EmanationOutput,
    EmanationSession,
    catalog_brief,
    settle_session,
)
from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule
from ghoshell_moss.ghosts.dolores.emanation.scope import (
    branch_name,
    home_write_guard,
    normalize_scope,
    scope_metadata,
)
from ghoshell_moss.ghosts.dolores.emanation.workspace import (
    WorkspaceArbiter,
    WorkspaceClaim,
    WorkspaceOccupiedError,
)
from ghoshell_moss.ghosts.dolores.mementos import (
    DoloresMementoManager,
    MementoControl,
)
from ghoshell_moss.ghosts.dolores.mementos.anchor import CommitAnchor
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_moss.ghosts.dolores._ego import EgoState

__all__ = [
    "DEFAULT_FIELD_PATHS",
    "ENGRAM_OWNER",
    "EngramEmanation",
    "EngramLoop",
    "EngramModule",
    "compose_engram_note",
    "engram_name",
]

ENGRAM_OWNER = "engram"
"""Memento owner of every engram ledger; the branch is named by the directory address."""

DEFAULT_FIELD_PATHS: tuple[str, ...] = (
    "people",
    "world",
)
"""The fields whose updates want a ledger — opened at boot when the directory exists.

Not every directory: only the ones that grow without bound, get looked up again, and whose
writes should leave a trace. The description comes from the directory's own `GROUND.md`
frontmatter, so the governance rule is written once, in the field.
"""


def _ground_description(directory: Path) -> str:
    """The directory's own one-line description — its `GROUND.md` frontmatter `description`."""
    try:
        text = (directory / "GROUND.md").read_text(encoding="utf-8")
    except OSError:
        return ""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return ""
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("description:"):
            return line[len("description:"):].strip().strip("'\"")
    return ""


VERBS = ("read", "write")
"""The two verbs — zero-context read and ego-projected write."""


def _one_line(text: str, limit: int = 120) -> str:
    return " ".join((text or "").split())[:limit]


def engram_name(target: Path, project_home: Path, ghost_home: Path | None = None) -> str:
    """The engram's stable address — the directory's line name under the ``engram`` owner."""
    return branch_name(ENGRAM_OWNER, target, project_home, ghost_home)


def compose_engram_note(
        verb: str,
        claim: str,
        answer: str,
        *,
        path: str,
        ego_coord: str = "",
) -> str:
    """The runtime-composed update record: origin, claim, path, final answer."""
    origin = f"ego/{ego_coord}" if ego_coord else "ego"
    text = f"{verb}({origin}): {claim.strip()}"
    text += f"\npath: {path}"
    text += f"\n\nanswer: {answer.strip()}"
    return text


# ── the loop ─────────────────────────────────────────────────────────────────


class EngramLoop(EmanationLoop):
    """One engram session: a zero-context read or an ego-projected write, both one-shot."""

    def __init__(
            self,
            *,
            info: EmanationInfo,
            verb: str,
            engram: str,
            path: Path,
            description: str,
            text: str,
            project_home: Path,
            ego_coord: str = "",
            fork_anchor: DshSessionAnchor | None = None,
            wait_ego_edge: bool = False,
            claim_handle: WorkspaceClaim | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        if verb not in VERBS:
            raise ValueError(f"engram verb must be one of {VERBS}, got {verb!r}")
        self._info = info
        self._verb = verb
        self._engram = engram
        self._path = Path(path)
        self._description = description
        self._text = (text or "").strip()
        self._project_home = Path(project_home)
        self._ego_coord = (ego_coord or "").strip()
        self._fork_anchor = fork_anchor
        self._wait_ego_edge = wait_ego_edge
        self._claim_handle = claim_handle
        self._logger = logger or logging.getLogger("moss.emanation.engram")
        super().__init__(ttl=1.0)
        self._run_id = f"{info.unique_name}#{uuid.uuid4().hex[:8]}"
        self._session: EmanationSession | None = None
        self._closed = False

    # ── identity ─────────────────────────────────────────────────────────────

    @property
    def id(self) -> str:
        return self._run_id

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def verb(self) -> str:
        return self._verb

    @property
    def engram(self) -> str:
        return self._engram

    @property
    def path(self) -> Path:
        return self._path

    @property
    def wait_ego_edge(self) -> bool:
        """Public-internal: a default write takes its fork anchor from the ego's next step."""
        return self._wait_ego_edge

    @property
    def session(self) -> EmanationSession:
        if self._session is None:
            raise AttributeError(f"{self.unique_name} has no open session")
        return self._session

    def state_notice(self) -> str:
        if self._closed:
            return ""
        return "running"

    def validate_against(self, module: EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")
        if not isinstance(module, EngramModule):
            raise TypeError("an engram loop runs only in an engram module")

    # ── the one-shot run ─────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, EngramModule):
            raise TypeError("an engram loop runs only in an engram module")
        # read: zero context — always fresh. write: ego edge by default, else the given anchor.
        if self._verb == "read":
            fork = None
        elif self._wait_ego_edge:
            fork = anchor
        else:
            fork = self._fork_anchor
        writable = self._path if self._verb == "write" else None
        session = await module.new_emanation_session(
            name=self._info.name,
            description=self._info.description,
            position_paragraphs=self._position_paragraphs(),
            anchor=fork,
            cwd=self._path,
            writable=writable,
            workspace=None,
            main_commands=None,
            channels=[],
            minimal=False,
        )
        self._session = session
        try:
            async with session:
                try:
                    result = await session.steer([self._claim_message()])
                    answer = (result.final_response or "").strip()
                    if not answer:
                        answer = "(no final answer returned)"
                    coord = ""
                    if self._verb == "write":
                        coord = await self._compose_commit(module, answer)
                    output(self._answer_output(answer, coord))
                finally:
                    await settle_session(session, label=f"engram {self._verb}")
        finally:
            if self._claim_handle is not None:
                self._claim_handle.release()
                self._claim_handle = None
            self._closed = True
            self._session = None

    def _claim_message(self) -> Message:
        return Message.new(
            tag="engram_claim",
            attributes={"verb": self._verb, "engram": self._engram, "path": str(self._path)},
        ).with_content(self._text)

    def _answer_output(self, answer: str, coord: str) -> EmanationOutput:
        attributes = {"verb": self._verb, "engram": self._engram, "path": str(self._path)}
        if coord:
            attributes["coord"] = coord
        return self.new_output(
            EmanationLoopState.progress,
            Message.new(tag="engram_answer", attributes=attributes).with_content(answer),
        )

    async def _compose_commit(self, module: "EngramModule", answer: str) -> str:
        """Record the update on the engram line; return its coordinate."""
        session = self._session
        if session is None:
            return ""
        try:
            anchor = await session.to_anchor()
            ref = DshSessionRef(
                session_id=anchor.session_id,
                start_turn=0,
                end_turn=anchor.turn or 0,
                end_seq=anchor.seq,
            )
            control = module.control_for(self._engram)
            note = compose_engram_note(
                self._verb,
                self._text,
                answer,
                path=str(self._path),
                ego_coord=self._ego_coord,
            )
            metadata: dict[str, Any] = {
                "engram": {
                    "verb": self._verb,
                    "name": self._engram,
                    "path": str(self._path),
                },
            }
            written = await control.commit(note, op="", anchor=ref, metadata=metadata)
            if written is None:
                return ""
            index = await control.branch_index()
            return f"{index}-{written.seq}" if index is not None else f"?-{written.seq}"
        except Exception:
            self._logger.warning(
                "engram: composing the record failed for %s", self.unique_name, exc_info=True,
            )
            return ""

    def _position_paragraphs(self) -> list[str]:
        if self._verb == "read":
            return [
                (
                    f"Engram read — a zero-context recall on `{self._path}` (engram "
                    f"`{self._engram}`). This session opened fresh with no ego conversation "
                    "and carries a read-only marker: do not modify files. The directory's own "
                    "files (GROUND.md and what it cites) are the truth; answer the question in "
                    "the input from what you can read there. Finish with your final answer as "
                    "your last message — the runtime returns only that answer and records "
                    "nothing on the line."
                ),
            ]
        return [
            (
                f"Engram write — an update to `{self._engram}` at `{self._path}`. This session "
                "forks the ego's own context (or an explicit anchor), so it carries the ego's "
                "authorization to change this directory's long-term knowledge. Assigned "
                f"workspace: `{self._path}` — keep your writes there by convention; reads reach "
                "the whole project. Finish with your final answer — the runtime records it on "
                "the engram line as the update record (ego coord + claim + path + answer) and "
                "returns only that answer; do not commit yourself."
            ),
            (
                f"Assigned workspace: `{self._path}` — keep your writes there. "
                f"Governance note: {self._description}"
            ),
        ]


# ── the module ───────────────────────────────────────────────────────────────


class EngramModule(AbsEmanationModule[EngramLoop]):
    """The engram kind's custody: the field registry (its lines), claims, and one-shot runs."""

    def __init__(
            self,
            *,
            meta: EmanationMeta,
            connection: DshConnection,
            context: DoloresContext,
            mementos: DoloresMementoManager,
            arbiter: WorkspaceArbiter,
            ego_state: "EgoState | None" = None,
            container: object | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(
            meta=meta, connection=connection, context=context, logger=logger,
            container=container,
        )
        self._mementos = mementos
        self._arbiter = arbiter
        self._ego_state = ego_state
        self._owner_memento = None
        self._claims: dict[str, WorkspaceClaim] = {}
        self._seq = 0
        # The in-memory field index — built once at `_open`, kept by `open_engram`. `brief`
        # reads it, never the memento: the catalog hint is evaluated on every refresh.
        self._fields: dict[str, str] = {}

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def _open(self) -> None:
        owner = self._mementos.get(ENGRAM_OWNER, or_create=True)
        await owner.__aenter__()
        self._owner_memento = owner
        await self._load_field_index()
        await self._open_default_fields()

    async def _open_default_fields(self) -> None:
        """Open the ghost home's governance fields the directory exists for.

        Idempotent: a field already on the line keeps its description; a directory that does
        not exist is skipped (a fresh ghost home has only what its seed shipped).
        """
        ghost_home = self._ctx.ghost_home
        if ghost_home is None:
            return
        project_home = Path(self._ctx.project_home)
        for relative in DEFAULT_FIELD_PATHS:
            target = Path(ghost_home) / relative
            if not target.is_dir():
                continue
            name = engram_name(target, project_home, Path(ghost_home))
            if name in self._fields:
                continue
            description = _ground_description(target) or f"{relative} — ghost home field"
            control = self.control_for(name)
            branch = await control.ensure_branch(
                description=description,
                metatype="engram",
                metadata=scope_metadata(target, project_home, Path(ghost_home)),
            )
            self._fields[name] = description
            index = getattr(branch, "index", None)
            self._logger.info(
                "engram: opened default field %s (#%s)", name, index if index is not None else "?",
            )

    async def _load_field_index(self) -> None:
        """Build the in-memory field index once, at open — the one catalog read."""
        memento = self._owner_memento
        if memento is None:
            return
        index: dict[str, str] = {}
        try:
            _, rows = await memento.alist_branch_catalog(limit=None)
        except Exception:
            self._logger.warning("engram: cannot scan the field catalog at open", exc_info=True)
            rows = []
        for _, ref, active in rows:
            if active:
                index[ref.name] = ref.description or ""
        self._fields = index

    async def _close(self) -> None:
        for name in list(self._claims):
            claim = self._claims.pop(name)
            claim.release()
        self._fields.clear()
        owner, self._owner_memento = self._owner_memento, None
        if owner is not None:
            await owner.__aexit__(None, None, None)

    @property
    def connection(self) -> DshConnection:
        return self._connection

    @property
    def context(self) -> DoloresContext:
        return self._ctx

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    @property
    def mementos(self) -> DoloresMementoManager:
        return self._mementos

    @property
    def arbiter(self) -> WorkspaceArbiter:
        return self._arbiter

    def control_for(self, name: str) -> MementoControl:
        return self._mementos.control(
            ENGRAM_OWNER, name, or_create=True, logger=self._logger,
        )

    # ── claims ───────────────────────────────────────────────────────────────

    def _reconcile_claims(self) -> None:
        alive = set(self._running_loops) | set(self._pending_loops)
        for name in list(self._claims):
            if name not in alive:
                claim = self._claims.pop(name)
                claim.release()

    async def tick(self, anchor: DshSessionAnchor) -> int:
        started = await super().tick(anchor)
        self._reconcile_claims()
        return started

    async def stop(self, name: str, reason: str = "") -> str:
        receipt = await super().stop(name, reason)
        self._reconcile_claims()
        return receipt

    async def stop_all(self, reason: str = "") -> str:
        receipt = await super().stop_all(reason)
        self._reconcile_claims()
        return receipt

    def live_for(self, name: str) -> EngramLoop | None:
        for bucket in (self._running_loops, self._pending_loops):
            loop = bucket.get(name)
            if isinstance(loop, EngramLoop):
                return loop
        return None

    # ── path rules ───────────────────────────────────────────────────────────

    def _resolve(self, raw: str) -> tuple[Path | None, str]:
        """Resolve and validate an engram directory; ``(None, error)`` on refusal."""
        text = (raw or "").strip()
        if not text:
            return None, "[engram] path must not be empty"
        try:
            target = normalize_scope(text, self._ctx.project_home)
        except ValueError as error:
            return None, f"[engram] {error}"
        project_root = Path(self._ctx.project_home).resolve()
        ghost_root = (
            Path(self._ctx.ghost_home).resolve() if self._ctx.ghost_home is not None else None
        )
        inside = target.is_relative_to(project_root) or (
            ghost_root is not None and target.is_relative_to(ghost_root)
        )
        if not inside:
            return None, (
                f"[engram] an engram directory must be inside the project home or the ghost "
                f"home (got {target})"
            )
        guarded = home_write_guard(target, project_root, ghost_root)
        if guarded is not None:
            return None, f"[engram] {guarded}"
        if not target.exists():
            return None, f"[engram] directory does not exist: {target}"
        if not target.is_dir():
            return None, f"[engram] not a directory: {target}"
        return target, ""

    def brief(self) -> str:
        """Opened fields and the newest few — from the memory index, never the memento."""
        clause = catalog_brief(list(self._fields.keys()), "field")
        return " · ".join(part for part in (self.live_brief(), clause) if part)

    async def _field(self, target: Path) -> tuple[str, str, MementoControl] | None:
        """An open engram at ``target`` — ``(name, description, control)``; None if unopened."""
        name = engram_name(target, self._ctx.project_home, self._ctx.ghost_home)
        memento = self._mementos.get(ENGRAM_OWNER, or_create=True)
        branch = await memento.aget_branch(name, archived=False)
        if branch is None:
            return None
        try:
            description = branch.meta().description or name
        except Exception:
            description = name
        return name, description, self.control_for(name)

    # ── the verbs ────────────────────────────────────────────────────────────

    async def open_engram(self, path: str, description: str = "") -> str:
        target, error = self._resolve(path)
        if error:
            return error
        name = engram_name(target, self._ctx.project_home, self._ctx.ghost_home)
        desc = (description or "").strip()
        memento = self._mementos.get(ENGRAM_OWNER, or_create=True)
        existing = await memento.aget_branch(name, archived=False)
        if existing is None and not desc:
            return (
                "[engram] open needs a description — what this field is and its write rule "
                "(e.g. `journal — the ego's own body writes`)"
            )
        control = self.control_for(name)
        branch = await control.ensure_branch(
            description=desc or name,
            metatype="engram",
            metadata=scope_metadata(target, self._ctx.project_home, self._ctx.ghost_home),
        )
        self._fields[name] = desc or branch.meta().description or name
        index = getattr(branch, "index", None)
        state = "opened" if existing is None else "already open"
        return (
            f"[engram] `{name}` {state} on `{target}` — line "
            f"#{index if index is not None else '?'}, {desc or branch.meta().description}"
        )

    async def read(self, path: str, question: str) -> str:
        target, error = self._resolve(path)
        if error:
            return error
        text = (question or "").strip()
        if not text:
            return "[engram] read needs a question"
        field = await self._field(target)
        if field is None:
            return (
                f"[engram] no engram at `{target}` — call `open(path, description)` first"
            )
        name, description, _ = field
        loop_name = self._next_name("read")
        info = self.meta.new_info(loop_name, description=f"engram read: {_one_line(text, 80)}")
        loop = EngramLoop(
            info=info,
            verb="read",
            engram=name,
            path=target,
            description=description,
            text=text,
            project_home=self._ctx.project_home,
            logger=self._logger,
        )
        try:
            receipt = await self.add(loop)
        except Exception as error:
            return f"[engram] could not start the read: {error}"
        return f"[engram] {receipt}; engram `{name}`; path `{target}`"

    async def write(self, path: str, text: str, anchor: str | None = None) -> str:
        target, error = self._resolve(path)
        if error:
            return error
        claim_text = (text or "").strip()
        if not claim_text:
            return "[engram] write needs a text — what this update is for"
        field = await self._field(target)
        if field is None:
            return (
                f"[engram] no engram at `{target}` — call `open(path, description)` first"
            )
        name, description, control = field
        fork_anchor: DshSessionAnchor | None = None
        wait_ego_edge = False
        if anchor is None:
            wait_ego_edge = True
        elif anchor != "":
            try:
                view = await control.resolve_anchor(anchor)
            except FileNotFoundError as error:
                return f"[engram] anchor `{anchor}` does not resolve: {error}"
            if view is None:
                return f"[engram] anchor `{anchor}` does not resolve to a memento commit"
            commit_anchor = CommitAnchor.of(view)
            if commit_anchor is None:
                return f"[engram] commit `{anchor}` carries no session anchor"
            fork_anchor = commit_anchor.session_anchor()
        loop_name = self._next_name("write")
        holder = f"{self.meta.kind()}/{loop_name}"
        try:
            claim = self._arbiter.claim(holder, target)
        except WorkspaceOccupiedError as error:
            return f"[engram] {error}"
        info = self.meta.new_info(
            loop_name, description=f"engram write: {_one_line(claim_text, 80)}",
        )
        loop = EngramLoop(
            info=info,
            verb="write",
            engram=name,
            path=target,
            description=description,
            text=claim_text,
            project_home=self._ctx.project_home,
            ego_coord=await self._ego_coord(),
            fork_anchor=fork_anchor,
            wait_ego_edge=wait_ego_edge,
            claim_handle=claim,
            logger=self._logger,
        )
        try:
            receipt = await self.add(loop)
        except Exception as error:
            claim.release()
            return f"[engram] could not start the write: {error}"
        self._claims[loop_name] = claim
        return f"[engram] {receipt}; engram `{name}`; path `{target}`"

    def _next_name(self, verb: str) -> str:
        while True:
            self._seq += 1
            name = f"{verb}-{self._seq}"
            if self.live_for(name) is None:
                return name

    async def _ego_coord(self) -> str:
        """The ego's latest memento coordinate at the moment the write is issued."""
        state = self._ego_state
        branch_name = getattr(state, "branch", None) if state is not None else None
        if not branch_name:
            return ""
        try:
            from ghoshell_moss.ghosts.dolores.mementos import EGO_OWNER

            memento = self._mementos.get(EGO_OWNER, or_create=False)
            branch = await memento.aget_branch(branch_name)
            if branch is None:
                return ""
            commits = await branch.acommits()
            if not commits:
                return ""
            return f"{branch.index}-{commits[-1].seq}"
        except Exception:
            return ""

    async def describe_engrams(self, limit: int = 12) -> str:
        memento = self._mementos.get(ENGRAM_OWNER, or_create=True)
        total, rows = await memento.alist_branch_catalog(limit=None)
        if not rows:
            return "no engram yet — call `open(path, description)` on a directory"
        if limit and limit > 0 and len(rows) > limit:
            rows = rows[-limit:]
        lines = [f"engrams (owner `{ENGRAM_OWNER}`) — {total} field(s):"]
        for index, ref, active in rows:
            branch = await memento.aget_branch_by_index(index)
            workspace = ""
            description = ref.description or ""
            coord = ""
            try:
                if branch is not None:
                    meta = branch.meta()
                    workspace = str((meta.metadata or {}).get("workspace", ""))
                    description = meta.description or description
                    commits = await branch.acommits()
                    if commits:
                        coord = f"{index}-{commits[-1].seq}"
            except Exception:
                pass
            state = "open" if active else "archived"
            row = f"  {state}  {ref.name} · path {workspace or '?'} · {description}"
            if coord:
                row += f" · last {coord}"
            lines.append(row)
        return "\n".join(lines)

    # ── the channel ──────────────────────────────────────────────────────────

    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        @channel.build.command(always_observe=True)
        async def open(path: str, description: str = "") -> str:
            """Open an engram on an existing directory — a long-lived governance field.

            Registers the directory's stable address (derived from its path relative to home);
            re-opening the same directory lands on the same line. `description` carries the
            governance expectation — what this field is and its write rule (e.g. `journal —
            the ego's own body writes`); required the first time. The directory's files are the
            truth; the engram line records the updates locally (not committed to git).

            :param path: the existing directory (inside the project home or the ghost home;
                never a home root).
            :param description: one line on what this field is and how it must be written.
            """
            return await self.open_engram(path, description)

        @channel.build.command(always_observe=True)
        async def read(path: str, text__: str = "") -> str:
            """Zero-context read — ask the engram's directory a question.

            Opens a fresh zero-context session marked read-only with no ego context, cwd = the
            directory and its GROUND.md as the opening face, then returns only its final
            answer later as one `engram_answer` output. Nothing is written and nothing is
            recorded on the line.
            Requires the engram to be opened first.

            :param path: the engram's directory.
            :param text__: the question to answer from the directory's facts.
            """
            return await self.read(path, text__)

        @channel.build.command(always_observe=True)
        async def write(path: str, text__: str = "", anchor: str | None = None) -> str:
            """Ego-projected write — update an engram's directory; returns the answer later.

            The session forks YOUR next step edge by default, so the writer carries your
            authorization and context. Pass `anchor` (`owner/coord`) to fork another memento
            anchor instead, or `""` for a fresh session. It may write only inside the
            directory (claimed through the workspace arbiter for the run); the runtime composes
            its final answer into the update record on the engram line and returns one
            `engram_answer` output. Requires the engram to be opened first.

            :param path: the engram's directory.
            :param text__: the update — what to change and why.
            :param anchor: optional fork anchor `owner/coord`; empty = fresh; omitted = ego edge.
            """
            return await self.write(path, text__, anchor)

        @channel.build.command(always_observe=True)
        async def meta(limit: int = 12) -> str:
            """List every opened engram — address, directory, description and last update.

            :param limit: at most how many newest fields to list.
            """
            return await self.describe_engrams(limit)

        return channel


# ── the declaration ──────────────────────────────────────────────────────────


class EngramEmanation(EmanationMeta):
    """Long-lived directory governance: ego writes, zero-context reads."""

    default_child: bool = Field(
        default=True,
        description="Load this kind at boot and keep its channel in the default child set.",
    )
    description: str = Field(
        default=(
            "A governance field for a long-lived knowledge directory: an ego-forked emanation "
            "writes, a zero-context emanation reads, and the update trail stays on the line; "
            "use with routines for upkeep."
        ),
        description="Why/when the ego should use this kind.",
    )
    ego_instruction: str = Field(
        default=(
            "## Engram (long-lived directory governance)\n"
            "\n"
            "An engram is a directory the ghost governs for the long term (journal, people, "
            "existence, skills, cap ...). `open(path, description)` registers an existing "
            "directory; the description carries the governance rule (e.g. journal is written "
            "by the ego's own body). The address is derived from the path relative to home, "
            "so re-opening the same directory lands on the same line.\n"
            "\n"
            "`read(path, question)` is a zero-context read: a fresh session marked read-only "
            "(no ego prefix), cwd = the directory, its GROUND.md rendered as the opening face; "
            "it returns only its final answer as one `engram_answer` output and records "
            "nothing. `write(path, text__=update, anchor=...)` is an ego-projected write: by "
            "default it forks your next step edge (so the writer carries your authorization "
            "and context); `owner/coord` forks that anchor, `\"\"` starts fresh. Its assigned "
            "workspace is the directory, and its final answer becomes the update record on "
            "the engram line. `meta(limit=12)` lists the fields.\n"
            "\n"
            "Use engrams for long-lived shared facts (the old superego's fields): write "
            "through them instead of editing the directory ad hoc, and read through them "
            "instead of assuming your own context speaks for the field. The directory files "
            "ship as usual; the engram line is local append-only state and is NOT committed "
            "to git."
        ),
        description="How to use this kind's channel.",
    )

    def factory(self, container) -> EngramModule:
        from ghoshell_moss.contracts.logger import get_moss_logger
        from ghoshell_moss.ghosts.dolores._ego import EgoState

        arbiter = container.get(WorkspaceArbiter)
        if arbiter is None:
            arbiter = WorkspaceArbiter()
        return EngramModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
            mementos=container.force_fetch(DoloresMementoManager),
            arbiter=arbiter,
            ego_state=container.get(EgoState),
            container=container,
            logger=get_moss_logger(),
        )


engram = EngramEmanation()
