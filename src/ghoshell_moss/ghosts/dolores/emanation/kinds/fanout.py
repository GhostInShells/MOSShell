"""Fanout — one-shot parallel work, replacing beside.

The lightweight tier of the emanation system. A fanout run is a single dispatch from the
ego: it inherits the ego's context at the issuing step edge, works alone, commits one
composed record, archives, and returns only its final answer. There is no follow-up, no
inbox, no collaboration, no room, no channelled body — a handler may not talk back to the
ego while it runs.

Two verbs, one shape:

- ``think(claim)`` — a lossy side pre-thought for a time-short main track. Read-only in
  the project home; the ego already holds the key context, and the process need not return.
- ``work(claim, path)`` — a small parallel write. The path is required, writable, and
  claimed exclusively for the run; reads reach the whole project, and the typical case is
  writing a handful of files in parallel after the ego has already done the reading.

The runtime composes the commit (the session never calls commit): ego coordinate, claim,
final answer; ``work`` adds its workpath. It lands on the ``fanout`` owner's branch named
by the verb, for later replay. The target epoch is minimal — session-position plus the
body's own empty facade baseline: no memento, no messagebox, no workspace ground. The fork
still inherits the ego's full prefix; that is intentional (~1/50 of the context) because
uncompressed context is the design motivation.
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
    settle_session,
)
from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule
from ghoshell_moss.ghosts.dolores.emanation.scope import home_write_guard, normalize_scope, slug
from ghoshell_moss.ghosts.dolores.emanation.workspace import (
    WorkspaceArbiter,
    WorkspaceClaim,
    WorkspaceOccupiedError,
)
from ghoshell_moss.ghosts.dolores.mementos import (
    EGO_OWNER,
    DoloresMementoManager,
    MementoControl,
)
from ghoshell_moss.message import Message

if TYPE_CHECKING:
    from ghoshell_moss.ghosts.dolores._ego import EgoState

__all__ = [
    "FANOUT_OWNER",
    "FanoutEmanation",
    "FanoutLoop",
    "FanoutModule",
    "compose_fanout_note",
    "fanout",
]

FANOUT_OWNER = "fanout"
"""Memento owner of every fanout record; the branch is named by the verb."""

VERBS = ("think", "work")
"""The two one-shot verbs; each is also a branch name under the fanout owner."""

_NAME_LIMIT = 48


def _one_line(text: str, limit: int = 120) -> str:
    return " ".join((text or "").split())[:limit]


def compose_fanout_note(
        verb: str,
        claim: str,
        answer: str,
        *,
        ego_coord: str = "",
        workpath: str = "",
) -> str:
    """The runtime-composed commit note: ego coord, claim, final answer (+ workpath).

    The session never calls commit; this is the whole replay record. A one-line title carries
    the verb and where in the ego it came from, then the claim, the work path when present,
    and the final answer.
    """
    origin = f"ego/{ego_coord}" if ego_coord else "ego"
    text = f"{verb}({origin}): {claim.strip()}"
    if workpath:
        text += f"\nworkpath: {workpath}"
    text += f"\n\nanswer: {answer.strip()}"
    return text


# ── the loop ─────────────────────────────────────────────────────────────────


class FanoutLoop(EmanationLoop):
    """One fanout run: one verb, one claim, one answer, one composed commit."""

    def __init__(
            self,
            *,
            info: EmanationInfo,
            verb: str,
            claim: str,
            project_home: Path,
            ego_coord: str = "",
            workpath: Path | None = None,
            claim_handle: WorkspaceClaim | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        if verb not in VERBS:
            raise ValueError(f"fanout verb must be one of {VERBS}, got {verb!r}")
        self._info = info
        self._verb = verb
        self._claim_text = (claim or "").strip()
        self._project_home = Path(project_home)
        self._ego_coord = (ego_coord or "").strip()
        self._workpath = Path(workpath) if workpath is not None else None
        self._claim_handle = claim_handle
        self._logger = logger or logging.getLogger("moss.emanation.fanout")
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
    def ego_coord(self) -> str:
        return self._ego_coord

    @property
    def workpath(self) -> Path | None:
        return self._workpath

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
        if not isinstance(module, FanoutModule):
            raise TypeError("a fanout loop runs only in a fanout module")

    # ── the one-shot run ─────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, FanoutModule):
            raise TypeError("a fanout loop runs only in a fanout module")
        session = await module.new_emanation_session(
            name=self._info.name,
            description=self._info.description,
            position_paragraphs=self._position_paragraphs(),
            anchor=anchor,
            # think: None -> read-only, cwd = project home. work: the claimed writable path.
            writable=self._workpath,
            # Never attach to a dsh workspace: fanout sessions stay ungrouped.
            workspace=None,
            main_commands=None,
            channels=[],
            epoch_context=None,
            epoch_refreshers=None,
            minimal=True,
        )
        self._session = session
        try:
            async with session:
                try:
                    result = await session.steer([self._claim_message()])
                    answer = (result.final_response or "").strip()
                    if not answer:
                        answer = "(no final answer returned)"
                    coord = await self._compose_commit(module, answer)
                    output(self._answer_output(answer, coord))
                finally:
                    await settle_session(session, label=f"fanout {self._verb}")
        finally:
            if self._claim_handle is not None:
                self._claim_handle.release()
                self._claim_handle = None
            self._closed = True
            self._session = None

    def _claim_message(self) -> Message:
        return Message.new(
            tag="fanout_claim", attributes={"verb": self._verb},
        ).with_content(self._claim_text)

    def _answer_output(self, answer: str, coord: str) -> EmanationOutput:
        attributes = {"verb": self._verb}
        if coord:
            attributes["coord"] = coord
        return self.new_output(
            EmanationLoopState.progress,
            Message.new(tag="fanout_answer", attributes=attributes).with_content(answer),
        )

    async def _compose_commit(self, module: "FanoutModule", answer: str) -> str:
        """Write the runtime-composed record on the verb branch; return its coordinate."""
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
            control = module.control_for(self._verb)
            note = compose_fanout_note(
                self._verb,
                self._claim_text,
                answer,
                ego_coord=self._ego_coord,
                workpath=str(self._workpath) if self._workpath is not None else "",
            )
            metadata: dict[str, Any] = {
                "fanout": {
                    "verb": self._verb,
                    "name": self._info.name,
                    "ego_coord": self._ego_coord,
                },
            }
            if self._workpath is not None:
                metadata["fanout"]["workpath"] = str(self._workpath)
            # No op prefix: the composed title itself is `verb(ego/coord): claim`, which the
            # commit-message reader parses as op/target/content on its own.
            written = await control.commit(
                note, op="", anchor=ref, metadata=metadata,
            )
            if written is None:
                return ""
            index = await control.branch_index()
            return f"{index}-{written.seq}" if index is not None else f"?-{written.seq}"
        except Exception:
            self._logger.warning(
                "fanout: composing the record failed for %s", self.unique_name, exc_info=True,
            )
            return ""

    # ── the words ────────────────────────────────────────────────────────────

    def _position_paragraphs(self) -> list[str]:
        paragraphs = [
            (
                "Fanout one-shot: this session was dispatched once by the ego and runs alone — "
                "no follow-up, no inbox, no collaboration, no extra channel or memento is "
                "mounted. This is one-shot: answer the claim in the input and finish with your "
                "final answer as your last message — no tool call is needed to close. You "
                "cannot commit; the runtime records your final answer directly as the commit "
                "on the fanout/<verb> branch and returns only that answer to the ego."
            ),
        ]
        if self._verb == "think":
            paragraphs.append(
                "Read-only marker: this run writes no files — reading is allowed, modifying is "
                "not. This is a lossy side pre-thought — the ego reads only your final answer, "
                "and you do not replace its own thinking."
            )
        else:
            where = self._workpath if self._workpath is not None else "<unset>"
            paragraphs.append(
                f"Assigned workspace: `{where}` — the same path session position reports as "
                "cwd; keep your writes there (a convention, the session runs with the ego's "
                "permissions; reads reach the whole project). The path is claimed exclusively "
                "for this run and released when it ends. Do not repeat the path in your task "
                "unless you need it: session position already carries it (use the absolute path "
                "when you do)."
            )
        return paragraphs


# ── the module ───────────────────────────────────────────────────────────────


class FanoutModule(AbsEmanationModule[FanoutLoop]):
    """The fanout kind's custody: verb branches, workspace claims, and one-shot runs."""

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

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def _open(self) -> None:
        owner = self._mementos.get(FANOUT_OWNER, or_create=True)
        await owner.__aenter__()
        self._owner_memento = owner
        for verb in VERBS:
            control = self.control_for(verb)
            await control.ensure_branch(
                description=f"fanout {verb} — runtime-composed one-shot records",
                metatype="fanout",
                metadata={"scope_root": FANOUT_OWNER, "scope_key": verb},
            )

    async def _close(self) -> None:
        for name in list(self._claims):
            claim = self._claims.pop(name)
            claim.release()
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

    def control_for(self, verb: str) -> MementoControl:
        return self._mementos.control(
            FANOUT_OWNER, verb, or_create=True, logger=self._logger,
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

    def live_for(self, name: str) -> FanoutLoop | None:
        for bucket in (self._running_loops, self._pending_loops):
            loop = bucket.get(name)
            if isinstance(loop, FanoutLoop):
                return loop
        return None

    # ── the verbs ────────────────────────────────────────────────────────────

    def _next_name(self, verb: str) -> str:
        while True:
            self._seq += 1
            name = f"{verb}-{self._seq}"
            if self.live_for(name) is None:
                return name

    async def _ego_coord(self) -> str:
        """The ego's latest memento coordinate at the moment the claim is issued."""
        state = self._ego_state
        branch_name = getattr(state, "branch", None) if state is not None else None
        if not branch_name:
            return ""
        try:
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

    async def think(self, claim: str) -> str:
        text = (claim or "").strip()
        if not text:
            return "[fanout] think needs a claim"
        name = self._next_name("think")
        info = self.meta.new_info(name, description=f"fanout think: {_one_line(text, 80)}")
        loop = FanoutLoop(
            info=info,
            verb="think",
            claim=text,
            project_home=self._ctx.project_home,
            ego_coord=await self._ego_coord(),
            logger=self._logger,
        )
        try:
            receipt = await self.add(loop)
        except Exception as error:
            return f"[fanout] could not start `{name}`: {error}"
        return f"[fanout] {receipt}"

    async def work(self, claim: str, path: str) -> str:
        text = (claim or "").strip()
        if not text:
            return "[fanout] work needs a claim"
        raw_path = (path or "").strip()
        if not raw_path:
            return "[fanout] work needs a path — the writable tree this run may modify"
        try:
            workspace = normalize_scope(raw_path, self._ctx.project_home)
        except ValueError as error:
            return f"[fanout] {error}"
        guarded = home_write_guard(
            workspace, self._ctx.project_home, self._ctx.ghost_home,
        )
        if guarded is not None:
            return f"[fanout] {guarded}"
        name = self._next_name("work")
        holder = f"{self.meta.kind()}/{name}"
        try:
            claim_handle = self._arbiter.claim(holder, workspace)
        except WorkspaceOccupiedError as error:
            return f"[fanout] {error}"
        workspace.mkdir(parents=True, exist_ok=True)
        info = self.meta.new_info(name, description=f"fanout work: {_one_line(text, 80)}")
        loop = FanoutLoop(
            info=info,
            verb="work",
            claim=text,
            project_home=self._ctx.project_home,
            ego_coord=await self._ego_coord(),
            workpath=workspace,
            claim_handle=claim_handle,
            logger=self._logger,
        )
        try:
            receipt = await self.add(loop)
        except Exception as error:
            claim_handle.release()
            return f"[fanout] could not start `{name}`: {error}"
        self._claims[name] = claim_handle
        return f"[fanout] {receipt}; workspace `{workspace}`"

    # ── the channel ──────────────────────────────────────────────────────────

    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        @channel.build.command(always_observe=True)
        async def think(text__: str = "") -> str:
            """One-shot side thought — ask a question, get one answer later.

            Inherits your context at the edge this call is issued; runs alone with no
            follow-up, no inbox, no collaboration, no extra channels. The session-position
            marks this run read-only. This is one-shot: finish with your final answer
            — the runtime records it directly as the commit (your coord + claim + answer) and
            returns only that answer as a `fanout_answer` output; the session archives when
            it ends.

            This is a lossy side pre-thought — use it only when the main track is busy and
            short of time (for example, to let a parallel part think through how CTML is used).
            It does not replace your own thinking; if you need follow-up, artifacts, or a
            line that persists, use `explorer` instead.

            :param text__: the claim — the question this one-shot run must answer.
            """
            return await self.think(text__)

        @channel.build.command(always_observe=True)
        async def work(path: str, text__: str = "") -> str:
            """One-shot parallel write — give a path and a task, get one answer later.

            The typical case is writing several files in parallel after you have done the
            reading: reads reach the whole project, and `path` is the run's assigned
            workspace (also its cwd), claimed exclusively for this run and released when it
            ends. No follow-up, no inbox, no collaboration, no channels. This is one-shot:
            finish with your final answer — the runtime records it directly as the commit
            (your coord + claim + workpath + answer) and returns only that answer as a
            `fanout_answer` output; the session archives when it ends. The claim need not
            repeat `path`. If you need a long-lived task, a room, or reviewable artifacts,
            use `work` / `explorer` instead.

            :param path: the writable tree — required, never defaulted to the project home.
            :param text__: the claim — the task this one-shot run must perform.
            """
            return await self.work(text__, path)

        return channel


# ── the declaration ──────────────────────────────────────────────────────────


class FanoutEmanation(EmanationMeta):
    """One-shot parallel work: think or write once, receive only the answer."""

    default_child: bool = Field(
        default=True,
        description=(
            "Load this kind at boot and keep its channel in the default child set."
        ),
    )
    description: str = Field(
        default=(
            "One-shot, one turn: a fork of your context that reads or writes once and returns "
            "— recorded as one coord, no line of its own."
        ),
        description="Why/when the ego should use this kind.",
    )
    ego_instruction: str = Field(
        default=(
            "## Fanout (one-shot parallel)\n"
            "\n"
            "`think(claim)` and `work(claim, path)` are exactly one-shot: one dispatch from "
            "you, no follow-up, no inbox, no collaboration, no extra channel in the body. A run "
            "inherits your context at your next step edge, finishes on its own, and returns "
            "only its final answer later as a `fanout_answer` output. The run is told that its "
            "final answer is recorded directly as the commit — the runtime composes the record "
            "(your coordinate, the claim, the final answer, plus workpath for `work`) onto the "
            "`fanout` owner's branch named by the verb, then archives the session. You do not "
            "commit and you cannot message it mid-run.\n"
            "\n"
            "Use fanout only when one round can reach the goal and the process need not return "
            "to you. `think` is a lossy side pre-thought for when your main track is busy and "
            "short of time (its session-position marks the run read-only); it does not replace "
            "your own thinking. `work` is for parallel writes — give an explicit path (claimed "
            "exclusively for the run; it becomes the session's cwd and assigned workspace, so "
            "the claim need not repeat it); reading is your job. If you need follow-up, a long-lived line, "
            "artifacts, a room, or collaboration, use `explorer` / `work`."
        ),
        description="How to use this kind's channel.",
    )

    def factory(self, container) -> FanoutModule:
        from ghoshell_moss.contracts.logger import get_moss_logger
        from ghoshell_moss.ghosts.dolores._ego import EgoState

        arbiter = container.get(WorkspaceArbiter)
        if arbiter is None:
            arbiter = WorkspaceArbiter()
        return FanoutModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
            mementos=container.force_fetch(DoloresMementoManager),
            arbiter=arbiter,
            ego_state=container.get(EgoState),
            container=container,
            logger=get_moss_logger(),
        )


fanout = FanoutEmanation()
