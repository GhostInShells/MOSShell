"""Deep reasoning — pure thought in a thread, read-only, one step per command.

A **thread** is one memento branch under the ``deep_reasoning`` owner. It is created from the
ego's current dsh anchor, so the thought continues the ghost's own conversation rather than
starting from nothing. The first commit records where it came from and its plan; every later
commit is one step's result, anchored to the dsh turn that produced it.

The branch is also the step machine: the commit's op line is ``step(<name>): <title>``,
``rewind(<name>): <title>``, or ``closed: <reason>``, so replaying the last op yields the
cursor. Nothing in memory has to survive for the trajectory to be readable, and the ego can
follow the thread by coordinate (``owner="deep_reasoning"``) while it runs or after it closes.

Driving is explicit: ``start`` opens the thread and queues step one; every further step is one
``step`` command, one dsh turn, one command. The kind does not free-run a plan — the ego (or
whoever holds the channel) decides when the next turn happens, which is also what keeps a
human interruption from being mistaken for a step's answer.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

from ghoshell_container import IoCContainer
from pydantic import BaseModel, Field

from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor
from ghoshell_moss.memento import Branch, CommitMessage, Memento
from ghoshell_moss.message import Message

from ..._ego_memento import validate_branch_name
from ...constants import NIRMANAKAYA_REMINDER
from ..module import (
    EmanationInstance,
    EmanationMeta,
    EmanationModule,
    EmanationOutput,
    new_emanation_channel,
)
from ..session import EmanationForeignTurnError, EmanationSession

__all__ = [
    "OWNER",
    "DeepReasoningEmanation",
    "DeepReasoningStep",
    "DeepReasoningThread",
    "deep_reasoning",
    "render_thread",
]

OWNER = "deep_reasoning"
"""The memento owner every thread lives under — separate from the ego's trajectory."""

_SESSION_INSTRUCTION = """\
You are one thread of the ghost's thinking: a read-only deep-reasoning emanation.

You do not act on the world. You have no channels to drive and you write nothing; you think,
and read what you need. Do not call tools unless a step requires reading something.

Each turn you receive exactly one step. Your final answer is that step's result, and it is
committed to this thread's trajectory under the step's name. Shape it for a reader who will
follow the trail later:

    one line of title
    <blank line>
    the body

Previous steps are in the conversation; later steps may rely on them, but nothing guarantees
an earlier answer was right. Say what you are unsure of instead of smoothing it over.
"""

_CHANNEL_INSTRUCTION = """\
Deep reasoning is pure thinking, not action: each thread is a read-only branch under the
`deep_reasoning` memento owner.

A thread is started with a question; `start` queues the first step, and every further step is
one `step` command — one dsh turn, one commit `step(<name>)`. `read` shows the commit records
and the step that will run next. `rewind` aims a thread back at its current or an earlier step;
the next `step` records it and reruns that step. The thread ends when its plan is done or is
stopped; a `closed` commit records why.

A thread's commits stay readable through the memento surface: `view` / `read` / `chat` with
`owner="deep_reasoning"` and the coordinate carried by every output signal of this kind.
"""


class DeepReasoningStep(BaseModel):
    """One meta step of a plan: an op name and the requirement the thread receives."""

    name: str = Field(description="the op name carried by the commit, e.g. `plan`")
    prompt: str = Field(description="the requirement sent to the thread for this step")


_DEFAULT_PLAN: tuple[DeepReasoningStep, ...] = (
    DeepReasoningStep(
        name="inventory",
        prompt=(
            "先清点：用自己的话复述要判断的对象；把它的机制逐条列出来，分成「被强制」和「只是"
            "承诺」两类——判据是违反时有没有一个函数或断言会失败。每条带代码位置。不要急着下"
            "结论。"
        ),
    ),
    DeepReasoningStep(
        name="faults",
        prompt=(
            "基于清点列故障：这个东西在真实使用里会怎么坏。每条给触发条件、可观察后果、证据"
            "位置，并给一个能证伪它的反例条件。按发生概率乘伤害排序。"
        ),
    ),
    DeepReasoningStep(
        name="rank",
        prompt=(
            "基于故障分档：哪些是这一代必须做（不改会产生错误日志或错误行为），哪些可以推到"
            "下一代（不改只是更贵或不方便）。每条给最小改动形状，不实现。"
        ),
    ),
    DeepReasoningStep(
        name="improve",
        prompt=(
            "收口：给出最终判断与改法。写明仍然不确定的部分、需要什么证据才能确定；不要复述"
            "前面几步。"
        ),
    ),
)


def _default_plan() -> list[DeepReasoningStep]:
    return [step.model_copy() for step in _DEFAULT_PLAN]


class DeepReasoningEmanation(EmanationMeta):
    """Pure thinking in one thread — read-only, one step per command, every answer a commit."""

    # The first specialization ships on: it is read-only and does nothing until a thread is
    # started, so its surface is safe to carry. Flip these in the yml to hide it again.
    enabled: bool = Field(
        default=True,
        description="Deep reasoning ships enabled; it is inert until a thread starts.",
    )
    autostart: bool = Field(
        default=True,
        description="The channel is a sustain child, so the ego sees it without mounting.",
    )

    effort: str = Field(
        default="high",
        description="Thinking depth pinned for every turn of a thread (`high` or `max`).",
    )
    turn_timeout: float = Field(
        default=900.0,
        description="Per-turn safety for one step; a broken turn must surface, not hang.",
    )
    steps: list[DeepReasoningStep] = Field(
        default_factory=_default_plan,
        description="The meta steps a thread walks. Free names: a plan is thought, not an enum.",
    )

    def factory(self, container: IoCContainer) -> Channel:
        return _build_channel(self, container)


deep_reasoning = DeepReasoningEmanation()
"""The shipped declaration — discovered by the kinds package scan."""


@dataclass(frozen=True)
class _Rewind:
    step: str
    reason: str = ""


class _ThreadClosedError(RuntimeError):
    """The thread is finished; nothing more will run."""


class _IntrudedError(RuntimeError):
    """Another writer opened the turn this step meant to drive — refuse to record it."""


class DeepReasoningThread(EmanationInstance):
    """One running thread: the branch is its log, the session is its transport.

    The loop is ticket-driven: it only runs a step when one is requested. That keeps one
    command = one turn, so the answer committed for a step is always the answer that step
    asked for.
    """

    def __init__(
            self,
            *,
            meta: DeepReasoningEmanation,
            info,
            branch: Branch,
            session: EmanationSession,
            owner: Memento,
            question: str,
            steps: list[DeepReasoningStep],
            anchor_turn: int | None = None,
    ) -> None:
        self._meta = meta
        self._info = info
        self._branch = branch
        self._session = session
        self._owner = owner
        self._question = question
        self._steps = steps
        self._anchor_turn = anchor_turn
        self._cursor = 0
        self._rewind: _Rewind | None = None
        self._tickets: asyncio.Queue[str] = asyncio.Queue()
        self._last_coord = ""
        self._last_step = ""
        self._last_rewind_reason = ""
        self._closed_reason = ""

    # ── read surface ──────────────────────────────────────────────────

    @property
    def info(self):
        return self._info

    @property
    def branch(self) -> Branch:
        return self._branch

    @property
    def session(self) -> EmanationSession:
        return self._session

    @property
    def owner(self) -> str:
        return OWNER

    @property
    def thread(self) -> str:
        return self._info.name

    @property
    def steps(self) -> list[DeepReasoningStep]:
        return list(self._steps)

    @property
    def cursor(self) -> int:
        """Index of the step that would run next."""
        return self._cursor

    def request_step(self, name: str = "") -> None:
        """Queue one step; empty name means the cursor's step."""
        self._tickets.put_nowait(name)

    def request_rewind(self, step: str, reason: str = "") -> None:
        """Queue one rewind; the latest request wins, applied before the next step."""
        self._rewind = _Rewind(step=step, reason=reason)

    # ── the run ───────────────────────────────────────────────────────

    async def loop(self) -> AsyncIterator[EmanationOutput]:
        try:
            async with self._session:
                coord = await self._commit_open()
                yield self._out(coord, f"{self.thread} opened")
                while True:
                    name = await self._tickets.get()
                    if self._closed_reason:
                        return
                    rewind = self._take_rewind()
                    if rewind is not None:
                        coord = await self._commit_rewind(rewind)
                        self._cursor = [s.name for s in self._steps].index(rewind.step)
                        yield self._out(coord, f"{self.thread}: rewind to {rewind.step}")
                    step = self._resolve(name)
                    if step is None:
                        self._closed_reason = "plan done"
                        coord = self._commit_closed("plan done")
                        yield self._out(coord, f"{self.thread} done", final=True)
                        return
                    try:
                        run = await self._run_step(step)
                    except _IntrudedError:
                        self._closed_reason = "intruded"
                        coord = self._commit_closed(
                            "intruded — another writer opened the turn"
                        )
                        yield self._out(
                            coord,
                            f"{self.thread}: step {step.name} refused, another writer "
                            f"opened that turn",
                            final=True,
                        )
                        return
                    answer = run.final_response or ""
                    if not answer.strip():
                        coord = await self._commit_step(step, "", empty=True,
                                                        session_id=run.session_id,
                                                        turn=run.turn)
                        self._closed_reason = f"empty at {step.name}"
                        self._commit_closed(self._closed_reason)
                        yield self._out(
                            coord, f"{self.thread} stopped at {step.name}: no final answer",
                            final=True,
                        )
                        return
                    coord = await self._commit_step(
                        step, answer, session_id=run.session_id, turn=run.turn,
                    )
                    yield self._out(coord, f"{self.thread}: {step.name} done")
                    self._last_step = step.name
                    self._last_rewind_reason = ""
                    self._cursor = self._steps.index(step) + 1
                    if self._cursor >= len(self._steps):
                        self._closed_reason = "plan done"
                        coord = self._commit_closed(self._closed_reason)
                        yield self._out(
                            coord, f"{self.thread} done: {len(self._steps)} steps", final=True,
                        )
                        return
        finally:
            if not self._closed_reason:
                self._closed_reason = "stopped"
                self._commit_closed(self._closed_reason)
            self._archive()

    # ── one turn ──────────────────────────────────────────────────────

    async def _run_step(self, step: DeepReasoningStep):
        reminder = Message.new(tag=NIRMANAKAYA_REMINDER).with_content(self._reminder(step))
        prompt = Message.new(tag="step").with_content(step.prompt)
        try:
            return await self._session.steer(
                [reminder, prompt], timeout=self._meta.turn_timeout,
            )
        except EmanationForeignTurnError as error:
            raise _IntrudedError(str(error)) from error

    def _reminder(self, step: DeepReasoningStep) -> str:
        names = [item.name for item in self._steps]
        position = names.index(step.name) + 1
        lines = [
            f"thread: {self.thread}",
            f"topic: {self._question}",
            f"step: {step.name} ({position}/{len(names)})",
        ]
        if self._last_step:
            lines.append(
                f"previous: {self._last_step} — its answer is already committed; build on it "
                f"or say plainly where it was wrong."
            )
        if self._last_rewind_reason:
            lines.append(f"rewind: {self._last_rewind_reason}")
        lines.append(
            "Your final answer is this step's result and will be committed as "
            f"`step({step.name}): <title>`. Start with a one-line title, then a blank line, "
            "then the body."
        )
        return "\n".join(lines)

    def _take_rewind(self) -> _Rewind | None:
        rewind, self._rewind = self._rewind, None
        return rewind

    def _resolve(self, name: str) -> DeepReasoningStep | None:
        """The step to run: a named one, else the cursor's; None means the plan is done."""
        if name:
            for step in self._steps:
                if step.name == name:
                    self._cursor = self._steps.index(step)
                    return step
        if self._cursor >= len(self._steps):
            return None
        return self._steps[self._cursor]

    # ── commits (the branch is the log, the session is the transport) ──

    async def _commit_open(self) -> str:
        plan = [step.name for step in self._steps]
        session_id = self._session.session_id or ""
        question = " ".join(self._question.split())
        message = CommitMessage(
            op="open",
            content=f"{self.thread}: {question[:120]}",
            body=(
                f"plan: {' -> '.join(plan)}\n"
                f"effort: {self._meta.effort}\n"
                f"fork: session {session_id or '(fresh)'} turn {self._anchor_turn or 0}"
            ),
        )
        ref = await self._branch.acommit(
            message=message.to_str(),
            metatype="open",
            metadata={
                "thread": self.thread,
                "question": self._question,
                "plan": plan,
                "session": session_id,
                "fork_turn": self._anchor_turn or 0,
            },
        )
        return self._remember(ref)

    async def _commit_step(
            self,
            step: DeepReasoningStep,
            answer: str,
            *,
            empty: bool = False,
            session_id: str = "",
            turn: int = 0,
    ) -> str:
        title, body = _split_answer(answer)
        if empty:
            title, body = "(no final answer)", ""
        message = CommitMessage(
            op="step",
            target=step.name,
            content=title or "(untitled)",
            body=body,
        )
        metadata: dict = {"thread": self.thread, "name": step.name}
        if session_id and turn > 0:
            # The anchor: this span is exactly the one dsh turn that produced the answer, so
            # `read <coord>` can pull the raw conversation without guessing a turn range.
            metadata["ref"] = {
                "session_id": session_id,
                "start_turn": turn,
                "end_turn": turn,
            }
            metadata["prev_turn"] = turn - 1
        ref = await self._branch.acommit(
            message=message.to_str(),
            metatype="step",
            metadata=metadata,
        )
        return self._remember(ref)

    async def _commit_rewind(self, rewind: _Rewind) -> str:
        message = CommitMessage(
            op="rewind",
            target=rewind.step,
            content=" ".join(rewind.reason.split())[:120] or "redirect",
        )
        ref = await self._branch.acommit(
            message=message.to_str(),
            metatype="rewind",
            metadata={"thread": self.thread, "name": rewind.step},
        )
        self._last_rewind_reason = rewind.reason.strip()
        return self._remember(ref)

    def _commit_closed(self, reason: str) -> str:
        """A closing record. Synchronous on purpose: the cancel path must not await here."""
        try:
            commit = getattr(self._branch, "commit", None)
            if commit is None:
                return self._last_coord
            ref = commit(
                message=CommitMessage(op="closed", content=reason[:120]).to_str(),
                metatype="closed",
                metadata={"thread": self.thread, "reason": reason},
            )
            return self._remember(ref)
        except Exception:  # a closing record is best effort; archiving still happens
            from ghoshell_moss.contracts.logger import get_moss_logger

            get_moss_logger().exception(
                "deep_reasoning: cannot write the closing record of %r", self.thread,
            )
            return self._last_coord

    def _remember(self, ref) -> str:
        coord = f"{self._branch.index}-{ref.seq}"
        self._last_coord = coord
        return coord

    # ── output / close ────────────────────────────────────────────────

    def _out(self, coord: str, description: str, *, final: bool = False) -> EmanationOutput:
        return EmanationOutput(
            description=f"deep_reasoning/{self.thread}: {description}",
            coord=coord,
            final=final,
        )

    def _archive(self) -> None:
        """Close the thread: the name is released, the trajectory stays readable.

        Deliberately synchronous: this runs in the loop's ``finally``, which on cancellation
        must not hit another await point — an await there can swallow the cleanup.
        """
        try:
            if self._owner.get_branch(self.thread, archived=False) is None:
                return
            self._owner.archive_branch(self.thread)
        except Exception:
            # A thread that fails to archive must not take the runtime down; the branch is
            # still readable by index, and the failure is visible in the log.
            from ghoshell_moss.contracts.logger import get_moss_logger

            get_moss_logger().exception("deep_reasoning: cannot archive thread %r", self.thread)


def _split_answer(answer: str) -> tuple[str, str]:
    text = (answer or "").strip("\n")
    title, _, body = text.partition("\n")
    return title.strip(), body.strip("\n")


def _next_step(parsed: list[CommitMessage], names: list[str]) -> str:
    if not names:
        return "(no step configured)"
    if not parsed:
        return names[0]
    last = parsed[-1]
    if last.op == "open":
        return names[0]
    if last.op == "closed":
        return "(closed)"
    if last.op == "rewind" and last.target in names:
        return last.target
    if last.op == "step" and last.target in names:
        index = names.index(last.target)
        return names[index + 1] if index + 1 < len(names) else "(done)"
    return "(unknown — read the log)"


async def render_thread(branch: Branch, steps: list[DeepReasoningStep]) -> str:
    """The thread as the ego reads it: one line per commit, then where it goes next."""
    commits = await branch.acommits()
    notes = await branch.anotes()
    parsed: list[CommitMessage] = []
    lines: list[str] = []
    for ref in commits:
        note = notes.get(ref.id)
        message = CommitMessage.parse(note.message) if note is not None else CommitMessage()
        parsed.append(message)
        lines.append(f"{branch.index}-{ref.seq} {message.headline or '(no note)'}")
    lines.append(f"next: {_next_step(parsed, [step.name for step in steps])}")
    return "\n".join(lines)


def _ego_anchor(container: IoCContainer) -> DshSessionAnchor | None:
    """Fork from the ego's last completed turn. None when the ego has no session yet."""
    from ..._ego import EgoState

    state = container.get(EgoState)
    if state is None or not state.session_id:
        return None
    return DshSessionAnchor(session_id=state.session_id, turn=state.turn or None)


def _build_channel(meta: DeepReasoningEmanation, container: IoCContainer) -> Channel:
    module = EmanationModule(meta, container)
    owner = module.memento_owner(OWNER)
    chan = new_emanation_channel(module, instruction=_CHANNEL_INSTRUCTION)

    @chan.build.command()
    async def start(thread: str, question: str) -> str:
        """Open a thread and queue its first step.

        The thread is read-only and forked from the ego's current conversation, so it starts
        from what was just being discussed. Its first commit is written immediately; every
        further step needs one `step` command. Watch it with `read`, or by coordinate on the
        memento surface with owner="deep_reasoning".

        :param thread: the thread name — one branch under deep_reasoning; unique while active.
        :param question: what this thread should think about.
        """
        try:
            name = validate_branch_name(thread)
        except ValueError as error:
            return f"invalid thread name: {error}"
        if owner.get_branch(name, archived=False) is not None:
            return f"thread {name!r} already exists"
        steps = list(meta.steps)
        if not steps:
            return "this kind has no steps configured"
        if any(instance.info.name == name for instance in module.instances().values()):
            return f"thread {name!r} is already running"

        anchor = _ego_anchor(container)
        branch = owner.create_branch(name, description=" ".join(question.split())[:200])
        info = module.new_info(name, description=" ".join(question.split())[:200] or name)
        session = await module.new_session(
            info,
            instruction=_SESSION_INSTRUCTION,
            anchor=anchor,
            title=f"Δ {OWNER}/{name}",
            effort=meta.effort,
            turn_timeout=meta.turn_timeout,
        )
        instance = DeepReasoningThread(
            meta=meta,
            info=info,
            branch=branch,
            session=session,
            owner=owner,
            question=question,
            steps=steps,
            anchor_turn=anchor.turn if anchor is not None else None,
        )
        try:
            await module.runtime.run(instance)
        except Exception as error:
            await asyncio.to_thread(owner.archive_branch, name)
            return f"could not start thread {name!r}: {error!r}"
        instance.request_step()
        return (
            f"started deep_reasoning/{name}: {len(steps)} steps, read-only, effort={meta.effort}; "
            f"step 1 queued — use `step` for each further step"
        )

    @chan.build.command()
    async def step(thread: str, name: str = "") -> str:
        """Queue one step of a running thread — one command, one dsh turn, one commit.

        The thread runs it in the background and reports through its output signal; `read`
        shows the commit when it lands.

        :param thread: the running thread.
        :param name: a step name to run now; empty = the next step in the plan.
        """
        instance = module.instances().get(f"{module.kind}/{thread}")
        if not isinstance(instance, DeepReasoningThread):
            return f"no running thread {thread!r}"
        if name and name not in [item.name for item in instance.steps]:
            return f"unknown step {name!r}; this thread has: {', '.join(s.name for s in instance.steps)}"
        instance.request_step(name)
        target = name or (instance.steps[instance.cursor].name
                          if instance.cursor < len(instance.steps) else "(done)")
        return (
            f"step {target!r} queued for {thread}; the thread commits it when the turn lands"
        )

    @chan.build.command()
    async def threads() -> str:
        """List the active threads — each is a branch under the deep_reasoning owner."""
        refs = owner.list_branches()
        if not refs:
            return "no active thread"
        return "\n".join(
            f"{ref.name} — {ref.description or '(no description)'}" for ref in refs
        )

    @chan.build.command()
    async def read(thread: str) -> str:
        """Read a thread's commit records and the step it will run next.

        :param thread: the thread name given at start; archived threads are gone from here
            (read them by coordinate on the memento surface instead).
        """
        branch = owner.get_branch(thread)
        if branch is None:
            return f"no active thread {thread!r}"
        running = module.instances().get(f"{module.kind}/{thread}")
        steps = running.steps if isinstance(running, DeepReasoningThread) else list(meta.steps)
        return await render_thread(branch, steps)

    @chan.build.command()
    async def rewind(thread: str, step: str, reason: str = "") -> str:
        """Aim a running thread back at its current or an earlier step.

        It takes effect at the next `step` command: a `rewind(<step>)` commit is written, then
        that step runs again. A forward jump is refused — skipping a step would make the log
        claim work that never happened.

        :param thread: the running thread.
        :param step: one of the thread's step names.
        :param reason: one line recorded with the rewind commit and sent with the step.
        """
        instance = module.instances().get(f"{module.kind}/{thread}")
        if not isinstance(instance, DeepReasoningThread):
            return f"no running thread {thread!r}"
        names = [item.name for item in instance.steps]
        if step not in names:
            return f"unknown step {step!r}; this thread has: {', '.join(names)}"
        if names.index(step) > instance.cursor:
            return "a rewind can only target the current step or an earlier one"
        instance.request_rewind(step, reason)
        return (
            f"rewind to {step!r} queued; it lands with the next `step` command as a "
            f"rewind commit on {OWNER}/{thread}"
        )

    return chan
