"""Plan — ``plan.md`` on the line the ghost lives on, driven as an idle state machine.

The file sits beside the branch's ``GROUND.md``::

    branches/<id>/plan.md

Its frontmatter is the plan; steps are rows, not a graph::

    ---
    name: codex-cap
    description: make the code space usable
    steps:
      - name: define
        brief: write the contract down
        status: done
      - name: build
    ---

Two operators, one state machine:

- ``Plan`` — no plan on the line. It knocks once (write one at this path, or clear the
  hook); as soon as the file exists it hands over to ``PlanWatch``.
- ``PlanWatch`` — a plan exists. The notice carries its path, and it knocks once each time
  the next step changes; when every step is done it stages the finished plan into the next
  commit and clears the slot.

Both return ``(next_operator, signal)`` — the idle contract's state machine. A transition
is the hook's own move, so the runtime records it before delivering the signal and never
asks ``dispose()`` for it.

Everything is addressed without the working directory: the verbs take ``owner/branch`` — the
line is given to them, never inferred — and the memento root is looked up from the process's
ghost home. ``write_plan`` writes the same ``owner/branch`` into the guide it generates, so a
subprocess never needs to ``cd``, and a guide never carries a path.

Frontmatter is read and written with the ``frontmatter`` package, the same way ``MossMeta``
does it — a plan is a document, not a hand-rolled YAML block.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import frontmatter
from pydantic import BaseModel, Field, ValidationError

from ghoshell_moss.core.blueprint.mindflow import Signal

from .idle import WhenMindflowIdle

if TYPE_CHECKING:
    from ghoshell_container import IoCContainer

    from ghoshell_moss.ghosts.dolores.mementos.manager import DoloresMementoManager

    from ghoshell_moss.memento.aio import AioBranch

__all__ = ["Plan", "PlanWatch", "read_plan", "write_plan"]

PLAN_FILE = "plan.md"
"""The plan's name inside a branch directory — beside ``GROUND.md``, one file per line."""

_UNSET = object()
"""A next step that has not been announced yet — distinct from ``None`` (nothing left)."""

_logger = logging.getLogger("ghoshell_moss.ghosts.dolores.plan")

_GUIDE = """\
# Plan

This file is the plan for this line. Steps live in the frontmatter above, in order; the
first step that is not `status: done` is the next one.

Write a step by adding a row:

    steps:
      - name: build
        brief: make it run
      - name: verify

Mark one done from anywhere:

    moss codex run -c "from ghoshell_moss.ghosts.dolores.mindset.plan import Plan; Plan.done('{owner_branch}', 'build')"

Check progress:

    moss codex run -c "from ghoshell_moss.ghosts.dolores.mindset.plan import Plan; Plan.status('{owner_branch}')"
"""


class Plan(WhenMindflowIdle):
    """A plan on this line — the state where none exists yet, and the verbs that move it.

    Two observations only: a plan exists (hand over to ``PlanWatch`` and let it report the
    first step in the same window), or it does not (one knock asks to write one or clear the
    hook). The knock fires once per line — a missing file must not become a metronome.

    The record format is the nested ``Doc``/``Step`` classes. ``done`` and ``status`` take
    ``owner/branch`` only — the memento root is discovered from the environment, so the guide
    a line writes is portable and no subprocess needs a working directory.
    """

    class Step(BaseModel):
        """One row of the plan. ``brief`` is optional; ``status`` defaults to pending."""

        name: str
        brief: str = ""
        status: Literal["pending", "in_progress", "done"] = "pending"

    class Doc(BaseModel):
        """The whole plan document: a name, a description, ordered steps, and the guide body."""

        name: str = ""
        description: str = ""
        steps: list[Step] = Field(default_factory=list)
        body: str = Field(default="", exclude=True)

        @classmethod
        def read(cls, directory: str | Path = ".") -> "Plan.Doc | None":
            """Parse ``plan.md`` under `directory`; None when the file is absent."""
            path = Path(directory) / PLAN_FILE
            if not path.is_file():
                return None
            if not path.read_text(encoding="utf-8").startswith("---"):
                raise ValueError("missing the frontmatter block")
            post = frontmatter.load(str(path))
            try:
                doc = cls(**post.metadata)
            except ValidationError as exc:
                raise ValueError(str(exc).splitlines()[0]) from None
            names: set[str] = set()
            for step in doc.steps:
                if not step.name.strip():
                    raise ValueError("every step needs a name")
                if step.name in names:
                    raise ValueError(f"duplicate step {step.name!r}")
                names.add(step.name)
            doc.body = post.content
            return doc

        def write(self, directory: str | Path = ".") -> Path:
            """Write the document atomically; returns the path written."""
            target = Path(directory) / PLAN_FILE
            target.parent.mkdir(parents=True, exist_ok=True)
            post = frontmatter.Post(self.body, **self.model_dump(mode="json"))
            temp = target.with_name(target.name + ".tmp")
            frontmatter.dump(post, temp)
            temp.replace(target)
            return target

    def __init__(self, name: str = "", description: str = "") -> None:
        self._name = name
        self._description = description
        self._line = ""

    def description(self) -> str:
        return f"plan: {self._name or 'init'} — waiting to be written"

    async def idle(self, ioc: "IoCContainer") -> tuple["WhenMindflowIdle | None", "Signal | None"]:
        """Write the plan once, then hand the slot to the watcher — installing this hook is
        the init.

        The file is the side effect, so the announcement is a ``notify``, not a knock: a knock
        is dropped when the ghost is busy and the signal must arrive exactly once. The branch
        the hook lives on names itself; nothing here is inferred from a working directory.
        """
        branch = await _current_branch(ioc)
        if branch is None:
            return self, None
        directory = Path(branch.path)
        self._line = branch.ref.name
        path = directory / PLAN_FILE
        if path.is_file():
            return await PlanWatch(directory, branch).take_over()
        from ghoshell_moss.ghosts.dolores.mementos.manager import EGO_OWNER

        owner_branch = f"{EGO_OWNER}/{branch.ref.name}"
        _new_doc(self._name, self._description, None, owner_branch).write(directory)
        return PlanWatch(directory, branch), _notify(
            f"plan: wrote {path} — edit it in place", name=type(self).__name__,
        )

    # ── the verbs (owner/branch only; the root is discovered) ─────────────

    @classmethod
    def done(cls, owner_branch: str, step: str, *, home: str | Path | None = None) -> str:
        """Mark one step done in that line's `plan.md`."""
        return mark_done(step, _line_directory(_ego_mementos(home), owner_branch))

    @classmethod
    def status(cls, owner_branch: str, *, home: str | Path | None = None) -> str:
        """Render that line's `plan.md` as a checklist, naming the next step."""
        return render_status(_line_directory(_ego_mementos(home), owner_branch))


class PlanWatch(WhenMindflowIdle):
    """A plan on this line — report the next step once per change, stage it when all are done.

    Every idle window re-reads the file, but it only speaks when the answer changed: the
    first window after it takes over, and the window after a step was marked done. Silence
    means "same next step as last time", never "nothing to do".

    It never leaves. A line without a plan is a line waiting for one, so the state stays and
    its notice says how to start one — that is what lets this hook be mounted by default: it
    costs nothing while there is no plan, and it is already watching when one appears.

    A finished plan is staged and then the file is gone; that is not the same as "no plan ever
    existed", so the slot stays rather than clearing, and the notice falls back to the hint.
    """

    def __init__(self, directory: str | Path | None = None, branch: "AioBranch | None" = None) -> None:
        # No directory at construction: this hook is mounted by config, not by a caller
        # that already knows the line. The first idle window finds it.
        self._directory = Path(directory) if directory is not None else None
        self._branch = branch
        self._description = str(Path(directory) / PLAN_FILE) if directory is not None else ""
        self._announced: object = _UNSET

    def description(self) -> str:
        return self._description or self._empty_description

    @property
    def _empty_description(self) -> str:
        return (
            f"no plan on this line — install "
            f"`cap:{type(self).__module__}:Plan` to start one"
        )

    async def take_over(self) -> tuple["WhenMindflowIdle | None", "Signal | None"]:
        """The first window of this state — read the plan and report it at once."""
        try:
            doc = read_plan(self._directory)
        except ValueError:
            self._description = f"{self._directory / PLAN_FILE} (unreadable)"
            return self, None
        if doc is None or not doc.steps:
            self._description = str(self._directory / PLAN_FILE)
            return self, None
        return await self.advance(doc)

    async def idle(self, ioc: "IoCContainer") -> tuple["WhenMindflowIdle | None", "Signal | None"]:
        branch = await _current_branch(ioc)
        if branch is None:
            return self, None
        self._branch = branch
        self._directory = Path(branch.path)
        path = self._directory / PLAN_FILE
        if not path.is_file():
            self._description = self._empty_description
            self._announced = _UNSET
            return self, None
        self._description = str(path)
        try:
            doc = read_plan(self._directory)
        except ValueError:
            self._description = f"{path} (unreadable)"
            return self, None
        if doc is None or not doc.steps:
            return self, None
        return await self.advance(doc)

    async def advance(self, doc: "Plan.Doc") -> tuple["WhenMindflowIdle | None", "Signal | None"]:
        """Stage a finished plan; otherwise knock only when the next step changed."""
        path = self._directory / PLAN_FILE
        next_step = next((step.name for step in doc.steps if step.status != "done"), None)
        if next_step is None:
            if self._branch is None or not await _stage_finished(self._branch, self._directory, doc):
                return self, None
            self._description = self._empty_description
            self._announced = _UNSET
            return self, self.knock("plan: complete — staged into the next commit")
        if next_step == self._announced:
            return self, None
        self._announced = next_step
        done = sum(1 for step in doc.steps if step.status == "done")
        return self, self.knock(
            f"plan: {done}/{len(doc.steps)} done, next: {next_step} — {path}"
        )


def read_plan(directory: str | Path = ".") -> "Plan.Doc | None":
    """The plan under `directory`, or None — the reader the operators and the verbs share."""
    return Plan.Doc.read(directory)


def write_plan(
        owner_branch: str,
        name: str = "",
        description: str = "",
        steps: list[dict] | None = None,
        home: str | Path | None = None,
) -> str:
    """Create a self-explanatory ``plan.md`` on one line — from any working directory.

    The line is **given**, not discovered: the caller is the hook that lives on it, and the
    guide it writes carries the same ``owner/branch`` back, so a later command has nothing to
    infer. Only the root is looked up — the ghost home from the environment, ``.memento``
    under it — which is why a guide never carries a path.
    :param owner_branch: the line, as ``owner/branch`` (e.g. ``ego/main``).
    :param home: the ghost home; empty = this process's environment.
    """
    directory = _line_directory(_ego_mementos(home), owner_branch)
    return f"wrote {_new_doc(name, description, steps, owner_branch).write(directory)}"


def _new_doc(
        name: str,
        description: str,
        steps: list[dict] | None,
        owner_branch: str,
) -> "Plan.Doc":
    """Build the document a line starts from — the guide carries only ``owner/branch``."""
    return Plan.Doc(
        name=name,
        description=description,
        steps=[Plan.Step(**step) for step in (steps or [])],
        body=_GUIDE.format(owner_branch=owner_branch),
    )


def _notify(text: str, name: str) -> "Signal":
    """A notice that cannot be missed — a knock is dropped when the ghost is busy.

    Writing a plan is a side effect that already happened, so its announcement is owed: the
    signal goes out as ``notify`` (buffered on a lost challenge, never suppressed) and asks
    for the next turn, with the hook's name on the container so the message says who spoke.
    """
    from ghoshell_moss.core.mindflow.notify_nucleus import NotifySignalMeta
    from ghoshell_moss.message import Message

    return NotifySignalMeta(next=True).to_signal(
        Message.new(tag="idle_hook", name=name).with_content(text),
        role="mind",
    )


def _ego_mementos(home: str | Path | None = None) -> "DoloresMementoManager":
    """The ghost's memento owners, opened read-only — the one place the root is spelled.

    Discovery is two facts that are already on disk: the ghost home (from the environment
    this process sealed, or `home` when given), and the ``.memento`` constant under it. The
    owner directory's existence is checked here so a bad home fails loudly, not later inside
    a branch lookup.
    """
    from ghoshell_moss.ghosts.dolores.mementos.manager import (
        DOLORES_MEMENTO_ROOT,
        DoloresMementoManager,
        EGO_OWNER,
    )

    root = Path(_ghost_home(home)) / DOLORES_MEMENTO_ROOT
    if not (root / EGO_OWNER).is_dir():
        raise ValueError(f"no ego memento under {root} — is that a ghost home?")
    return DoloresMementoManager(home=root, logger=_logger)


def _ghost_home(home: str | Path | None) -> Path:
    """This process's ghost home — from the environment it sealed, not from a search."""
    if home is not None:
        return Path(home)
    from ghoshell_moss.core.blueprint.environment import Environment

    try:
        return Environment.discover().ghost_home
    except EnvironmentError as exc:
        raise ValueError(f"no ghost home to write a plan into: {exc}") from None


def mark_done(step: str, directory: str | Path = ".") -> str:
    """Mark one step done in the plan under `directory`."""
    doc = Plan.Doc.read(directory)
    if doc is None:
        raise ValueError(f"no {PLAN_FILE} in {Path(directory)}")
    for item in doc.steps:
        if item.name == step:
            item.status = "done"
            path = doc.write(directory)
            return f"done: {step} · {path}"
    raise ValueError(f"no step named {step!r}")


def render_status(directory: str | Path = ".") -> str:
    """The plan as a checklist; `next` names the first unfinished step."""
    doc = Plan.Doc.read(directory)
    if doc is None:
        return f"no {PLAN_FILE} in {Path(directory)}"
    finished = sum(1 for step in doc.steps if step.status == "done")
    lines = [
        f"{doc.name or '(untitled)'} — {finished}/{len(doc.steps)} done",
        f"  {Path(directory) / PLAN_FILE}",
    ]
    if doc.description:
        lines.append(f"  {doc.description}")
    for step in doc.steps:
        mark = "x" if step.status == "done" else " "
        brief = f"  — {step.brief}" if step.brief else ""
        lines.append(f"  [{mark}] {step.name}{brief}")
    nxt = next((step.name for step in doc.steps if step.status != "done"), None)
    lines.append(f"next: {nxt or '—'}")
    return "\n".join(lines)


async def _current_branch(ioc: "IoCContainer") -> "AioBranch | None":
    """The current line, read through the owner registry (never the ego manager)."""
    from ghoshell_moss.ghosts.dolores._ego import EgoState
    from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager, EGO_OWNER

    registry: DoloresMementoManager = ioc.force_fetch(DoloresMementoManager)
    state: EgoState = ioc.force_fetch(EgoState)
    try:
        memento = registry.get(EGO_OWNER)
    except FileNotFoundError:
        return None
    return await memento.aget_branch(state.branch or "main")


def _line_directory(mementos: "DoloresMementoManager", owner_branch: str) -> Path:
    """Resolve ``owner/branch`` through the owner registry to that line's directory.

    The line must be live: a name with no ref behind it never existed, and a name that only an
    archived line answers to was released — writing a plan there would write into a closed
    drawer, so both are refused instead of resolved.
    """
    owner, _, name = owner_branch.partition("/")
    if not owner or not name:
        raise ValueError(f"owner_branch must look like `owner/branch`: {owner_branch!r}")
    try:
        memento = mementos.get(owner)
    except FileNotFoundError:
        raise ValueError(f"no memento owner {owner!r} in this ghost home") from None
    branch = memento.get_branch(name, archived=False)
    if branch is None:
        if memento.get_branch(name) is not None:
            raise ValueError(f"branch `{name}` is archived — its name was released, not reused")
        raise ValueError(f"no branch `{name}` under owner {owner!r}")
    return branch.path


async def _stage_finished(branch: "AioBranch", directory: Path, doc: "Plan.Doc") -> bool:
    """Hand the finished plan to the next commit. False means staging refused; retry next idle."""
    try:
        await branch.astage(
            f"plan: {doc.name or 'untitled'}", str(directory / PLAN_FILE), to=PLAN_FILE, mv=True,
        )
        return True
    except Exception:
        # A missing write block or a refused move is a temporary state, not a reason to stop.
        return False
