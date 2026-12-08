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
- ``PlanWatch`` — a plan exists. The notice carries its path; when every step is done it
  stages the finished plan into the next commit and clears the slot.

Both return ``(next_operator, signal)`` — the idle contract's state machine. A transition
is the hook's own move, so the runtime records it before delivering the signal and never
asks ``dispose()`` for it.

Everything is addressed without the working directory: the verbs take the **memento root**
and ``owner/branch`` as their first two arguments, and ``write_plan`` bakes the real values
into the file's guide when it creates it. A subprocess therefore never needs to ``cd``.

Frontmatter is read and written with the ``frontmatter`` package, the same way ``MossMeta``
does it — a plan is a document, not a hand-rolled YAML block.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import frontmatter
from pydantic import BaseModel, Field, ValidationError

from ghoshell_moss.core.blueprint.mindflow import Signal
from ghoshell_moss.memento import new_local_memento_from_root

from .idle import WhenMindflowIdle

if TYPE_CHECKING:
    from ghoshell_container import IoCContainer

    from ghoshell_moss.memento.aio import AioBranch

__all__ = ["Plan", "PlanWatch", "read_plan", "write_plan"]

PLAN_FILE = "plan.md"
"""The plan's name inside a branch directory — beside ``GROUND.md``, one file per line."""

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

    moss codex run -c "from ghoshell_moss.ghosts.dolores.mindset.plan import Plan; Plan.done('{root}', '{owner_branch}', 'build')"

Check progress:

    moss codex run -c "from ghoshell_moss.ghosts.dolores.mindset.plan import Plan; Plan.status('{root}', '{owner_branch}')"
"""


class Plan(WhenMindflowIdle):
    """A plan on this line — the state where none exists yet, and the verbs that move it.

    Two observations only: a plan exists (hand over to ``PlanWatch``; the notice carries the
    path), or it does not (one knock asks to write one or clear the hook). The knock fires
    once per line — a missing file must not become a metronome.

    The record format is the nested ``Doc``/``Step`` classes. ``done`` and ``status`` take the
    memento root and ``owner/branch``; ``write_plan`` bakes those values into the file's guide,
    so a subprocess never needs a working directory.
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

    def __init__(self) -> None:
        self._branch = ""
        self._asked = False

    def description(self) -> str:
        return "no plan"

    async def idle(self, ioc: "IoCContainer") -> tuple["WhenMindflowIdle | None", "Signal | None"]:
        """Knock once when the line has no plan; hand over as soon as one exists."""
        branch = await _current_branch(ioc)
        if branch is None:
            return self, None
        directory = Path(branch.path)
        if str(directory) != self._branch:
            self._branch = str(directory)
            self._asked = False
        path = directory / PLAN_FILE
        if path.is_file():
            return PlanWatch(directory), None
        if self._asked:
            return self, None
        self._asked = True
        return self, self.knock(
            f"plan: no plan on this line — write one at {path}, or clear this hook."
        )

    # ── the verbs (root + owner/branch, baked into the guide) ─────────────

    @classmethod
    def done(cls, memento_root: str, owner_branch: str, step: str) -> str:
        """Mark one step done in that branch's `plan.md`."""
        return mark_done(step, _plan_directory(memento_root, owner_branch))

    @classmethod
    def status(cls, memento_root: str, owner_branch: str) -> str:
        """Render that branch's `plan.md` as a checklist, naming the next step."""
        return render_status(_plan_directory(memento_root, owner_branch))


class PlanWatch(WhenMindflowIdle):
    """A plan exists — report its path, and stage it once every step is done.

    It stays as long as the file is there. If the file disappears (another writer, a
    checkout), it hands back to ``Plan``; after staging it clears the slot instead — a
    finished plan is not a missing one, and must not re-enter the asking state.
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._description = str(directory / PLAN_FILE)

    def description(self) -> str:
        return self._description

    async def idle(self, ioc: "IoCContainer") -> tuple["WhenMindflowIdle | None", "Signal | None"]:
        branch = await _current_branch(ioc)
        if branch is None:
            return self, None
        directory = Path(branch.path)
        self._directory = directory
        path = directory / PLAN_FILE
        self._description = str(path)
        if not path.is_file():
            return Plan(), None
        try:
            doc = read_plan(directory)
        except ValueError:
            self._description = f"{path} (unreadable)"
            return self, None
        if doc is None or not doc.steps:
            return self, None
        if not all(step.status == "done" for step in doc.steps):
            return self, None
        if not await _stage_finished(branch, directory, doc):
            return self, None
        return None, self.knock("plan: complete — staged into the next commit")


def read_plan(directory: str | Path = ".") -> "Plan.Doc | None":
    """The plan under `directory`, or None — the reader the operators and the verbs share."""
    return Plan.Doc.read(directory)


def write_plan(
        name: str = "",
        description: str = "",
        steps: list[dict] | None = None,
) -> str:
    """Create a self-explanatory ``plan.md`` in the working directory (a branch directory).

    The guide is generated with this line's memento root and ``owner/branch`` already in it,
    so its ``Plan.done`` / ``Plan.status`` commands work from anywhere.
    """
    directory = Path.cwd()
    root, owner_branch = _locate(directory)
    doc = Plan.Doc(
        name=name,
        description=description,
        steps=[Plan.Step(**step) for step in (steps or [])],
        body=_GUIDE.format(root=root, owner_branch=owner_branch),
    )
    return f"wrote {doc.write(directory)}"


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


def _plan_directory(memento_root: str | Path, owner_branch: str) -> Path:
    """Resolve ``owner/branch`` under a memento root to that branch's directory."""
    owner, _, name = owner_branch.partition("/")
    if not owner or not name:
        raise ValueError(f"owner_branch must look like `owner/branch`: {owner_branch!r}")
    memento = new_local_memento_from_root(Path(memento_root), owner, logger=_logger)
    branch = memento.get_branch(name)
    if branch is None:
        raise ValueError(f"no branch `{name}` under {Path(memento_root) / owner}")
    return branch.path


def _locate(directory: Path) -> tuple[str, str]:
    """From a branch directory, derive (memento root, ``owner/branch-name``)."""
    if directory.parent.name != "branches":
        raise ValueError(f"write_plan must run from a branch directory, not {directory}")
    owner_dir = directory.parent.parent
    root = owner_dir.parent
    for ref in owner_dir.glob("*.ref.json"):
        try:
            data = json.loads(ref.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("branch_id") == directory.name and data.get("name"):
            return str(root), f"{owner_dir.name}/{data['name']}"
    raise ValueError(f"cannot find the branch name for {directory}")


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
