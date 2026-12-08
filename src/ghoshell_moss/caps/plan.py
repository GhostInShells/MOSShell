"""Plan — a file you can drop anywhere, and one append-only log beside it.

`Plan` is the shape; the file constructs one and calls it. There is no subclass to
write and nothing to register: the file's own path is the plan's address.
"""

from __future__ import annotations

import inspect
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict

from ghoshell_moss.code_as_prompt import CAP

__all__ = ["Plan"]

FINISHED: frozenset[str] = frozenset({"done", "canceled"})
"""A task is finished when it is here. Everything else is still in play."""


class Plan(CAP):
    """Experimental — work as a tree of tasks, and one append-only log beside the file."""

    # The shape is still moving: it may be rewritten or removed. Do not build on it
    # without checking first.

    class Layout:
        """A plan file, whole::

            from ghoshell_moss.caps.plan import Plan

            PLAN = Plan(
                name="codex-cap",
                brief="make the cap space usable",
                tasks={
                    "define": {"brief": "Write the contract down.", "status": "done"},
                    "build": {"brief": "Make it real.", "after": "define"},
                    "verify": {"after": "build"},
                },
            )

            if __name__ == "__main__":
                PLAN.main()

        State lives at `.plans/<stem>.jsonl` beside that file, one appended event per
        move. That is the only place a plan writes.
        """

    class Task(TypedDict, total=False):
        """One node of the tree."""

        brief: str
        """What it is, when the key alone is too terse."""

        status: Literal["created", "running", "done", "canceled", "exception"]
        """Where it starts. The log may move it later; this is the baseline."""

        after: str
        """The one task this one waits for. Absent = a root, ready from the start."""

    class Op:
        """One line of that log::

            {"at": "2026-12-08T17:10:00+08:00", "op": "done", "task": "build"}

        `op` is `done` or `reopen`. What you read back is the declared status with
        every event replayed over it, in order — there is no second copy to drift.
        """

    def __init__(
        self,
        *,
        name: str,
        brief: str = "",
        tasks: dict[str, Task] | None = None,
        file: str | Path | None = None,
    ) -> None:
        _init(self, name=name, brief=brief, tasks=tasks, file=file)

    # ── reading ──────────────────────────────────────────────────────

    def status(self) -> str:
        """The plan as one block of text, indented by the tree."""
        return _status(self)

    def ready(self) -> list[str]:
        """Tasks that can start now — not finished, and the task they wait for is done."""
        return _ready(self)

    def state(self) -> dict[str, str]:
        """Derived: the declared status, then every recorded event."""
        return _state(self)

    def store(self) -> Path:
        """The one path this plan may write."""
        return _store(self)

    # ── moving ───────────────────────────────────────────────────────

    def done(self, name: str) -> None:
        """Mark one task finished."""
        _record(self, name, "done")

    def reopen(self, name: str) -> None:
        """Put one task back in play."""
        _record(self, name, "reopen")

    # ── the entry ────────────────────────────────────────────────────

    def main(self) -> int:
        """Run the command line: status (default), done <task>, reopen <task>."""
        return _main(self)


# ── construction ─────────────────────────────────────────────────────


def _init(
    plan: Plan,
    *,
    name: str,
    brief: str,
    tasks: dict[str, Plan.Task] | None,
    file: str | Path | None,
) -> None:
    if not name:
        raise ValueError("a plan needs a name")
    plan.name = name
    plan.brief = brief
    plan.tasks = dict(tasks or {})
    plan._file = Path(file) if file is not None else _caller_file()
    _validate(plan.tasks)


def _caller_file() -> Path | None:
    """The file that constructs the plan — its address, taken from the call site."""
    frame = inspect.currentframe()
    try:
        while frame is not None:
            if frame.f_globals.get("__name__", "") != __name__:
                file = frame.f_globals.get("__file__")
                return Path(file).resolve() if file else None
            frame = frame.f_back
        return None
    finally:
        del frame


def _validate(tasks: dict[str, Plan.Task]) -> None:
    for name, task in tasks.items():
        parent = task.get("after")
        if parent is not None and parent not in tasks:
            raise ValueError(f"task {name!r} waits for {parent!r}, which is not in this plan")
        if parent == name:
            raise ValueError(f"task {name!r} waits for itself")
    for name in tasks:
        seen = {name}
        parent = tasks[name].get("after")
        while parent is not None:
            if parent in seen:
                raise ValueError(f"plan is not a tree: {name!r} closes a loop at {parent!r}")
            seen.add(parent)
            parent = tasks[parent].get("after")


# ── state ────────────────────────────────────────────────────────────


def _store(plan: Plan) -> Path:
    if plan._file is None:
        raise RuntimeError("this plan has no file: declare it in a module with a __file__")
    return plan._file.parent / ".plans" / f"{plan._file.stem}.jsonl"


def _events(plan: Plan) -> list[dict]:
    path = _store(plan)
    if not path.is_file():
        return []
    recorded = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            recorded.append(json.loads(line))
        except ValueError:
            continue
    return recorded


def _state(plan: Plan) -> dict[str, str]:
    current = {name: task.get("status", "created") for name, task in plan.tasks.items()}
    for event in _events(plan):
        name, status = event.get("task"), event.get("op")
        if name in current and status in ("done", "reopen"):
            current[name] = "done" if status == "done" else "created"
    return current


def _ready(plan: Plan) -> list[str]:
    state = _state(plan)
    return [
        name
        for name, task in plan.tasks.items()
        if state[name] not in FINISHED
        and (task.get("after") is None or state[task["after"]] in FINISHED)
    ]


def _depth(plan: Plan, name: str) -> int:
    depth = 0
    parent = plan.tasks[name].get("after")
    while parent is not None:
        depth += 1
        parent = plan.tasks[parent].get("after")
    return depth


def _status(plan: Plan) -> str:
    state = _state(plan)
    finished = sum(1 for status in state.values() if status in FINISHED)
    lines = [f"{plan.name} — {finished}/{len(plan.tasks)} done"]
    if plan._file is not None:
        lines.append(f"  {plan._file}")
    if plan.brief:
        lines.append(f"  {plan.brief}")
    for name, task in plan.tasks.items():
        indent = "  " * _depth(plan, name)
        mark = "done" if state[name] in FINISHED else state[name]
        line = f"  [{mark}] {name}"
        if task.get("brief"):
            line += f"  — {task['brief']}"
        lines.append(indent + line)
    ready = _ready(plan)
    lines.append("ready: " + (", ".join(ready) if ready else "—"))
    if ready:
        lines.append(f"next: {_advance(plan, ready[0])}")
    return "\n".join(lines)


def _advance(plan: Plan, name: str) -> str:
    """The command that moves this plan forward — printed, so no one has to be taught it."""
    if plan._file is None:
        return f"PLAN.done({name!r})"
    return f"moss codex run {plan._file} -- done {name}"


# ── writing ──────────────────────────────────────────────────────────


def _record(plan: Plan, name: str, op: str) -> None:
    if name not in plan.tasks:
        raise KeyError(f"no task named {name!r} in {plan.name!r}")
    path = _store(plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "op": op,
        "task": name,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


# ── the command line ─────────────────────────────────────────────────


def _main(plan: Plan) -> int:
    args = sys.argv[1:]
    command = args[0] if args else "status"
    if command == "status":
        print(_status(plan))
        return 0
    if command in ("done", "reopen"):
        if len(args) < 2:
            print(f"{command}: name one task", file=sys.stderr)
            return 2
        _record(plan, args[1], command)
        print(_status(plan))
        return 0
    print(
        f"unknown command {command!r}; use status | done <task> | reopen <task>",
        file=sys.stderr,
    )
    return 2
