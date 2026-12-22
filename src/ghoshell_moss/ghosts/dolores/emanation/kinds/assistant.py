"""Assistant — the ego's resident assistant emanation.

An assistant is the ego's own helper that stays parked on dsh and talks to the human
through the mesh node channels it holds. It is not a task run: there is no TTL, no
auto-archive, no clock that ends the wait — only ``stop`` or the module closing ends it.

Its identity is a memento line: owner ``assistant``, branch = the instance name; the
branch directory holds an ``AGENTS.md`` prompt (may be empty). The human sees the dsh
session under the title given at ``create`` (not the auto-generated ``Δ kind/name``).

The node channels it holds are a **mesh proxy group** whose name is derived from the
assistant name (``assistant/<name>``) — the group verbs live here, on this kind's own
channel, never on ``matrix.mesh`` and never as a CAP. ``create`` makes the group and
adds the named nodes; ``regroup`` replaces the whole membership later; the assistant's body
holds a proxy group channel whose virtual children are the group's proxies, refreshed
by the emanation shell's meta refresh (before observe + per turn).

A proxy belongs to one tree at a time: grouping it takes it off the ego's mesh at the
next meta refresh, and the assistant's own refresh picks it up once the ego has let it go.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import Field

from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection, DshSessionAnchor, DshSessionRef
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.blueprint import (
    EmanationInfo,
    EmanationLoop,
    EmanationLoopState,
    EmanationMeta,
    EmanationModule,
    EmanationOutput,
    EmanationSession,
    _Inbox,
    settle_session,
)
from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule
from ghoshell_moss.ghosts.dolores.emanation.scope import home_write_guard, normalize_scope
from ghoshell_moss.ghosts.dolores.emanation.workspace import (
    WorkspaceArbiter,
    WorkspaceClaim,
    WorkspaceOccupiedError,
)
from ghoshell_moss.ghosts.dolores.mementos import DoloresMementoManager, MementoControl
from ghoshell_moss.message import Message

__all__ = [
    "ASSISTANT_OWNER",
    "PROMPT_FILE",
    "AssistantEmanation",
    "AssistantLoop",
    "AssistantModule",
    "assistant",
    "assistant_group",
    "assistant_room_name",
]

ASSISTANT_OWNER = "assistant"
"""Memento owner of every assistant line. The assistant's name is the branch name."""

PROMPT_FILE = "AGENTS.md"
"""The prompt file in the branch directory — the assistant's own instruction, may be empty."""

_TITLE_LIMIT = 120
_NAME_LIMIT = 48
_GROUP_PREFIX = "assistant/"


def assistant_group(name: str) -> str:
    """The mesh proxy group this assistant owns — derived from its name, never configured."""
    return f"{_GROUP_PREFIX}{name}"


def assistant_room_name(name: str) -> str:
    return f"assistant-{name}"


def _one_line(text: str, limit: int = 120) -> str:
    return " ".join((text or "").split())[:limit]


def _split_nodes(nodes: str) -> list[str]:
    """``"file_editor, terminal"`` → ["file_editor", "terminal"]; empty → []."""
    return [part.strip() for part in (nodes or "").split(",") if part.strip()]


# ── the loop ─────────────────────────────────────────────────────────────────


class AssistantLoop(EmanationLoop):
    """One resident assistant: a line, a prompt, a proxy group and a session that waits."""

    def __init__(
            self,
            *,
            info: EmanationInfo,
            title: str,
            description: str,
            group: str,
            project_home: Path,
            ghost_home: Path | None = None,
            workspace: Path | None = None,
            claim: WorkspaceClaim | None = None,
            logger: logging.Logger | None = None,
    ) -> None:
        self._info = info
        self._title = title
        self._description = description
        self._group = group
        self._project_home = Path(project_home)
        self._ghost_home = Path(ghost_home) if ghost_home is not None else None
        self._workspace = Path(workspace) if workspace is not None else None
        self._claim = claim
        self._logger = logger or logging.getLogger("moss.emanation.assistant")
        # No wait ceiling: a resident assistant is parked until a message comes or it is stopped.
        super().__init__(ttl=float("inf"))
        self._run_id = f"{info.unique_name}#{uuid.uuid4().hex[:8]}"
        self._session: EmanationSession | None = None
        self._closed = False
        self._parked = False
        self._turn_number: int | None = None
        self._committed_turn = 0
        self._commits = 0
        self._known_members: set[str] = set()
        self._last_coord = ""

    # ── identity ─────────────────────────────────────────────────────────────

    @property
    def id(self) -> str:
        return self._run_id

    @property
    def info(self) -> EmanationInfo:
        return self._info

    @property
    def title(self) -> str:
        return self._title

    @property
    def group(self) -> str:
        return self._group

    @property
    def workspace(self) -> Path | None:
        return self._workspace

    @property
    def parked(self) -> bool:
        return self._parked

    def running_session(self) -> EmanationSession | None:
        """Public-internal: the live transport while this run holds it open, else None."""
        return self._session

    def state_notice(self) -> str:
        if self._closed:
            return ""
        return "waiting" if self._parked else "running"

    @property
    def session(self) -> EmanationSession:
        if self._session is None:
            raise AttributeError(f"{self.unique_name} has no open session")
        return self._session

    def validate_against(self, module: EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")
        if not isinstance(module, AssistantModule):
            raise TypeError("an assistant loop runs only in an assistant module")

    def _signed(self, title: str) -> str:
        suffix = f" by emanation/assistant/{self._info.name}"
        head = (title or "").strip()
        room = max(1, _TITLE_LIMIT - len(suffix))
        return (head[:room].rstrip() or "session") + suffix

    # ── the run ──────────────────────────────────────────────────────────────

    async def run(
            self,
            module: EmanationModule,
            anchor: DshSessionAnchor | None,
            output: Callable[[EmanationOutput], None],
    ) -> None:
        if not isinstance(module, AssistantModule):
            raise TypeError("an assistant loop runs only in an assistant module")
        control = module.mementos.control(
            ASSISTANT_OWNER, self._info.name, or_create=True, logger=module.logger,
        )
        await control.ensure_branch(description=self._description, metatype="assistant")
        prompt = await self._read_prompt(control)
        channels = module.assistant_channels(self._group)
        session = await module.new_emanation_session(
            name=self._info.name,
            description=self._description,
            position_paragraphs=self._position_paragraphs(prompt),
            anchor=anchor,
            writable=self._workspace,
            channels=channels,
            main_commands=self._main_commands(module, control, output),
            epoch_context={"assistant_motive": self._motive_messages},
            title=self._title,
        )
        self._session = session
        self._bind_tasks(getattr(module, "connection", None), logger=self._logger)
        try:
            async with session:
                try:
                    self._known_members = await module.group_members(self._group)
                    end_reason = ""
                    try:
                        while True:
                            output(self.new_output(EmanationLoopState.idled, self._park_text()))
                            self._parked = True
                            try:
                                payload = await self._park(session)
                            finally:
                                self._parked = False
                            if payload is None:
                                break
                            await self._run_turn(session, payload, module)
                    except asyncio.CancelledError as exc:
                        end_reason = (str(exc.args[0]).strip() if exc.args else "") or "stopped"
                        raise
                    except Exception as error:
                        end_reason = f"error: {type(error).__name__}"
                        raise
                    finally:
                        # A stopped or failed loop still ends a conversation: record the span
                        # that no commit has covered yet, so the line never stops mid-span.
                        await self._final_commit(module, control, output, end_reason)
                finally:
                    await settle_session(session, label=f"assistant {self._info.name}")
        finally:
            self._closed = True
            self._session = None
            if self._claim is not None:
                self._claim.release()
                self._claim = None

    async def _read_prompt(self, control: MementoControl) -> str:
        try:
            path = await control.branch_path()
            file = Path(path) / PROMPT_FILE
            if file.is_file():
                return file.read_text(encoding="utf-8").strip()
        except Exception:
            self._logger.warning(
                "assistant: could not read the prompt file for %s", self.unique_name, exc_info=True,
            )
        return ""

    def _turn_inputs(self, payload: _Inbox | Message) -> list[Message]:
        if isinstance(payload, _Inbox):
            drained = payload
        else:
            drained = _Inbox(
                messages=[], others=[],
                hint=payload if isinstance(payload, Message) else None,
            )
        inputs: list[Message] = []
        for message in drained.messages:
            inputs.append(Message.new(
                tag="messagebox_message",
                attributes={
                    "from": message.sender,
                    "room": message.room,
                    "seq": str(message.seq),
                },
            ).with_content(message.body or "(empty)"))
        if drained.others:
            inputs.append(Message.new(
                tag="messagebox_hint",
                attributes={"rooms": ", ".join(drained.others)},
            ).with_content(
                "Other rooms with unread messages: " + ", ".join(drained.others)
            ))
        if not inputs and drained.hint is not None:
            inputs.append(drained.hint)
        return inputs

    async def _run_turn(
            self,
            session: EmanationSession,
            payload: _Inbox | Message,
            module: AssistantModule,
    ) -> None:
        from ghoshell_moss.ghosts.dolores.emanation.session import EmanationForeignTurnError

        inputs = self._turn_inputs(payload)
        changed = await self._group_change(module)
        if changed is not None:
            inputs.append(changed)
        if not inputs:
            return
        await session.inject(inputs)
        try:
            result = await session.steer([self._wake_message()])
        except EmanationForeignTurnError:
            self._logger.info(
                "assistant %s: a foreign turn ended; going back to wait", self.unique_name,
            )
            return
        self._turn_number = getattr(result, "turn", None)

    async def _group_change(self, module: AssistantModule) -> Message | None:
        """Name the group's membership change since the last wake, if any."""
        current = await module.group_members(self._group)
        if current == self._known_members:
            return None
        added = sorted(current - self._known_members)
        removed = sorted(self._known_members - current)
        self._known_members = current
        parts = []
        if added:
            parts.append("added: " + ", ".join(added))
        if removed:
            parts.append("removed: " + ", ".join(removed))
        now = ", ".join(sorted(current)) or "(empty)"
        text = f"mesh proxy group `{self._group}` changed — {'; '.join(parts)}. Now: {now}."
        return Message.new(tag="assistant_group", attributes={"group": self._group}).with_content(text)

    def _wake_message(self) -> Message:
        return Message.new(tag="assistant_wake").with_content(
            "A message-box update — new messages are in the inputs above."
        )

    # ── the line ─────────────────────────────────────────────────────────────

    async def _cut_ref(self) -> DshSessionRef | None:
        session = self._session
        if session is None:
            return None
        anchor = await session.to_anchor()
        end_turn = anchor.turn if anchor.turn is not None else self._turn_number
        if end_turn is None or end_turn <= self._committed_turn:
            return None
        return DshSessionRef(
            session_id=anchor.session_id,
            start_turn=self._committed_turn,
            end_turn=end_turn,
            end_seq=anchor.seq,
        )

    async def _record_commit(
            self,
            module: AssistantModule,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
            title: str,
            body: str = "",
    ) -> str:
        title = (title or "").strip()[:_TITLE_LIMIT]
        if not title:
            return "[assistant] commit needs a title"
        ref = await self._cut_ref()
        if ref is None:
            return "[assistant] commit skipped: no new span since the last record"
        signed = self._signed(title)
        note = f"{signed}\n\n{body.strip()}" if body.strip() else signed
        written = await control.commit(
            note, op="assistant", anchor=ref, metadata=self._trace_metadata(),
        )
        if written is None:
            return "[assistant] commit skipped: the line refused the write"
        self._committed_turn = ref.end_turn
        self._commits += 1
        coord = await self._coord(control, written)
        self._last_coord = coord
        output(self.new_output(
            EmanationLoopState.progress,
            Message.new(tag="assistant_committed", attributes=self._act_attributes(coord=coord))
            .with_messages(
                Message.new(tag="title").with_content(title),
                Message.new(tag="coord").with_content(coord),
            ),
        ))
        module.report_commit(self._info.name, title)
        return f"[assistant] committed at `{coord}`"

    async def _coord(self, control: MementoControl, ref) -> str:
        index = await control.branch_index()
        return f"{index}-{ref.seq}" if index is not None else f"?-{ref.seq}"

    async def _final_commit(
            self,
            module: AssistantModule,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
            reason: str,
    ) -> None:
        """Leave the uncommitted span on the line when the loop ends (stop, error or return)."""
        title = "session end" + (f" — {reason}" if reason else "")
        try:
            receipt = await self._record_commit(
                module, control, output, title,
                "Auto-committed when the assistant loop ended.",
            )
            if receipt.startswith("[assistant] committed"):
                self._logger.info("assistant %s: %s", self.unique_name, receipt)
        except Exception:
            self._logger.warning(
                "assistant: final commit failed for %s", self.unique_name, exc_info=True,
            )

    def _act_attributes(self, *, coord: str = "") -> dict[str, str]:
        attributes = {
            "owner": ASSISTANT_OWNER,
            "assistant": self._info.name,
            "group": self._group,
            "commits": str(self._commits),
        }
        if coord:
            attributes["coord"] = coord
        return attributes

    def _trace_metadata(self) -> dict[str, Any]:
        return {
            "emanation": {
                "kind": self._info.kind,
                "name": self._info.name,
            },
            "assistant": self._info.name,
            "group": self._group,
        }

    # ── the words ────────────────────────────────────────────────────────────

    def _motive_messages(self) -> list[Message]:
        where = f"; last `{self._last_coord}`" if self._last_coord else ""
        text = (
            f"assistant: `{self._info.name}` (owner `{ASSISTANT_OWNER}`), {self._commits} commit(s){where}\n"
            f"title: {self._title}\n"
            f"group: `{self._group}`"
        )
        return [Message.new(
            tag="assistant_motive",
            attributes={
                "name": self._info.name,
                "title": self._title,
                "group": self._group,
                "commits": str(self._commits),
            },
        ).with_content(text)]

    def _position_paragraphs(self, prompt: str) -> list[str]:
        paragraphs = [
            (
                f"You are the assistant `{self._info.name}` — a resident emanation, not a task "
                "run. You stay parked until a message arrives; there is no timer that ends you. "
                "The line you are on is owner `" + ASSISTANT_OWNER + "`, branch `" + self._info.name + "`."
            ),
            (
                "Body: the `messagebox` read/send face and the `proxies` group are the organs. "
                "`proxies`'s virtual children are the mesh node channels you were given — mount "
                "one before using it; the proxy group's membership is refreshed before each "
                "observation and per turn."
            ),
            (
                "Messages arrive as `<messagebox_message>` inputs; the ego is `ghost/<name>`. "
                "Answer with `send(room=…)` when a message needs one. Do not poll or sleep to "
                "wait: end the turn with `wait_next` — the loop waits for the next message and "
                "wakes you with it. A `<assistant_group>` input announces a change in the mesh "
                "proxy group (the ego regrouped it)."
            ),
            (
                "`commit(title, text__=…)` records a span on your line whenever there is a "
                "record to leave; its title is also reported to the ego's message-box room."
            ),
        ]
        if self._workspace is not None:
            paragraphs.append(
                f"Assigned workspace: `{self._workspace}` — keep your writes there (a "
                "convention); reads reach the whole project."
            )
        if prompt:
            paragraphs.append(
                "Your prompt (the line's AGENTS.md), verbatim:\n" + prompt
            )
        return paragraphs

    def _park_text(self) -> str:
        return (
            f"[assistant] `{self._info.name}` waiting — {self._commits} commit(s). "
            "No TTL: this run waits until a message comes or it is stopped."
        )

    def _main_commands(
            self,
            module: AssistantModule,
            control: MementoControl,
            output: Callable[[EmanationOutput], None],
    ) -> Callable[[Any], None]:
        def _install(channel: Any) -> None:
            @channel.build.command()
            async def commit(title: str, text__: str = "") -> str:
                """Record a span on this assistant's line.

                :param title: one line naming the record.
                :param text__: the record body.
                """
                return await self._record_commit(module, control, output, title, text__)

        return _install


# ── the module ───────────────────────────────────────────────────────────────


class AssistantModule(AbsEmanationModule[AssistantLoop]):
    """The assistant kind's custody: lines, prompts, proxy groups, and resident runs."""

    def __init__(
            self,
            *,
            meta: EmanationMeta,
            connection: DshConnection,
            context: DoloresContext,
            mementos: DoloresMementoManager,
            arbiter: WorkspaceArbiter,
            container: Any = None,
            logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(
            meta=meta, connection=connection, context=context, logger=logger,
            container=container,
        )
        self._mementos = mementos
        self._arbiter = arbiter
        self._owner_memento = None
        self._claims: dict[str, WorkspaceClaim] = {}

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def _open(self) -> None:
        owner = self._mementos.get(ASSISTANT_OWNER, or_create=True)
        await owner.__aenter__()
        self._owner_memento = owner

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

    # ── mesh proxy groups (hidden inside the kind) ───────────────────────────

    def _matrix(self) -> Any:
        container = self._container
        if container is None:
            return None
        try:
            from ghoshell_moss.core.blueprint.matrix import Matrix

            return container.get(Matrix)
        except Exception:
            return None

    async def _network(self) -> Any:
        matrix = self._matrix()
        if matrix is None:
            return None
        try:
            return await matrix.network()
        except Exception:
            self._logger.warning("assistant: could not reach the mesh network", exc_info=True)
            return None

    def _alias_to_address(self, matrix: Any) -> dict[str, str]:
        """alias → address from the naming authority (live spawned nodes)."""
        if matrix is None:
            return {}
        try:
            return {alias: address for address, alias in matrix.project.nodes.spawned_nodes().items() if alias}
        except Exception:
            return {}

    def _proxy_name_index(self, net: Any) -> dict[str, str]:
        """address → proxy channel name (what ``channel_proxies(group)`` matches on)."""
        try:
            return {address: proxy.name() for address, proxy in net.channel_proxies().items()}
        except Exception:
            return {}

    async def group_members(self, group: str) -> set[str]:
        """The group's live members as mesh branch aliases (what the ego sees)."""
        net = await self._network()
        if net is None:
            return set()
        matrix = self._matrix()
        spawned = matrix.project.nodes.spawned_nodes() if matrix is not None else {}
        try:
            proxies = net.channel_proxies(group=group)
        except Exception:
            return set()
        members: set[str] = set()
        for address, proxy in proxies.items():
            alias = spawned.get(address) if spawned else None
            members.add(alias or proxy.name())
        return members

    def new_proxy_group_channel(self, group: str):
        """The body channel whose virtual children are the group's proxies."""
        from ghoshell_moss.channels.matrix_channel import build_mesh_proxy_group_channel

        return build_mesh_proxy_group_channel(group, name="proxies")

    def assistant_channels(self, group: str) -> list:
        container = self._container
        if container is None:
            return []
        try:
            return [self.new_proxy_group_channel(group)(container)]
        except Exception:
            self._logger.warning("assistant: could not build the proxy group channel", exc_info=True)
            return []

    # ── message box ──────────────────────────────────────────────────────────

    def _message_bus(self):
        container = self._container
        if container is None:
            return None
        try:
            from ghoshell_moss.core.blueprint.message_bus import MessageBus

            return container.get(MessageBus)
        except Exception:
            return None

    def room_address(self, name: str) -> str:
        return f"ghost/{self._ctx.name}:{assistant_room_name(name)}"

    def _ensure_room(self, name: str, description: str) -> str:
        bus = self._message_bus()
        if bus is None:
            return ""
        try:
            box = bus.account(f"ghost/{self._ctx.name}")
            room = box.room(assistant_room_name(name))
            room.set_description(description)
            return room.address
        except Exception as error:
            self._logger.info("assistant: room for %s not set up: %s", name, error)
            return ""

    def report_commit(self, name: str, title: str) -> None:
        """Report one commit title to the assistant's message-box room (system message)."""
        bus = self._message_bus()
        if bus is None:
            return
        try:
            address = self.room_address(name)
            sender = bus.account(f"ghost/{self._ctx.name}")
            sender.send(address, f"commit: {title}")
        except Exception:
            self._logger.info("assistant: could not report the commit title for %s", name, exc_info=True)

    def _notify_inbox(self, name: str, text: str) -> None:
        bus = self._message_bus()
        if bus is None:
            return
        try:
            address = f"emanation/{self.meta.kind()}/{name}"
            bus.account(address)
            sender = bus.account(None)
            sender.send(address, text)
        except Exception:
            self._logger.info("assistant: could not notify the inbox of %s", name, exc_info=True)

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

    def live_for(self, name: str) -> AssistantLoop | None:
        for bucket in (self._running_loops, self._pending_loops):
            loop = bucket.get(name)
            if isinstance(loop, AssistantLoop):
                return loop
        return None

    # ── the verbs ────────────────────────────────────────────────────────────

    async def create(
            self,
            name: str,
            title: str,
            description: str,
            prompt: str = "",
            nodes: str = "",
            workspace: str = "",
    ) -> str:
        raw_name = (name or "").strip()
        if not raw_name or "/" in raw_name or len(raw_name) > _NAME_LIMIT:
            return "[assistant] the name must be one token without '/'"
        clean_title = _one_line(title, _TITLE_LIMIT)
        clean_desc = _one_line(description)
        if not clean_title:
            return "[assistant] title is required — it is what the human sees in the session list"
        if not clean_desc:
            return "[assistant] description is required — one line on what this assistant does"
        if self.live_for(raw_name) is not None:
            return f"[assistant] `{raw_name}` already exists — stop it first"
        try:
            info = self.meta.new_info(raw_name, description=clean_desc)
        except Exception as error:
            return f"[assistant] invalid name `{raw_name}`: {error}"
        group = assistant_group(raw_name)

        claim_handle: WorkspaceClaim | None = None
        if (workspace or "").strip():
            try:
                scope = normalize_scope(workspace, self._ctx.project_home)
            except ValueError as error:
                return f"[assistant] {error}"
            guarded = home_write_guard(scope, self._ctx.project_home, self._ctx.ghost_home)
            if guarded is not None:
                return f"[assistant] {guarded}"
            try:
                claim_handle = self._arbiter.claim(f"{self.meta.kind()}/{raw_name}", scope)
            except WorkspaceOccupiedError as error:
                return f"[assistant] {error}"

        control = self.mementos.control(ASSISTANT_OWNER, raw_name, or_create=True, logger=self._logger)
        try:
            handle = await control.ensure_branch(description=clean_desc, metatype="assistant")
            branch_dir = getattr(handle, "path", None) or await control.branch_path()
            if prompt.strip():
                Path(branch_dir, PROMPT_FILE).write_text(prompt.strip() + "\n", encoding="utf-8")
        except Exception as error:
            if claim_handle is not None:
                claim_handle.release()
            return f"[assistant] could not open the line `{raw_name}`: {error}"

        net = await self._network()
        if net is not None:
            try:
                net.create_proxy_group(group)
                names = _split_nodes(nodes)
                if names:
                    resolved = await self._resolve_for_network(net, names)
                    net.add_to_proxy_group(group, *resolved)
            except Exception as error:
                self._logger.warning("assistant: proxy group `%s` set up failed: %s", group, error)
        self._ensure_room(raw_name, clean_desc)

        loop = AssistantLoop(
            info=info,
            title=clean_title,
            description=clean_desc,
            group=group,
            project_home=self._ctx.project_home,
            ghost_home=self._ctx.ghost_home,
            workspace=claim_handle.path if claim_handle is not None else None,
            claim=claim_handle,
            logger=self._logger,
        )
        try:
            receipt = await self.add(loop)
        except Exception as error:
            if claim_handle is not None:
                claim_handle.release()
            return f"[assistant] could not start `{raw_name}`: {error}"
        if claim_handle is not None:
            self._claims[raw_name] = claim_handle
        return f"[assistant] {receipt}; group `{group}`, title `{clean_title}`"

    async def _resolve_for_network(self, net: Any, items: list[str]) -> list[str]:
        """Map the ego's mesh branch aliases to the proxy names ``channel_proxies`` matches.

        A grouped proxy leaves the default ``channel_proxies()`` read, so an alias already
        grouped elsewhere falls back to the proxy naming rule: ``address.replace('/', '_')``.
        """
        matrix = self._matrix()
        aliases = self._alias_to_address(matrix)
        proxy_index = self._proxy_name_index(net)  # address → proxy.name() (ungrouped proxies)
        resolved: list[str] = []
        for item in items:
            address = aliases.get(item)
            if address is not None:
                resolved.append(proxy_index.get(address) or address.replace("/", "_"))
            else:
                resolved.append(proxy_index.get(item) or item)
        return resolved

    async def regroup(self, name: str, nodes: str = "") -> str:
        """Replace a live assistant's proxy group membership — drop, recreate, add.

        Grouped proxies leave the ego's mesh at the ego shell's next meta refresh; the
        assistant picks the new membership up on its own next refresh and is told through
        its inbox. Passing no nodes empties the group.
        """
        raw_name = (name or "").strip()
        items = _split_nodes(nodes)
        loop = self.live_for(raw_name)
        if loop is None:
            return f"[assistant] `{raw_name}` is not live"
        net = await self._network()
        if net is None:
            return "[assistant] no mesh network is reachable"
        resolved = await self._resolve_for_network(net, items)
        try:
            net.drop_proxy_group(loop.group)
            net.create_proxy_group(loop.group)
            if resolved:
                net.add_to_proxy_group(loop.group, *resolved)
        except Exception as error:
            return f"[assistant] could not regroup `{loop.group}`: {error}"
        now = ", ".join(items) or "(empty)"
        self._notify_inbox(
            raw_name, f"mesh proxy group `{loop.group}` regrouped — now: {now}",
        )
        return f"[assistant] `{loop.group}` is now: {now}"

    def facade(self, name: str) -> str:
        raw_name = (name or "").strip()
        loop = self.live_for(raw_name)
        if loop is None:
            return f"[assistant] `{raw_name}` is not live"
        session = loop.running_session()
        if session is None:
            return f"[assistant] `{raw_name}` has no open session right now"
        try:
            shell = session.shell
            metas = shell.channel_metas(available_only=True)
            lines = [f"assistant `{raw_name}` — channels:"]
            for path, meta in metas.items():
                lines.append(f"  {path}: {getattr(meta, 'description', '') or ''}")
            return "\n".join(lines)
        except Exception as error:
            return f"[assistant] could not read the facade of `{raw_name}`: {error}"

    # ── the channel ──────────────────────────────────────────────────────────

    def build_ego_channel(self, channel: PrimeChannel) -> PrimeChannel:
        @channel.build.command(always_observe=True)
        async def create(
                name: str,
                title: str,
                description: str,
                prompt: str = "",
                nodes: str = "",
                workspace: str = "",
        ) -> str:
            """Create a resident assistant — a long-lived emanation that stays parked on dsh.

            The assistant is the ego's helper, visible to the human under the given `title`
            (required — it is the dsh session name). Its identity is the memento line
            `assistant/<name>`; `prompt` is written to that branch's `AGENTS.md` (may be
            empty). The node channels it holds are a mesh proxy group named `assistant/<name>`:
            `nodes` is a comma-separated list of mesh branch names (e.g. `file_editor`),
            resolved to the live proxies and put into the group. `workspace` is optional.

            The assistant is queued and starts at your next step edge, forked from that edge.
            It does not expire: park it with `wait_next` and it waits for the next message.

            :param name: one token, the instance name and the last half of its address.
            :param title: what the human sees in the session list — required, named, readable.
            :param description: one line — what this assistant does.
            :param prompt: its `AGENTS.md` prompt text; empty keeps the branch's existing file.
            :param nodes: comma-separated mesh branch names to put into its proxy group.
            :param workspace: optional writable tree for this assistant.
            """
            return await self.create(name, title, description, prompt, nodes, workspace)

        @channel.build.command(always_observe=True)
        async def regroup(name: str, nodes: str = "") -> str:
            """Replace a live assistant's mesh node channels — the whole membership.

            A regroup drops the group and recreates it with exactly these nodes (empty
            empties it). The ego's mesh releases the proxies at its next meta refresh; the
            assistant picks up the change on its own next refresh, and its inbox is told.

            :param name: the assistant's instance name.
            :param nodes: comma-separated mesh branch names (e.g. `file_editor`); empty
                means the assistant holds no node channel.
            """
            return await self.regroup(name, nodes)

        @channel.build.command(always_observe=True)
        async def facade(name: str) -> str:
            """Read a live assistant's shell facade — its channels and what they are.

            :param name: the assistant's instance name.
            """
            return self.facade(name)

        return channel


# ── the declaration ──────────────────────────────────────────────────────────


class AssistantEmanation(EmanationMeta):
    """A resident assistant emanation — the ego's helper holding mesh node channels."""

    default_child: bool = Field(
        default=True,
        description=(
            "Load this kind at boot and keep its channel in the default child set."
        ),
    )
    description: str = Field(
        default=(
            "Resident assistant — a long-lived emanation parked on dsh that holds a mesh "
            "proxy group's node channels and talks to the human through them."
        ),
        description="Why/when the ego should use this kind.",
    )
    ego_instruction: str = Field(
        default=(
            "## Assistant (resident)\n"
            "\n"
            "`create(name, title, description, prompt=\"\", nodes=\"\", workspace=\"\")` opens a "
            "resident assistant and returns at once; the run starts at your next step edge "
            "forked from that edge and stays parked on dsh — no TTL, no auto-archive; `stop` is "
            "the ending. `title` is required: it is what the human sees in the dsh session list. "
            "The node channels the assistant holds live in a mesh proxy group named "
            "`assistant/<name>` — `nodes` is a comma-separated list of mesh branch names "
            "(e.g. `file_editor`); `regroup(name, nodes)` replaces the whole membership "
            "later. A grouped proxy leaves `matrix.mesh` at your next meta refresh (the "
            "handover is a lifecycle event, not instant). `facade(name)` reads the live shell "
            "facade. Send a message with `emanations:send`; the assistant may also be spoken "
            "to by the human in dsh web. Commit titles are reported to the message-box room "
            "`assistant-<name>`."
        ),
        description="How to use this kind's channel.",
    )

    def factory(self, container) -> AssistantModule:
        from ghoshell_moss.contracts.logger import get_moss_logger

        arbiter = container.get(WorkspaceArbiter)
        if arbiter is None:
            arbiter = WorkspaceArbiter()
        return AssistantModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
            mementos=container.force_fetch(DoloresMementoManager),
            arbiter=arbiter,
            container=container,
            logger=get_moss_logger(),
        )


assistant = AssistantEmanation()
