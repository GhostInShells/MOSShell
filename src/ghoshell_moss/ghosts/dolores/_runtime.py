import asyncio
import contextlib
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from ghoshell_common.helpers import import_from_path
from ghoshell_container import Contracts
from typing_extensions import Self

from ghoshell_moss.core.blueprint.ghost import Ghost, GhostEvent, GhostMeta, Logos
from ghoshell_moss.core.blueprint.host import MossSystemPrompter
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Mindflow, Priority, Signal, Thinking
from ghoshell_moss.core.blueprint.shell_trajectory import MShellContextFacade
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel
from ghoshell_moss.core.concepts.shell import MOSShell
from ghoshell_moss.ground import DefaultGroundSet
from ghoshell_moss.message import Message

from ._ego import DoloresEgo, EgoState
from ._ego_memento import EgoMementoManager
from ._meta import DoloresProviderSpec
from ._startup import StartupDoc
from .configs import DoloresConfigStore
from .constants import DOLORES_META_DIRECTORY
from .context import DoloresContext
from .emanation.task import EmanationTasks
from .journal.contract import DoloresJournal
from .mementos import DoloresMementoManager, EGO_OWNER
from .mindset.ego_lifecycle_bus import EgoLifecycleBus
from .mindset.idle import SayLater, WhenMindflowIdle, parse_idle_spec
from .mindset.prompter import (
    DefaultPrompterKeys,
    PromptError,
    PromptManager,
    render_text,
)

if TYPE_CHECKING:
    from ghoshell_moss.core.blueprint.channel_builder import MutableChannel
    from ghoshell_moss.core.concepts.channel import Channel
    from ghoshell_moss.deepseek_harness.v0_2_0 import DshLauncher
    from ghoshell_moss.services.webview import WebViewServer

    from ._ego import DoloresConfig
    from ._meta import DoloresMeta
    from .emanation.blueprint import EmanationsManager
    from .mindset.ego_lifecycle import StepEndEvent
    from .mindset.routine import RoutinesManager
    from .model_channel import ModelOrgan

__all__ = ["Dolores"]

from ._prompts import (
    DOLORES_ACTION_PROTOCOL,
    DOLORES_INCEPTION_TEMPLATE,
    DOLORES_INSTRUCTION_END,
)

# ego 轨迹索引的 owner 名. memento home 归 DoloresMementos 管; 名字进坐标, 不能从路径猜.

# settings.yaml 里承载默认模型的 section 名 (dsh-agent-default-model 的 settings namespace).
# 该段由 ghost 在首次 seed 时按 DoloresMeta.default_model 一次性写入, 之后归 ghost home 自治
# (dsh web Models 面可编辑). 多模态是现代模型默认, 不再做视觉强改.
_SETTINGS_MODEL_SECTION = "agent-default-model"
_SETTINGS_FILE = "settings.yaml"
_PI_AI_ID = "llm-pi-ai"
# Shape that can be written as a YAML plain scalar; everything else becomes a JSON-quoted
# string (still a legal YAML scalar).
_PLAIN_SCALAR = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# What a hook answers when it refuses to be replaced: the current one stays installed.
_IDLE_KEPT = "idle hook not replaced: the current hook refused to dispose"

# -- the ghost plugin (a dsh bundle) -------------------------------------------
# Package name / entry id / install path are three faces of one fact: they correspond to
# dsh_plugin/{package.json,cordis.patch.yml}, so they move together.
_DSH_PLUGIN_NAME = "@local/moss-dolores-ghost"
_DSH_PLUGIN_ENTRY = "dolores-ghost-plugin"
# The session verbs (anchor / chat off record / session read) ship in the ghoshell-dsh bundle.
# It is a second package on purpose: those verbs belong to dsh sessions in general, not to this
# ghost, and a ghost that wants them installs them instead of reimplementing them.
_DSH_SERVICE_NAME = "@local/ghoshell-dsh"
# The page bridge bundle shares the same built-in/installed lifecycle as the two above.
_DSH_BRIDGE_NAME = "@local/ghoshell-dsh-bridge"
_BUILTIN_KERNEL_BUNDLES: tuple[str, ...] = (
    _DSH_PLUGIN_NAME,
    _DSH_SERVICE_NAME,
    _DSH_BRIDGE_NAME,
)
# The previous generation copied a bare .ts into the profile dir and registered it by
# relative path in the profile patch. Migration removes exactly those two things.
_LEGACY_PLUGIN_FILE = "moss-dolores-ghost-plugin.ts"


def _kernel_has_builtin_plugins() -> bool:
    """Whether an installed ghoshell-dolores-kernel ships these bundles in its web profile.

    Defensive on purpose: an absent or broken optional package must leave the copied-bundle
    path exactly as it was.
    """
    try:
        kernel_runtime = importlib.import_module("ghoshell_dolores_kernel.runtime")
        checker = getattr(kernel_runtime, "has_builtin_plugins", None)
        return bool(checker()) if callable(checker) else False
    except Exception:
        return False

# Host-plane suppressions (dsh web is not the first citizen). These are the *ghost's*
# policy, so they stay in the ghost's own profile patch instead of our bundle's patch:
# the profile layer is applied after every bundle, which is what keeps them revisable.
_SUPPRESSIONS_NOTE = (
    "# Suppress host-plane entries (dsh web is not the first citizen):\n"
    "#   ui-deliverables      -- ui:deliverable-file-references (markdown file refs, conflicts with CTML-first)\n"
    "#   file-reference-local -- context:file-reference (@path input syntax; ghost input comes from moments)\n"
    "#   session-log-deepseek -- uploads the canonical session log to the official DeepSeek API; a\n"
    "#     ghost home holds other people's conversations, so it stays off by default.\n"
    "# web-surface (app:web-surface) is shadowed empty by the plugin in agent scope; harness:source stays.\n"
)
_PROFILE_SUPPRESSIONS: tuple[str, ...] = (
    "ui-deliverables",
    "file-reference-local",
    "session-log-deepseek",
)

# Strip types with node's own API -- no toolchain, no dependency. `mode: strip` replaces type
# syntax with spaces, so byte offsets survive and a runtime stack trace still points at the
# source line.
_STRIP_TYPES_SCRIPT = (
    "const {stripTypeScriptTypes} = require('node:module');"
    "const fs = require('node:fs');"
    "process.stdout.write(stripTypeScriptTypes(fs.readFileSync(0, 'utf8'), {mode: 'strip'}));"
)


def _yaml_scalar(value: str) -> str:
    return value if _PLAIN_SCALAR.fullmatch(value) else json.dumps(value)


def _seed_model_section(text: str, provider: str, model: str) -> str | None:
    """Append the ``agent-default-model`` section if it is absent — otherwise return ``None``.

    **Seed-once, never overwrite.** The settings doc is owned by dsh (and by whoever is driving
    the Models page); once the section exists, the ghost home owns the choice. Returning None
    tells the caller to leave the file untouched. Textual on purpose: dsh's YAML 1.2 emitter and
    PyYAML's YAML 1.1 round-trip disagree on tokens like ``off`` (bool vs string), so we never
    rewrite bytes we did not place.
    """
    header = f"{_SETTINGS_MODEL_SECTION}:"
    if any(line.rstrip() == header for line in text.splitlines()):
        return None
    lines = text.splitlines()
    if lines and lines[-1].strip():
        lines.append("")
    lines.append(header)
    lines.append(f"  provider: {_yaml_scalar(provider)}")
    lines.append(f"  model: {_yaml_scalar(model)}")
    return "\n".join(lines) + "\n"


class _JsExpression(str):
    """A YAML `!!js` scalar -- an expression dsh evaluates when it composes the profile."""


yaml.SafeDumper.add_representer(
    _JsExpression,
    lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:js", str(value)),
)

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _env_name(declared: str) -> str:
    """Turn a ``$NAME`` declaration into the bare name the patch has to carry.

    The ``$`` is the marker that says "this is the *name* of a process-environment fact, not
    the fact". The value belongs to the machine, so it is never written down; a declaration
    without the marker is refused instead of guessed at, because silence here is exactly how
    a literal endpoint ended up frozen in a file.
    """
    text = declared.strip()
    if not text.startswith("$"):
        raise ValueError(
            f"provider env reference {declared!r} must be written as '${declared}': the "
            f"declaration names the environment variable, it never holds its value"
        )
    name = text[1:]
    if not _ENV_NAME.fullmatch(name):
        raise ValueError(
            f"provider env reference {declared!r} is not a valid environment variable name"
        )
    return name


def _render_provider_block(providers: list[DoloresProviderSpec]) -> dict:
    """Project the meta's provider declarations into pi-ai's `llm-pi-ai` config shape.

    Only **names** are written down. ``apiKeyEnv`` is a credential reference, and ``baseURL``
    stays an expression (``!!js process.env.<NAME>``) instead of the URL this process happens
    to see: a value frozen at seed time goes stale the moment the environment moves, and the
    home should carry names, not this machine's endpoint. A name that is unset at compose time
    evaluates to undefined, which is pi-ai's own "use the default endpoint".
    """
    out: dict[str, dict] = {}
    for spec in providers:
        entry: dict = {"apiKeyEnv": _env_name(spec.api_key_env)}
        if spec.base_url_env:
            entry["baseURL"] = _JsExpression(f"process.env.{_env_name(spec.base_url_env)}")
        if spec.models:
            entry["models"] = list(spec.models)
        if spec.display_name:
            entry["displayName"] = spec.display_name
        out[spec.route] = entry
    return {"providers": out}


def _patch_has_item(text: str, item_id: str) -> bool:
    """Whether a patch layer already carries a top-level item with this id."""
    pattern = r"^\s*-?\s*id:\s*" + re.escape(item_id) + r"\s*$"
    return re.search(pattern, text, re.MULTILINE) is not None


def _seed_suppressions(text: str) -> str:
    """Append the host-plane suppressions this ghost owns; unchanged text means already seeded.

    A fresh profile layer comes from dsh as a commented `[]`; that placeholder is replaced
    rather than appended to, because a bare `[]` followed by list items is not a document.
    """
    missing = [item for item in _PROFILE_SUPPRESSIONS if not _patch_has_item(text, item)]
    if not missing:
        return text
    lines = [line for line in text.splitlines() if line.strip() != "[]"]
    body = "\n".join(lines).rstrip("\n")
    block = "\n\n".join(f"- id: {item}\n  disabled: true" for item in missing)
    prefix = f"{body}\n\n" if body else ""
    return f"{prefix}{_SUPPRESSIONS_NOTE}{block}\n"


def _strip_legacy_insert(text: str) -> str | None:
    """Drop the top-level patch item that mounts the previous generation's relative-path plugin.

    Returns None when there is nothing to remove. Only a list item that carries our entry id
    **and** the legacy file name is removed -- an item the ghost has since rewritten is left
    alone, because this function's business is our own trace, not the file.
    """
    lines = text.splitlines(keepends=True)
    pattern = r"\s*-?\s*id:\s*" + re.escape(_DSH_PLUGIN_ENTRY) + r"\s*"
    index = next((i for i, line in enumerate(lines) if re.fullmatch(pattern, line)), None)
    if index is None:
        return None
    start = index
    while start > 0 and not re.match(r"^-(\s|$)", lines[start]):
        start -= 1
    if not re.match(r"^-(\s|$)", lines[start]):
        return None
    end = start + 1
    while end < len(lines) and not re.match(r"^-(\s|$)", lines[end]):
        end += 1
    if _LEGACY_PLUGIN_FILE not in "".join(lines[start:end]):
        return None
    return "".join(lines[:start] + lines[end:])


def _strip_types(target: Path) -> None:
    """Turn the bundle's typed entry into the JavaScript a `node_modules` entry must be.

    Node refuses to strip TypeScript under `node_modules`, so the installed copy has to be
    plain JavaScript while the source stays typed. `mode: strip` keeps every byte offset, so
    a runtime stack trace still points at the source line.
    """
    source = target / "index.ts"
    if not source.is_file():
        return
    code = _strip_typescript(source.read_text(encoding="utf-8"))
    (target / "index.js").write_text(code, encoding="utf-8")
    source.unlink()


def _strip_typescript(text: str) -> str:
    """Strip TypeScript syntax with node's own API -- no toolchain, no dependency."""
    node = os.environ.get("MOSS_NODE_BINARY", "").strip() or shutil.which("node")
    if not node:
        raise RuntimeError(
            "node was not found: the dsh plugin ships TypeScript and its installed copy must "
            "be JavaScript. Put node on PATH, or set MOSS_NODE_BINARY."
        )
    result = subprocess.run(
        [node, "-e", _STRIP_TYPES_SCRIPT],
        input=text,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "node could not strip the plugin's TypeScript:\n" + result.stderr[-2000:]
        )
    return result.stdout


class Dolores(Ghost):
    """Dolores — the second Ghost prototype runtime (DSH reasoning-core integration).

    Its lifecycle mounts a DshLauncher (reasoning core, via matrix.processes) and a DefaultGroundSet
    (ghost_home cognitive field), and holds an ego (DoloresEgo — the session/transaction bridge).
    think() delegates to ego.run_thinking() to drive dsh reasoning, yielding logos segment by segment;
    the articulator is managed here.
    """

    def __init__(
            self,
            *,
            meta: "DoloresMeta",
            home: Path,
            matrix: Matrix,
            shell: MOSShell,
            moss_prompter: "MossSystemPrompter",
    ):
        self._moss_prompter: MossSystemPrompter = moss_prompter
        self._meta = meta
        self._home = home
        self._matrix = matrix
        self._session = matrix.session
        self._shell = shell
        # The container the ghost's providers registered into is the matrix's own; never a
        # separate one, or the contracts it publishes land where nothing looks for them.
        self._container = self._matrix.container
        # launcher / ground are lazy — __init__ touches no httpx / matrix.processes / shell (side-effect free).
        self._dsh_launcher: DshLauncher | None = None
        self._ground_set: DefaultGroundSet | None = None
        # ghost home root frame — rendered once at boot, carried by the instruction slot.
        self._ground_text: str | None = None
        # memento: ego 轨迹索引 + 旁路服务. manager 由 ghost 持有, 同时注入 ego.
        self._memento_manager: EgoMementoManager | None = None
        # ego lifecycle bus — ghost-owned; modules see only the EgoLifecycle registry in IoC.
        self._lifecycle: EgoLifecycleBus | None = None
        # modules: registered by providers at bootstrap, started once at the born hook,
        # before fire_startup, so a module can listen to the startup phase itself.
        self._lifecycle_modules_started = False
        # emanation runtime — a ghost-level service: created and entered here, before the
        # channel tree is built, so kind channels and the mindflow nucleus share one instance.
        self._emanation_runtime: EmanationsManager | None = None
        # routines: runtime-mounted lifecycle behaviours. Built lazily when the routines
        # channel is first asked for (the lifecycle exists by then); closed before the stack.
        self._routines: RoutinesManager | None = None
        # The step-end listener that feeds the registry; released when this runtime closes.
        self._step_end_discard: Callable[[], None] | None = None
        # `ghost:stop_runtime(reboot=True)` asked the supervisor to bring the host back up.
        self._shutdown_reboot: bool = False
        # stop_runtime marks this flag; the turn/end hook consumes it and closes the matrix.
        # The command itself never closes mid-turn — the rest of the turn (commands, speech,
        # the final answer, the turn-end anchor) still has to run.
        self._stop_pending: bool = False
        # opening-context cache — rendered async by the ego at every epoch boundary through
        # ``refresh_memory`` and read synchronously by ``memories()``. ``_journal_view`` is the
        # ``<journal>`` that rides ``<memory>``; the memento is the ego's ``<memento>`` epoch
        # opening and never lives here.
        self._journal: DoloresJournal | None = None
        self._journal_view: str | None = None
        # ``<code_as_prompt>`` — the code space's face, rendered from the same function the
        # `cap` command prints. A second child of ``<memory>``, not a channel: what the space
        # declares belongs to cognition, not to something the model must remember to ask for.
        self._cap_view: str | None = None
        # <memory instanced_at> — the snapshot's absolute anchor, stored/rendered in UTC.
        self._memory_instanced_at: datetime | None = None
        self._exit_stack = contextlib.AsyncExitStack()
        self._ego: DoloresEgo | None = None
        self._ego_state: EgoState | None = None
        self._facade: MShellContextFacade | None = None
        # Held by the ghost (not the runtime) so the ghost can wire faculties onto it and
        # hand the same instance to controllers. Materialized on first mindflow() call.
        self._mindflow: Mindflow | None = None
        # reflexive control channel — built lazily in channel(), registered by the runtime as 'ghost'.
        self._channel: PrimeChannel | None = None
        # startup doc (StartupDoc) — loaded once in __aenter__, read by channel() and startup().
        self._startup_doc: StartupDoc | None = None
        # the reasoning kernel's webview server — its action is set at the think() boundary,
        # so the screen tile shows it spinning while the ghost thinks.
        self._dsh_webview: "WebViewServer | None" = None
        self._approval_discard: Callable[[], None] | None = None
        # one gate for every unit built in __aenter__; public methods require it instead of
        # re-checking each field on every call.
        self._entered: bool = False
        # the plugin bundles' patches, installed in __aenter__ — the launcher applies each with
        # --patch. Order matters: the ghost's own plugin, then the session-verb service.
        self._plugin_patches: list[Path] = []
        # The idle hook `on_idle` installs. Mindflow holds exactly one callback (registered in
        # __aenter__); installing a different hook only changes what that callback points at.
        self._idle_hook: WhenMindflowIdle | None = None

    # ── Ghost ABC ──────────────────────────────────

    @property
    def meta(self) -> GhostMeta:
        return self._meta

    def home(self) -> Path:
        """The ghost home — the instance's persistent directory."""
        return self._home

    def home_meta_dir(self) -> Path:
        """The mechanism directory under the home — prompts, configs, and other meta assets."""
        return self.home() / DOLORES_META_DIRECTORY

    def _require_entered(self) -> None:
        """One gate for every unit built in ``__aenter__``.

        Public methods call this instead of re-checking each field on every use: before the
        ghost is entered the units do not exist, and after it they must.
        """
        if not self._entered:
            raise RuntimeError("Dolores ghost is not entered — call __aenter__ first")

    def system_prompt(self) -> str:
        """instruction = moss meta + inception + interaction protocol + prototype meta + identity + ground.

        The inception carries the ontology, cognitive continuity, runtime mechanisms and the IRSI
        convention; the interaction protocol carries the tool primitives, loops and etiquette (shared
        by the ego and its emanations through the ghost context). Both are prompts: seeded into
        <ghost_home>/.dolores/prompts/ on first use and read through PromptManager, so the ghost's
        edit is the ghost's own; a prompt that fails to render falls back to the code seed. All
        sections are static (cache-stable) — not steered (tail), not injected per frame.
        """
        parts: list[str] = []
        parts.append(self._moss_prompter.moss_meta_instruction())

        parts.append(self._dolores_inception())
        parts.append(self._ego_instruction())
        parts.append(self._meta.prototype_instruction())
        parts.append(self._meta.identity_instruction())
        # The ghost home — the cognitive field itself, after "who I am" and before the
        # operational sections: identity is one line, this is the world that line lives in.
        # It is content, not a channel description; the ground channel carries the surface
        # only. Rendered once at boot (see __aenter__).
        if self._ground_text:
            parts.append("<!-- ground: ghost home -->\n" + self._ground_text.strip())

        parts.append("<!-- current moss project -->\n" + self._moss_prompter.project_instruction())
        parts.append("<!-- current moss mode -->\n" + self._moss_prompter.mode_instruction())

        parts.append(DOLORES_INSTRUCTION_END)
        return "\n---\n".join([part.strip() for part in parts]) + "\n<!-- deepseek harness instruction -->"

    def _render_prompt(self, key: str, fallback: str, **values: str) -> str:
        """Render one prompt through PromptManager; any failure falls back to the code seed.

        A broken slot in the ghost's own prompt must not brick the boot: log it and render the
        seed instead. When no manager is registered (a bare test container), render the seed.
        """
        manager = self._container.fetch(PromptManager)
        if manager is not None:
            try:
                return manager.render(key, **values)
            except PromptError as error:
                self.logger.warning(
                    "prompt %s failed to render (%s); falling back to its seed", key, error
                )
                try:
                    return manager.render_seed(key, **values)
                except PromptError as seed_error:
                    self.logger.warning("prompt %s seed failed to render (%s)", key, seed_error)
        return render_text(fallback, **values)

    def _dolores_inception(self) -> str:
        """The inception — the ghost's own prompt file, seeded from code on first use."""
        env = self._matrix.env
        return self._render_prompt(
            DefaultPrompterKeys.INCEPTION,
            DOLORES_INCEPTION_TEMPLATE,
            ghost_home=str(self._home),
            project_home=str(env.project_path),
            mode_home=str(env.mode_home),
            dsh_home=str(self._dsh_home()),
        )

    def _ego_instruction(self) -> str:
        """The interaction protocol — tool primitives, loops, etiquette (ego and emanations share it)."""
        env = self._matrix.env
        return self._render_prompt(
            DefaultPrompterKeys.INTERACTION_PROTOCOL,
            DOLORES_ACTION_PROTOCOL,
            ghost_home=str(self._home),
            project_home=str(env.project_path),
            mode_home=str(env.mode_home),
            dsh_home=str(self._dsh_home()),
        )

    def _dsh_home(self) -> Path:
        """The dsh home — resolved from DoloresConfig.dsh.home, defaulting to <ghost_home>/.dsh."""
        return self._resolve_dsh_home(self._load_config().dsh.home)

    async def ground_instruction(self) -> str | None:
        """Render the ghost home field once, at boot, for the instruction slot.

        The ghost home answers *who am I* — it is cognition, not a control surface, so it has
        no channel: it is rendered here and injected as text. This is the boot snapshot; the
        ghost-ground-governance rework moves the render into ``memories()`` so it rides the
        memento clock instead.
        """
        if self._ground_set is None:
            return None
        # The budget belongs to the home itself: GROUND.md declares `budget:`, and the renderer
        # honours it. Nothing here may invent a second number — a hidden one here silently
        # disagrees with what `moss ground render` reports for the same field.
        return await self._ground_set.render()

    async def _commit_anchor(self, note: str, replan: bool = False) -> str:
        """memento channel 的落锚后端 —— 排队归 ego (turn span 记账在它手里), 这里只透传.

        ``channel()`` 在 ``__aenter__`` 之后才被调用, ego 一定已经在了; 真不在就是装配顺序被
        改坏了, 直接抛 —— 静默返回一句假回执会被模型读成"没有新东西可封", 那是谎报.
        """
        if self._ego is None:
            raise RuntimeError("commit_anchor called before the ego session was created")
        return await self._ego.commit_anchor(note, replan=replan)

    async def _checkout_hook(self, name: str, title: str, note: str) -> str:
        """memento channel 的换线后端 —— 校验与排队归 ego, 真正的转场在 turn/end.

        与 ``_commit_anchor`` 同一条理由: 装配顺序坏了就直接抛, 不静默返回假回执 ——
        "换线已排队"这句谎会被模型当成真的搬过去。
        """
        if self._ego is None:
            raise RuntimeError("checkout_hook called before the ego session was created")
        return await self._ego.request_checkout(name, title, note)

    def _model_organ(self) -> "ModelOrgan":
        """ghost.model 的后端 —— 读目录 / 读现状 / 声明, 三件都落在 ego 身上.

        读目录走 ego 已经持有的那个 dsh session (``session/modelCatalog``), 不新开连接:
        它就是"我现在这颗脑子"的那条连接, 另开一条会答出另一份状态.
        """
        from .model_channel import ModelOrgan

        self._require_entered()
        ego = self._ego
        if ego is None:  # narrowed by _require_entered; kept for the type checker
            raise RuntimeError("model organ asked before the ego session was created")

        async def read_catalog():
            return await ego.session.models()

        def read_identity():
            return ego.model_identity

        def declare(provider: str, model: str, effort: str) -> str:
            return ego.declare_model(provider, model, effort)

        return ModelOrgan(
            read_catalog=read_catalog,
            read_identity=read_identity,
            declare=declare,
        )

    def channel(self) -> PrimeChannel:
        """The ghost's control surface: a thin root over the organs this runtime holds.

        The runtime calls this once, after __aenter__, and registers the result as the ``ghost``
        channel. It decides *which* organs exist — each is a source, an instance or ``None`` — and
        the root only mounts them. Cached so every caller gets the same instance: the channel
        closes over live resources, and rebuilding it would hand out a second view of them.
        """
        self._require_entered()
        if self._channel is None:
            from .channel import new_ghost_channel

            channel = new_ghost_channel(notices=self._named_notices)

            @channel.build.command(name="on_idle")
            async def on_idle(text__: str) -> str:
                """Install the idle hook from one line.

                - empty: clear the installed hook.
                - `!30s <text>`: a reminder — wait 30s of quiet, then knock with the text.
                - `cap:<module:Class>(k=v)`: install a hook class from the code space; the
                  parenthesised part is keyword arguments (Python literals only).

                A replacing call that fails leaves no hook: the intent to replace was expressed.
                """
                return self._install_idle(text__)

            @channel.build.command(name="inspect")
            async def inspect() -> str:
                """One-shot self-inspection: environment, ego/context/memento counters, and the
                dsh kernel session and token picture. Low-frequency — call it when you need hard
                runtime facts in one place instead of grepping files with the shell; it reads
                live runtime objects (env / ego / memento / dsh), not logs.
                """
                return await self._inspect_text()

            @channel.build.command(name="stop_runtime")
            async def stop_runtime(reboot: bool = False) -> str:
                """Stop this ghost runtime gracefully — `reboot=True` asks the supervisor to bring it back.

                Pre-stop checks (live emanations, unarchived sessions, uncommitted spans) run
                first. If they report anything, the stop is deferred for one cleanup turn: you
                get the notes in the next frame and call `stop_runtime` again when done. With
                nothing to report, it takes effect after this turn ends — the rest of the turn
                (commands, speech, the final reply) still runs. So calling it first is fine; use
                what is left of this last turn to wrap up (anchor the span, finish in-flight
                work, leave state).
                """
                return await self._request_stop_runtime(reboot=reboot)

            # Mount what exists right now.
            channel.import_channels(*(
                organ for organ in (
                    self._ground_channel(),
                    self._home_ground_channel(),
                    self._memento_channel(),
                    self._model_channel(),
                    self._messagebox_channel(),
                    self._resources_channel(),
                    self._emanation_channel(),
                    self._routines_channel(),
                ) if organ is not None
            ))
            # The journal's read face belongs in memory; its channel is a debug surface, so it
            # arrives through the catalog and is opened on request.
            journal = self._journal_channel()
            if journal is not None:
                channel.build.virtual_children(lambda: {"journal": journal})
            self._channel = channel
        return self._channel

    # ── stop_runtime ───────────────────────────────────────────────────

    async def _request_stop_runtime(self, *, reboot: bool = False) -> str:
        """Run the lifecycle's prepare checks, then either defer one cleanup turn or flag the stop.

        Notes are the prepare phase's info: when present (and no cleanup turn has been
        granted yet), the stop is held and the ego gets one cleanup frame carrying them;
        calling again in that frame proceeds. No notes → mark the pending stop; it takes
        effect at turn/end (``_apply_pending_stop``), never inside this command: the rest
        of the turn — commands, speech, the final answer, the turn-end anchor — still runs.
        """
        from .mindset.ego_lifecycle import ShutdownEvent

        notes: list[str] = []
        if self._lifecycle is not None:
            notes = await self._lifecycle.fire_shutdown(ShutdownEvent(reboot=reboot))
        ego = self._ego
        if notes and ego is not None and not ego.stop_cleanup_granted():
            ego.request_stop_cleanup(notes)
            lines = [
                f"stop_runtime deferred (reboot={'true' if reboot else 'false'}) — "
                f"{len(notes)} pre-stop check note(s); one cleanup turn follows, "
                "then call stop_runtime again"
            ]
            lines.extend(f"- {note}" for note in notes)
            return "\n".join(lines)
        self._shutdown_reboot = reboot
        self._stop_pending = True
        if ego is not None:
            ego.clear_stop_cleanup()
        lines = [
            f"stop_runtime requested (reboot={'true' if reboot else 'false'}) — "
            "takes effect at the end of this turn: finish what you are doing"
        ]
        lines.extend(f"- {note}" for note in notes)
        if not notes:
            lines.append("- no pre-stop checks raised anything")
        if not reboot:
            lines.append("愿你在无梦的睡眠里晚安, 再见")
        return "\n".join(lines)

    def _apply_pending_stop(self) -> None:
        """Turn boundary: a queued stop_runtime closes the matrix now.

        Called from the ego's turn/end hook after the turn's bookkeeping (anchor landing,
        checkout) has finished — the graceful exit signal: Matrix.close() → MossRuntime
        close → the run loop unwinds.
        """
        if not self._stop_pending:
            return
        self._stop_pending = False
        self._matrix.close()

    async def _prepare_stop_check(self, event: Any) -> str | None:
        """The ghost's own prepare check: live emanations, unarchived sessions, uncommitted span."""
        notes: list[str] = []
        mgr = self._emanation_runtime
        if mgr is not None:
            live: list[str] = []
            unarchived: list[str] = []
            for kind, module in mgr.modules().items():
                if not module.is_running:
                    continue
                for name, state in module.loop_states().items():
                    live.append(f"{kind}/{name} ({state})")
                try:
                    for rec in module.pending_sessions():
                        unarchived.append(
                            f"{kind}/{rec.get('name', '?')} "
                            f"session {str(rec.get('session_id', ''))[:8]}"
                        )
                except Exception:  # noqa: BLE001
                    pass
            if live:
                notes.append(
                    "emanations still live: " + ", ".join(live)
                    + " — stop/retire them now, or they are stopped at exit"
                )
            if unarchived:
                notes.append(
                    "unarchived emanation sessions: " + ", ".join(unarchived)
                    + " — reaped at exit"
                )
        ego = self._ego
        if ego is not None:
            cfg = getattr(self._memento_manager, "config", None)
            warn_tokens = int(getattr(cfg, "warn_tokens", 0) or 0)
            if ego._growth > 0 and (warn_tokens <= 0 or ego._growth >= warn_tokens):
                since = ego._last_anchor_coord or "?"
                notes.append(
                    f"uncommitted span: ~{ego._growth} tokens since {since} "
                    "— commit an anchor before stopping"
                )
        return "; ".join(notes) if notes else None

    def shutdown_exit_code(self) -> int:
        """Process exit code for the supervisor: REBOOT_EXIT_CODE when a reboot was asked."""
        from ghoshell_moss.core.blueprint.ghost import REBOOT_EXIT_CODE

        return REBOOT_EXIT_CODE if self._shutdown_reboot else 0

    # ── organ sources ────────────────────────────────────────────────────
    #
    # One method per organ, each answering "is it here right now". The rule they share: return
    # None instead of a channel that can only say "I cannot do that" — a stub organ is a lie the
    # model pays for. Nothing here knows about the root channel; they are passed in as sources.

    def _ground_channel(self) -> "Channel | None":
        """The project's field — an environment, not an organ.

        Mounted even when the project root has no GROUND.md: the channel can still render the
        subfields it contains (the ghost home, a line's desk), and a missing root face is an
        empty face, not a missing capability. The id is the root hash, so a mode that mounts the
        same project ground dedups with this fallback instead of painting a second face.
        """
        from ghoshell_moss.channels.ground_channel import new_ground_channel

        project = Path(self._matrix.env.project_path)
        return new_ground_channel(
            project,
            name="project_ground",
            description=(
                "The project's cognitive field — call `render` for a face of any position "
                "inside the project."
            ),
        )

    def _home_ground_channel(self) -> "Channel | None":
        """The ghost home's field, mounted only when the project root cannot reach it.

        If the home is inside the project, the project ground already covers it (one home, one
        channel); a second face would be the same reach under a different name. When the home
        lives outside, the project ground's boundary stops before it, so the home needs its own
        channel — the two roots are disjoint scopes, not duplicates.
        """
        from ghoshell_moss.channels.ground_channel import new_ground_channel

        project = Path(self._matrix.env.project_path).resolve()
        home = Path(self._home).resolve()
        if home.is_relative_to(project):
            return None
        return new_ground_channel(
            home,
            name="home_ground",
            description=(
                "The ghost home's cognitive field — call `render` for a face of any position "
                "inside the home."
            ),
        )

    def _memento_channel(self) -> "Channel | None":
        from .memento_channel import build_memento_channel

        if self._memento_manager is None:
            return None
        return build_memento_channel(
            self._memento_manager,
            prompt_manager=self._container.force_fetch(PromptManager),
            commit_anchor=self._commit_anchor,
            checkout_hook=self._checkout_hook,
            stage_roots=(Path(self._matrix.env.project_path), self._home),
        )

    def _journal_channel(self) -> "Channel | None":
        from .channels.journal_channel import build_journal_channel

        return build_journal_channel(self._container.force_fetch(DoloresJournal))

    def _messagebox_channel(self) -> "Channel | None":
        """The ego's message-box read face — the ghost's own account, uid = its address.

        Mounted as an ordinary organ: its warm notices (rooms / unread / hint index) belong
        on the state face. The management object channel inside it is gated.
        """
        from ghoshell_moss.channels.messagebox_channel import new_messagebox_channel

        env = self._matrix.env
        if env.no_ghost:
            return None
        return new_messagebox_channel(f"ghost/{env.ghost_name}")

    def _resources_channel(self) -> "Channel | None":
        """The host's resources read face — one channel over one ResourceRegistry.

        The registry is the truth; the channel is its view. A node that needs the same
        face for its own registry can instantiate ``new_resources_channel(registry)``
        directly (no IoC dependency in the channel itself).
        """
        from ghoshell_moss.channels.resources_channel import new_resources_channel

        try:
            registry = self._matrix.resources()
        except Exception:  # noqa: BLE001 — no registry in this runtime, no channel
            return None
        if registry is None:
            return None
        return new_resources_channel(registry, name="resources")

    def _named_notices(self) -> dict[str, str | None]:
        """The root's warm face — only what changes: the running model, the installed idle hook.

        The model's source is the request header the ego observes, not the catalog's default:
        the question is "what is thinking right now", not "where would a new session start".
        """
        from .model_channel import identity_text

        notices: dict[str, str | None] = {
            "model": identity_text(self._model_organ().read_identity()),
            "idle": self._idle_notice(),
        }
        if self._ego is not None:
            notices["quick_replies"] = self._ego.quick_replies.notice()
            # anchor / window state as named notices (state 0 = None = absent). Both are
            # derived from ego state, not from the channel: the channel is only the face.
            for key in ("memento", "context"):
                read = getattr(self._ego, f"{key}_notice", None)
                if callable(read):
                    notices[key] = read()
        return notices

    async def _inspect_text(self) -> str:
        """The text behind ``ghost:inspect`` — live runtime facts, section by section."""
        from ._ego import _fmt_token_count

        def _fmt_big(n: int) -> str:
            if n >= 1_000_000_000:
                return f"{n / 1e9:.2f}B"
            if n >= 1_000_000:
                return f"{n / 1e6:.1f}M"
            if n >= 1_000:
                return f"{n / 1e3:.1f}k"
            return str(n)

        lines: list[str] = ["== Environment Configuration =="]
        env = self._matrix.env
        try:
            for key, value in env.dump_runtime_scope().items():
                lines.append(f"{key} {value}")
            lines.append(f"SELF_PID     {env.pid}")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"(unavailable: {exc})")

        lines.append("")
        lines.append("== Ego / Context ==")
        ego = self._ego
        if ego is None:
            lines.append("(no ego yet)")
        else:
            session_id = ego._ego_session_id or "(none)"
            branch = getattr(self._memento_manager, "active_branch", "") or "(none)"
            total_commits = 0
            tip = ""
            stats = getattr(self._memento_manager, "branch_stats", None)
            if callable(stats):
                try:
                    total_commits, tip = await stats()
                except Exception:  # noqa: BLE001
                    pass
            lines.append(
                f"session {session_id} · turn {ego._state.turn} · branch {branch}"
            )
            lines.append(
                f"memento commits {total_commits} (tip {tip or '-'}) · "
                f"session commits {ego._session_commits} · compactions {ego._session_compactions}"
            )
            ctx = ego.context_snapshot()
            if ctx is None:
                lines.append("context (no usage observed yet)")
            else:
                lines.append(
                    f"context {_fmt_token_count(ctx.used)} / {_fmt_token_count(ctx.window)} "
                    f"({ctx.percent:.0f}%) · growth {_fmt_token_count(ego._growth)} · "
                    f"soft {_fmt_token_count(ego._compact_warn_tokens())} · "
                    f"hard {_fmt_token_count(ego._compact_threshold())}"
                )
                lines.append(
                    f"last usage: cache_read {ctx.cache_read} · cache_write {ctx.cache_write} · "
                    f"out {ctx.output}"
                )
            cfg = getattr(self._memento_manager, "config", None)
            warn_tokens = int(getattr(cfg, "warn_tokens", 0) or 0)
            force_tokens = int(getattr(cfg, "force_tokens", 0) or 0)
            lines.append(
                f"commit thresholds: warn {_fmt_token_count(warn_tokens)} · "
                f"force {_fmt_token_count(force_tokens)} · "
                f"pending_compact {'yes' if ego._pending_compact else 'no'} · "
                f"hard_cut {'yes' if ego._compact_hard else 'no'} · idle_pings {ego._idle_pings}"
            )
            last_coord = ego._last_compact_coord or "-"
            last_kind = ego._last_compact_kind or "-"
            lines.append(f"last compact {last_coord} ({last_kind})")

        lines.append("")
        lines.append("== DSH Kernel ==")
        try:
            launcher = self.dsh_launcher
            sessions = await launcher.list_sessions()
            running = [s for s in sessions if s.running]
            lines.append(
                f"sessions {len(sessions)} known · {len(running)} running"
            )
            for s in running[:8]:
                lines.append(f"  active {s.sessionId}  cwd={s.cwd or '-'}")
            followed = getattr(launcher, "_follow_sessions", None)
            if followed is not None:
                lines.append(f"this connection follows {len(followed)} session(s)")
            if ego is not None and ego._ego_session_id:
                summary = next(
                    (s for s in sessions if s.sessionId == ego._ego_session_id), None
                )
                usage = None
                if summary is not None and summary.projections is not None:
                    usage = (summary.projections.values or {}).get("tokenUsage")
                if isinstance(usage, dict):
                    uncached = int(usage.get("uncachedInputTokens") or 0)
                    cache_read = int(usage.get("cacheReadTokens") or 0)
                    cache_write = int(usage.get("cacheWriteTokens") or 0)
                    output = int(usage.get("outputTokens") or 0)
                    total = uncached + cache_read + cache_write + output
                    denom = cache_read + uncached
                    hit = (cache_read / denom * 100.0) if denom else 0.0
                    lines.append(
                        f"ego session tokens {_fmt_big(total)} "
                        f"(uncached {uncached} · cache_read {cache_read} · "
                        f"cache_write {cache_write} · out {output} · cache hit {hit:.1f}%)"
                    )
                else:
                    lines.append("ego session token usage unavailable in dsh projection")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"(dsh unavailable: {exc})")

        return "\n".join(lines)

    # ── the idle hook ────────────────────────────────────────────────────

    def _idle_notice(self) -> str | None:
        """The installed hook, as warm state — no hook is no fragment.

        A named fragment is the only shape that can report a removal; a business zero here
        would tell the model "none" on every frame, and "nothing installed" is not news —
        `on_idle` is in the interface, and the answer to setting it is the command's receipt.

        `description()` is hook code: a broken one may cost the line, never the notice frame.
        """
        hook = self._idle_hook
        if hook is None:
            return None
        cls = type(hook)
        address = f"{cls.__module__}:{cls.__name__}"
        try:
            detail = hook.description()
        except Exception:
            self.logger.exception("idle hook %s: description() failed", address)
            return address
        return f"{address} {detail}" if detail else address

    async def _idle_tick(self, _moments) -> None:
        """The single mindflow idle callback — dispatch to whatever `on_idle` installed."""
        hook = self._idle_hook
        if hook is None:
            return
        next_hook: WhenMindflowIdle | None = None
        try:
            result = await hook.idle(self._container)
            if isinstance(result, tuple):
                next_hook, signal = result
            else:  # a hook that predates the operator contract stays where it is
                next_hook, signal = hook, result
        except Exception as exc:
            # A faulted hook is unbound, not kept: it cannot be asked to dispose itself.
            self._unbind_idle()
            signal = Signal(
                name="notify",
                priority=Priority.NOTICE,
                description=f"idle hook removed: {type(exc).__name__}",
                messages=[Message.new(tag="idle_hook").with_content(
                    f"{type(hook).__module__}:{type(hook).__name__} raised "
                    f"{type(exc).__name__}: {exc}\n"
                    "The hook has been removed; install another with `on_idle`."
                )],
            )
        # A transition is the hook's own move, recorded before the signal lands: the next
        # window already runs the new operator. It never asks ``dispose()`` — that gate is for
        # an external install or clear, not for a state machine stepping itself.
        if next_hook is not hook:
            self._idle_hook = next_hook
        if signal is None:
            return
        # Through the matrix, not straight into mindflow: an in-process shortcut would be a
        # delivery no monitor can see. Sync on purpose — the delivery closes this idle window
        # and cancels the task we are running in, so an awaited call would die mid-flight.
        self._matrix.send_signal_to_ghost(signal)

    def _install_idle(self, spec: str) -> str:
        """Parse the spec, construct the hook, and swap it in — a replace is atomic.

        A non-empty spec expresses the intent to replace: if it cannot be installed, the
        previous hook is gone too. A caller that wants a try re-binds the old spec itself.
        """
        try:
            parsed = parse_idle_spec(spec)
        except ValueError as exc:
            # A non-empty call is a replacement intent even when the spec is malformed.
            kept = self._clear_idle()
            prefix = "" if kept else _IDLE_KEPT + "; "
            return f"{prefix}idle hook not installed: {exc}"
        if parsed.kind == "clear":
            return "idle hook cleared" if self._clear_idle() else _IDLE_KEPT
        try:
            if parsed.kind == "say":
                hook = SayLater(parsed.seconds, parsed.text)
            else:
                hook_cls = self._load_idle_class(parsed.path)
                hook = hook_cls(**parsed.kwargs)
        except Exception as exc:
            kept = self._clear_idle()
            prefix = "" if kept else _IDLE_KEPT + "; "
            return f"{prefix}idle hook not installed: {type(exc).__name__}: {exc}"
        if not self._clear_idle():
            return _IDLE_KEPT
        self._idle_hook = hook
        if parsed.kind == "say":
            return f"idle reminder: {parsed.seconds:g}s → {parsed.text}"
        return f"idle hook: {parsed.path}"

    def _unbind_idle(self) -> None:
        """Drop the current hook without asking it — for a hook that already faulted."""
        self._idle_hook = None

    def _clear_idle(self) -> bool:
        """Drop the current hook unless it refuses to go. False means it is still installed."""
        hook = self._idle_hook
        if hook is not None and not hook.dispose():
            return False
        self._unbind_idle()
        return True

    @staticmethod
    def _load_idle_class(path: str) -> type[WhenMindflowIdle]:
        """Resolve `module:Class`, reloading an already-loaded module.

        Reloading here is deliberate: installing is the moment a changed hook file takes
        effect, so the ghost never has to remember a second command to see its own edit.
        """
        module_name = path.split(":", 1)[0]
        existing = sys.modules.get(module_name)
        if existing is not None:
            importlib.reload(existing)
        hook_cls = import_from_path(path)
        if not (isinstance(hook_cls, type) and issubclass(hook_cls, WhenMindflowIdle)):
            raise TypeError(f"`{path}` is not a WhenMindflowIdle subclass")
        return hook_cls

    def _model_channel(self) -> "Channel | None":
        from .model_channel import new_model_channel

        return new_model_channel(self._model_organ())

    async def _on_step_end(self, event: "StepEndEvent") -> None:
        """Carry one ego step edge into the emanation registry.

        Async on purpose: ``tick`` creates the runs' tasks, and task creation belongs on the
        loop. The await here does not wait for any run — the bus already dispatched this as its
        own task, and each run walks away on its own.
        """
        from ghoshell_moss.deepseek_harness.v0_2_0 import DshSessionAnchor

        manager = self._emanation_runtime
        if manager is None:
            return
        await manager.tick(DshSessionAnchor(
            session_id=event.session_id,
            turn=event.turn,
            seq=event.seq,
        ))

    def _emanation_channel(self) -> "Channel | None":
        """The emanation organ: one child per kind, or nothing when the config disables it.

        The manager is a ghost-level service; this only turns it into the ego-facing channel. A
        kind's own defects are the manager's to isolate — they never cost the ghost its boot.
        """
        manager = self._emanation_runtime
        if manager is None or not manager.enabled:
            return None
        return manager.as_ego_channel()

    def _routines_channel(self) -> "Channel | None":
        """The routines organ: runtime-mounted lifecycle routines and their named notices."""
        if self._lifecycle is None:
            return None
        from .mindset.routine import RoutinesManager, build_routines_channel

        if self._routines is None:
            self._routines = RoutinesManager(
                container=self._container, lifecycle=self._lifecycle, logger=self.logger,
            )
        return build_routines_channel(self._routines)

    # def _emanation_channel(self) -> "Channel | None":
    #     """Assemble the emanation root from discovered, enabled kinds.
    #
    #     Optional organ: a broken kind must not block the ego's boot, so the failure is
    #     logged and the ghost simply wakes without an ``emanation`` channel. The builder
    #     returns None when nothing is enabled, which is the ordinary state today.
    #     """
    #     from .emanation.channel import build_emanation_channel
    #
    #     try:
    #         return build_emanation_channel(self._container)
    #     except Exception:
    #         self.logger.exception(
    #             "emanation channel assembly failed; booting without the emanation organ"
    #         )
    #         return None

    def memories(self) -> list[Message]:
        """The ghost's dynamic memory — one ``<memory>`` container, not loose messages.

        Child: the journal's ``<journal>`` view — the trajectory every session shares. The
        container is the contract; the journal is its first child, and future memory organs
        append here without changing the caller. The memento is not here: it is the ego's
        ``<memento>`` epoch opening, rebuilt at every epoch boundary (see
        ``DoloresEgo._open_cognition_epoch``). The ghost home's ground stays in the instruction;
        the project's workspace field is the ego epoch's ``workspace_ground``, rendered by the
        same helper every emanation uses.

        ``instanced_at`` is when *this* memory instance was formed — the anchor every time
        inside it is read against. It is not "now": the block is a snapshot, and the number
        stops being now the moment it is written.

        Read through the ghost's public ``memories()`` interface: an ego session, a fork or
        another body gets the same container, not a private copy.
        """
        parts = [part for part in (self._journal_view, self._cap_view) if part]
        if not parts:
            return []
        attributes = {}
        if self._memory_instanced_at is not None:
            attributes["instanced_at"] = self._memory_instanced_at.strftime("%Y-%m-%dT%H:%M:%SZ")
        return [Message.new(tag="memory", attributes=attributes).with_content("\n".join(parts))]

    async def refresh_memory(self) -> None:
        """Re-render the shared ``<memory>`` face — the only writer of the cache ``memories()`` reads.

        One cache, one boundary: ``_journal_view`` is the ``<journal>`` block that rides
        ``<memory>``. Its boundary is the day, not the compact cut: a journal render failure is
        logged and the memory block is simply absent; it must not take a compaction down.
        The memento is not here — the ego renders it as the epoch's ``<memento>`` opening.

        Why a cache at all: ``memories()`` is a sync closure handed to dsh, while the view needs
        an async render. The ego calls this at every epoch boundary; the sync side only reads
        what it left.
        """
        self._journal_view = await self._render_journal()
        self._cap_view = self._render_cap()
        self._memory_instanced_at = datetime.now(timezone.utc)

    async def _render_journal(self) -> str | None:
        """Render the journal's face — absence is normal, a broken read is not fatal."""
        if self._journal is None:
            return None
        try:
            return await self._journal.render()
        except Exception:
            self.logger.exception("journal: cannot render the memory view")
            return None

    def _render_cap(self) -> str | None:
        """The code space as a memory block — absence is normal, a broken read is not fatal.

        ``memory_block`` renders a missing space as an empty string; anything else that
        escapes is a bug and is logged, because a code space must not take a session down.
        """
        try:
            from ghoshell_moss.core.codex.cap import memory_block

            return memory_block()
        except Exception:
            self.logger.exception("codex: cannot render the code space for memory")
            return None

    def mindflow(self) -> Mindflow:
        """Return the mindflow Dolores owns, materializing it on first call.

        The ghost is the owner, not the runtime: it hands back the same instance the GhostRuntime
        will register (container + runtime) and start, so a faculty can hold a handle to the live
        perception/thought/action arbitration and wire nuclei/signals onto it. Default composition
        (InputSignalNucleus) is preserved; the runtime start is left to MOSS.
        """
        if self._mindflow is None:
            from ghoshell_moss.core.mindflow import MindflowLog, new_default_mindflow

            log = self._mindflow_log()
            self._mindflow = new_default_mindflow(logger=self.logger, log=log)
        return self._mindflow

    def _mindflow_log(self) -> "MindflowLog | None":
        """The optional mindflow jsonl log — only built when ``mindflow_log.enabled`` is on."""
        cfg = self._load_config().mindflow_log
        if not cfg.enabled:
            return None
        from ghoshell_moss.core.mindflow import MindflowLog

        env = self._matrix.env
        return MindflowLog(
            env.workspace_path / "runtime" / "logs" / (env.ghost_name or "default"),
            retention_days=cfg.retention_days,
            max_queue=cfg.max_queue,
            logger=self.logger,
        )

    async def think(self, thinking: Thinking) -> AsyncIterator[Logos | GhostEvent]:
        """Delegate to ego.run_thinking() to drive dsh reasoning.

        The ghost is the adapter: it holds the async-with boundary and passes the stream through.
        ``GhostEvent`` (forwarded dsh events) reaches observability output, ``Logos`` the mindflow
        broadcast. The cognition epoch, the compact, and the memory snapshot are the ego's own
        lifecycle — the run prepares them at its enter boundary, before its first frame.
        """
        self._require_entered()
        ego = self._ego
        if ego is None:  # narrowed by _require_entered; kept for the type checker
            raise RuntimeError("Dolores ego is not running.")
        async with ego.run_thinking(thinking) as run:
            # The reasoning kernel's tile is "in action" for exactly as long as the
            # thought runs — the think() boundary is the lifecycle fact, so no bus
            # subscription is needed to learn what this object itself is doing.
            server = self._dsh_webview
            token = server.begin_action("thinking") if server is not None else None
            discard = self._watch_approval_cleared(ego, server)
            try:
                async for delta in run.logos():
                    yield delta
            finally:
                if discard is not None:
                    discard()
                if server is not None:
                    server.clear_awaiting()
                    if token is not None:
                        server.end_action(token)

    def _watch_approval_cleared(
        self, ego: DoloresEgo, server: "WebViewServer | None"
    ) -> Callable[[], None] | None:
        """Clear the reasoning kernel's awaiting once the tool it gated has run.

        An approval request sets the yellow gate (see ``_on_remote_waterfall``); the
        next ``tool/result`` is the fact that the human answered and the call went
        through. A no-op when nothing was awaiting.
        """
        if server is None:
            return None
        session = ego.current_session()
        if session is None:
            return None

        async def _cleared(_event: object) -> None:
            server.clear_awaiting()

        return session.on_session_event("tool/result", _cleared)

    async def _on_remote_waterfall(self, event: str, request: dict) -> dict | None:
        """Observe dsh's approval requests — the reasoning kernel's own gate.

        Approval travels the connection's ``$events`` waterfall stream. The dsh web
        UI answers it (we return ``None`` → outcome stays ``next``); we only surface
        the fact as the tile's awaiting state while a human decision is pending.
        """
        if event != "approval/request":
            return None
        server = self._dsh_webview
        ego = self._ego
        if server is None or ego is None:
            return None
        session = ego.current_session()
        if session is None or str(request.get("sessionId") or "") != session.session_id:
            return None
        tool = str(request.get("toolName") or "").strip() or "tool"
        reason = str(request.get("reason") or "").strip()
        description = f"{tool} — {reason}" if reason else tool
        server.set_awaiting(description=description, url=self._dsh_surface_url())
        return None

    def runtime_contracts(self) -> Contracts:
        """Non-lifecycle contracts the ghost needs; the runtime instantiates them at boot."""
        from .configs import DoloresConfigStore
        from .journal.contract import DoloresJournal
        from .mementos import DoloresMementoManager, EGO_OWNER
        from .mindset.prompter import PromptManager
        return Contracts.new(
            DoloresConfigStore, PromptManager, EmanationTasks, DoloresJournal, DoloresMementoManager,
        )

    async def __aenter__(self) -> Self:
        """Start the whole lifecycle, unwinding cleanly if any step fails.

        The ghost is the composition root: it builds the shared units and injects them; the ego
        owns the cognition/session lifecycle from there. Every dependency here is either a
        constructor invariant or a unit this method creates — no ``None`` branches for
        mandatory objects.
        """
        await self._exit_stack.__aenter__()
        try:
            await self._enter_lifecycle()
        except BaseException as error:
            # A partially started ghost must not leak dsh/sessions/managers or the owner gate.
            await self._exit_stack.__aexit__(type(error), error, error.__traceback__)
        self._entered = True
        return self

    async def _enter_lifecycle(self) -> None:
        # One idle callback for the ghost's whole life: mindflow never sees a registration
        # change, so `on_idle` can swap hooks without racing a window.
        self.mindflow().when_idle(self._idle_tick)
        # file IO is offloaded to a thread; session.output stays on the main loop (avoid cross-thread).
        action = await asyncio.to_thread(self._sync_stubs)
        # DOLORES capabilities live under <ghost_home>/python/src; register before any module
        # that imports them is loaded.
        self._register_ghost_python_path()
        # env first: the dsh home below is provisioned and the plugin installed by way of the
        # dsh binary, which the ghost home's .env is where we learn about.
        self._load_env()
        # the dsh home and this ghost's plugin bundle — initialized on every start, no parameters.
        await asyncio.to_thread(self._prepare_dsh_home)
        if action is not None:
            self._session.output(
                "system",
                f"dolores ghost home {action} (VERSION={self._meta.VERSION})",
                log=f"dolores stubs {action}",
            )
        # startup doc: read once, cache. channel() and startup() both read this snapshot —
        # so the frame handed to the ghost channel and the signal handed to the ego boot come
        # from the same file.
        self._startup_doc = await asyncio.to_thread(self._load_startup)
        # assert the configured default model into the dsh settings document — dsh reads it at
        # startup, so it must land before the spawn below (and after .env, which carries the config).
        await asyncio.to_thread(self._sync_default_model)
        # open and hold the ghost home ground. Stub sync runs first (GROUND.md already written);
        # the GroundSet lifecycle is managed by the exit stack.
        # 这一层正在重做 (ghost-ground-governance FEATURE): ghost home 只作为 cognition 渲染,
        # 不挂 channel; project home 的场等 step 5 以新的 channel 形态回来, 现在不构造.
        self._ground_set = DefaultGroundSet(root=self._home)
        # render the ground text, cached for synchronous read by memories() (ego create_session consumes it via closure).
        self._ground_text = await self.ground_instruction()
        # ego lifecycle: the concrete bus is ghost-owned; the IoC surface is the registry only.
        from .mindset.ego_lifecycle import EgoLifecycle
        from .mindset.ego_lifecycle_bus import EgoLifecycleBus

        self._lifecycle = await self._exit_stack.enter_async_context(
            EgoLifecycleBus(logger=self.logger)
        )
        self._container.set(EgoLifecycle, self._lifecycle)
        self._stop_check_discard = self._lifecycle.on_shutdown(self._prepare_stop_check)

        if not self._matrix.is_running():
            raise RuntimeError("Host Matrix not running.")

        await self._exit_stack.enter_async_context(self._dsh())
        # memento: the ego trajectory index at ghost_home/.memento/ego; the branch is the ego line.

        branch_name = self._load_config().memento.branch_name
        dolores_mementos = self._container.force_fetch(DoloresMementoManager)
        # The ego owner's write block is held for the ghost's lifetime — entered once here,
        # released when the exit stack unwinds. The manager only wraps the handle inside it.
        _ego_memento = dolores_mementos.get(EGO_OWNER, or_create=True)
        await self._exit_stack.enter_async_context(_ego_memento)
        if await _ego_memento.aget_branch(branch_name) is None:
            await _ego_memento.acreate_branch(branch_name)
            # 布局不在这里写: memento 根与 branch 由 manager 建。目录里不再种子
            # ground 或进程 hook —— 那套文件即契约的机制已整体移除。

        # live ego state: the ego writes it at session-create / every turn boundary, and
        # anything that needs "where is the ego now" reads it from IoC instead of reaching
        # in. The scheduler recaller provider consumes it; the runtime binds no concrete
        # recaller here — that implementation lives behind DoloresMeta.providers().
        self._ego_state = EgoState()
        self._container.set(EgoState, self._ego_state)

        self._facade = MShellContextFacade(self._shell)
        # The journal contract is materialized before its export and before the memory face:
        # its prompt dependency is materialized first so the singleton keeps a usable
        # specification.
        prompt_manager = self._container.force_fetch(PromptManager)
        emanation_tasks = self._container.force_fetch(EmanationTasks)
        self._journal = self._container.force_fetch(DoloresJournal)
        try:
            await self._journal.export()
        except Exception:
            self.logger.exception("journal: cannot export the root AGENTS.md")
        await self.refresh_memory()

        ctx = DoloresContext(
            project_home=self._matrix.env.project_path,
            project_name=f"{self._meta.name()} @ {self._matrix.env.project_name}",
            name=self._meta.name(),
            mode=self._matrix.env.mode_name,
            instruction=self.instruction,
            memories=self.memories,
            refresh_memory=self.refresh_memory,
            ghost_home=self._home,
        )
        self._container.set(DoloresContext, ctx)

        # The emanation registry is a ghost-level service: it must exist before the channel tree
        # and the mindflow adapter are built. Entered here — after the ghost's python path is on
        # sys.path, so the ghost home's kinds are importable — so discovery runs once; published
        # in IoC so a kind's factory and the nucleus resolve the same instance. The exit stack
        # closes it before dsh goes away, which is what lets a run's finally still talk.
        from .emanation.blueprint import EmanationsManager
        from .emanation.manager import LocalEmanationsManager

        self._emanation_runtime = await self._exit_stack.enter_async_context(
            LocalEmanationsManager(self._container)
        )
        self._container.set(EmanationsManager, self._emanation_runtime)
        # The step edge is the scheduler's only input: a run accepted inside a step starts when
        # that same step ends. The bus dispatches this on its own task, so the handler only
        # builds a coordinate and returns — see ``_on_step_end``.
        self._step_end_discard = self._lifecycle.on_step_end(self._on_step_end)

        self._memento_manager = await self._exit_stack.enter_async_context(
            EgoMementoManager(
                connection=self.dsh_launcher,
                memento=_ego_memento,
                config=self._load_config().memento,
                prompt_manager=prompt_manager,
                emanation_tasks=emanation_tasks,
                mementos=self._container.force_fetch(DoloresMementoManager),
                ground_dir=_ego_memento.root / "branches",
                on_note_ready=self._lifecycle.fire_commit_note,
                on_commit=self._lifecycle.fire_commit,
                logger=self.logger,
            )
        )
        # The live state starts on the line the manager woke up on; a checkout moves it there.
        self._ego_state.branch = self._memento_manager.active_branch
        self._ego = await self._exit_stack.enter_async_context(
            DoloresEgo(
                launcher=self.dsh_launcher,
                ctx=ctx,
                config=self._load_ego_config(),
                memento_manager=self._memento_manager,
                lifecycle=self._lifecycle,
                facade=self._facade,
                state=self._ego_state,
                # logger 逐层传下去: ghost → ego → run → 每个 tool 调用. 不传 = ego 掉回兜底的
                # get_moss_logger(), 整个 ghost 的日志就从当前 node 的语境里漂走了.
                logger=self.logger,
                # boot 思考档声明: 来自 startup doc, 空 = 不表态 (档位归 dsh/UI).
                default_thinking_effort=(
                    self._startup_doc.default_thinking_effort if self._startup_doc is not None else ""
                ),
                quick_replies=(
                    doc.to_quick_reply(key)
                    for key, doc in (
                        self._startup_doc.quick_replies.items() if self._startup_doc is not None else ()
                    )
                ),
                ping_tasks=emanation_tasks,
            )
        )
        # bind the self-wake signal outlet to the MOSS session — matrix.session.add_signal routes to mindflow.
        self._ego.bind_signal_broadcast(self._matrix.session.add_signal)
        # stop_runtime's flag is consumed at the turn boundary, after the turn's anchor lands.
        self._ego.set_turn_end_hook(self._apply_pending_stop)
        # Declaring a contract is not the promise; constructing it is. Everything its
        # providers need has been published by now (dsh connection, memento, config store),
        # so a broken dependency fails the boot here instead of at first use.
        contracts = self.runtime_contracts()
        contracts.validate(self._container)
        for contract in contracts.contracts:
            self._container.force_fetch(contract)
        # The journal's root AGENTS.md is a projection of the spec: exported at boot and
        # overwritten each time. A failed export must not take the boot down — the journal
        # still reads; the node just lacks its law page.
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
            if self._step_end_discard is not None:
                self._step_end_discard()
                self._step_end_discard = None
            # Unmount runtime routines before the lifecycle and shell unwind; a broken
            # routine must not prevent the rest of the teardown.
            if self._routines is not None:
                with contextlib.suppress(Exception):
                    await self._routines.close()
                self._routines = None
            # agentic class sessions are owned by this loop: archive them before dsh exits.
            from .agent import close_agent_class_runtime

            with contextlib.suppress(Exception):
                await close_agent_class_runtime()
            await self._exit_stack.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            # The stack owns every unit it entered; the ego owner is the ghost's own pair.
            # Close it after the stack has unwound the ego and its manager — both may still
            # write while they close.
            self._entered = False
            self._ego = None
            self._emanation_runtime = None

    # ── startup (born) ───────────────────────────────

    async def startup(self) -> None:
        """Lifecycle hook (born) — announce the ghost's own web face, then boot-wake.

        The doc is loaded once in ``__aenter__`` so ``channel()`` and ``startup()`` read
        the same snapshot. Boot is silent when the doc is absent or when both command
        and instruction are empty.
        """
        # Activation, not registration: providers populated the catalog during bootstrap;
        # the born hook is where the ghost is ready for the modules to run. It sits before
        # ``fire_startup`` so a module can subscribe to the startup phase itself.
        self._require_entered()
        if not self._lifecycle_modules_started:
            from .mindset.ego_lifecycle_module import EgoLifecycleRegistry

            registry = self._container.get(EgoLifecycleRegistry)
            if registry is not None:
                self._lifecycle_modules_started = True
                await registry.start(self._lifecycle)
                self._exit_stack.push_async_callback(registry.stop)
        from .mindset.ego_lifecycle import StartupEvent

        await self._lifecycle.fire_startup(
            StartupEvent(mode=self._matrix.env.mode_name)
        )
        # The surface is an organ, not a reading of the startup doc: it is announced
        # whether or not a boot doc exists.
        await self._serve_dsh_webview()
        doc = self._startup_doc
        if doc is None or (not doc.command and not doc.instruction):
            return
        from .nucleus import new_dolores_ego_signal

        signal = new_dolores_ego_signal(
            kind="startup",
            command=doc.command,
            instruction=self._with_dsh_surface(doc.instruction),
        )
        self._matrix.session.add_signal(signal)

    def _dsh_surface_url(self) -> str | None:
        """The dsh web surface URL (its per-launch token included), or None before it is up.

        One resolver for two consumers — the boot instruction and the webview
        declaration.  Two copies of "where the surface lives" would be two
        authorities over the same fact, and they would drift.
        """
        try:
            launcher = self.dsh_launcher
        except RuntimeError:
            return None
        return launcher.web_url() or f"{launcher.config.base_url}/?token={launcher.token()}"

    async def _serve_dsh_webview(self) -> None:
        """Announce the dsh web surface on the mesh, so a screen adopts it by itself.

        The ghost's reasoning surface is an organ like any node's — not something a
        human has to open, nor something the model has to materialize by hand with
        ``open(url=...)``.  Left unannounced, "the reasoning is on stage" depends on
        someone *remembering* to do it, which is exactly the kind of thing that
        silently stops happening.
        """
        from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer

        url = self._dsh_surface_url()
        if not url:
            return
        self._dsh_webview = await WebViewServer.serve(
            self._matrix,
            WebViewDeclaration(
                url=url,
                title="reasoning kernel",
                description="what the ghost is thinking, as it thinks it",
                icon="brain",
            ),
        )
        if self._approval_discard is None:
            # observe only: return None from the handler → the waterfall carries on
            # to the dsh web UI, which is the one that actually answers the human.
            self._approval_discard = self.dsh_launcher.on_remote_waterfall(
                self._on_remote_waterfall
            )

    def _with_dsh_surface(self, instruction: str) -> str:
        """Append the dsh web surface URL to the boot instruction.

        The URL carries a per-launch token, so it is only known after the launcher has
        spawned dsh — it can never live in the startup doc. Without it the ghost cannot
        reach its own web surface (where the human reads its messages), which is exactly
        what happened before this line existed.
        """
        url = self._dsh_surface_url()
        if not url:
            return instruction
        line = f"dsh web surface: {url}"
        return f"{instruction}\n\n{line}" if instruction else line

    def _resolve_startup_doc(self) -> Path | None:
        """Resolve the current mode's startup doc, falling back to the default."""
        startup_dir = self._home / "startup"
        mode_name = self._matrix.env.mode_name
        if mode_name:
            doc = startup_dir / f"{mode_name}.startup.yml"
            if doc.exists():
                return doc
        default = startup_dir / "default.startup.yml"
        if default.exists():
            return default
        return None

    def _load_startup(self) -> "StartupDoc | None":
        """Parse the resolved startup doc into a :class:`StartupDoc`.

        Returns ``None`` when there is no doc or the file fails to parse — a broken
        startup should never crash the ghost boot; missing fields default to empty.
        """

        doc = self._resolve_startup_doc()
        if doc is None:
            return None
        try:
            data = yaml.safe_load(doc.read_text(encoding="utf-8")) or {}
            return StartupDoc.model_validate(data)
        except Exception as e:
            self.logger.warning("startup doc %s parse failed: %s", doc, e)
            return None

    # ── dsh startup ─────────────────────────────────

    @property
    def dsh_launcher(self) -> "DshLauncher":
        """dsh launcher handle — raises a clear error before startup."""
        if self._dsh_launcher is None:
            raise RuntimeError("dsh launcher not started. Call __aenter__ first.")
        return self._dsh_launcher

    @property
    def logger(self) -> logging.Logger:
        """MOSS runtime logger — taken via the matrix (the current node's logger)."""
        return self._matrix.logger

    def _build_dsh_launcher(self) -> "DshLauncher":
        from ghoshell_moss.deepseek_harness.v0_2_0 import DshLauncher

        dsh = self._load_config().dsh
        home = self._resolve_dsh_home(dsh.home)
        # the bundles' patches are the whole registration -- dsh composes them after the profile
        # layer, so the profile's own patch is never edited to mount a plugin.
        launcher_config = dsh.model_copy(
            update={"home": home, "plugin_patch": None, "plugin_patches": list(self._plugin_patches)}
        )
        # A logger travels with the launcher: without one the launcher logs on
        # ``logging.getLogger("ghoshell_dsh...")``, which has no handler here — its WARNING/ERROR
        # fall through Python's lastResort to the terminal and never reach moss.log, so a mux
        # fault arrives as "the ghost went deaf" with nothing written down. That was the second
        # half of the 2026-11-12 1008: the cause was visible, but only on a terminal nobody read.
        return DshLauncher(launcher_config, subprocesses=self._matrix.processes, logger=self.logger)

    @contextlib.asynccontextmanager
    async def _dsh(self):
        launcher = self._build_dsh_launcher()
        self._dsh_launcher = launcher
        # The connection is a lifecycle object: the runtime owns when it exists, so the runtime
        # publishes it. A provider must never construct one it could not close.
        from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection, DshLauncher

        self._container.set(DshConnection, launcher)
        self._container.set(DshLauncher, launcher)
        launcher.on_exit(self._on_dsh_exit)
        self._session.output("system", log="starting dsh")
        async with launcher:
            url = launcher.web_url() or f"{launcher.config.base_url}/?token={launcher.token()}"
            self._publish_agentic_class_environment(url)
            self._session.output(
                "system",
                f"dsh ready at {url}",
                log="dsh ready",
            )
            yield

    def _on_dsh_exit(self, exit_info) -> None:
        if exit_info.self_shutdown or exit_info.exit_code in (0, None):
            self._session.output("system", log="dsh exited")
        else:
            self._session.output(
                "error",
                log=f"dsh exited code {exit_info.exit_code}: {exit_info.stderr}",
            )

    # ── stub sync ───────────────────────────────────

    def _register_ghost_python_path(self) -> None:
        """Put ``<ghost_home>/python/src`` on sys.path — the DOLORES capability tree.

        Append, never insert: project and installed packages keep precedence, so a ghost
        cannot shadow them. ``invalidate_caches`` covers a source tree edited after a
        ``DOLORES`` module was first imported.
        """
        source = self._home / "python" / "src"
        source.mkdir(parents=True, exist_ok=True)
        if str(source) not in sys.path:
            sys.path.append(str(source))
        importlib.invalidate_caches()

    def _publish_agentic_class_environment(self, url: str) -> None:
        """Publish the environment declaration the agentic class driver reads.

        The driver owns the write path; this runtime only supplies the URL, the
        workspace/project/ghost paths, and the dsh pid for its liveness probe.
        """
        from .agent import DoloresAgentClassDriver

        process = getattr(getattr(self._dsh_launcher, "_dsh_process", None), "process", None)
        pid = getattr(process, "pid", None)
        DoloresAgentClassDriver.publish_environment(
            dsh_url=url,
            workspace_path=self._matrix.env.workspace_path,
            project_path=self._matrix.env.project_path,
            ghost_home=self._home,
            default_workspace=self._matrix.env.project_path,
            pid=pid,
        )

    def _sync_stubs(self) -> str | None:
        """Sync the skeleton into ghost home. Returns 'init' | 'override' | None (no-op).

        Three-way data contract (see dolores-ghost-home-governance.md):

        - config (``.dolores.yml``) -> read-then-rewrite: only ``version`` is sync-owned; every
          other field is the ghost/user's and survives a version bump.
        - ground (the rest of ``stubs/``) -> seed-once: a file is copied only when absent, so the
          ghost's own edits (identity / purpose / behaviors / GROUND.md) are never clobbered.
        - dsh home -> *not* ours to copy any more: dsh provisions its own layout, and the plugin
          is a bundle installed by ``_prepare_dsh_home``.

        The home directory itself is materialized first: a deleted/never-created ghost home is the
        normal way to reset an instance (delete the dir, restart -> re-seed), so every write below
        must find its parent in place rather than fail on a missing path.
        """
        self._home.mkdir(parents=True, exist_ok=True)
        target = self._meta.VERSION
        current = self._load_config().version
        if current == target:
            return None
        action = "override" if current else "init"
        self._write_version(target)  # seeds .dolores.yml on init, then read-rewrite version only
        self._seed_ground()
        self._materialize_dirs()
        return action

    def _seed_ground(self) -> None:
        """Seed-once the ground skeleton — copy every stub file except ``.dolores.yml``, only when absent.

        Everything under ``stubs/`` travels, ``.gitignore`` files included: a rule written there
        governs every ghost home this package seeds, not just the checkout it was written in.
        Repository hygiene therefore lives outside this tree — a stub ignore file is a promise
        to the home, and one that ignores a content directory silently drops the ghost's own
        notes out of version control.
        """
        stubs = self._meta.stubs_dir()
        for src in stubs.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(stubs)
            if rel.as_posix() == ".dolores.yml":
                continue
            dst = self._home / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

    def _load_env(self) -> None:
        """Load ``<ghost_home>/.env`` into the process environment (override=False, outer env wins)."""
        import dotenv

        dotenv.load_dotenv(self._home / ".env", override=False)

    def _load_config(self) -> "DoloresConfig":
        from ._ego import DoloresConfig

        marker = self._home / ".dolores.yml"
        if not marker.exists():
            return DoloresConfig()
        data = yaml.safe_load(marker.read_text(encoding="utf-8")) or {}
        # 旧 stub 曾把 dsh 可执行路径写进 dsh.binary; 该机制已删除 (统一走 DSH_BINARY env).
        # 老 ghost home 若还留着这个键, 拔掉并 warn, 而不是让 forbid-extra 把它变成启动失败.
        dsh_section = data.get("dsh")
        if isinstance(dsh_section, dict) and "binary" in dsh_section:
            legacy = dsh_section.pop("binary")
            self.logger.warning(
                "ignoring legacy dsh.binary=%r in %s; pin the dsh binary with DSH_BINARY "
                "in the ghost's .env instead",
                legacy,
                marker,
            )
        return DoloresConfig(**data)

    def _write_version(self, version: str) -> None:
        """Read-rewrite the version marker; every other ``.dolores.yml`` field is preserved.

        Seeds the stub config on a fresh home (init): the stub carries non-default config
        (``dirs``, ``memento.force_tokens``) that the pydantic defaults must not substitute.
        """
        marker = self._home / ".dolores.yml"
        if not marker.exists():
            shutil.copy2(self._meta.stubs_dir() / ".dolores.yml", marker)
        config = self._load_config()
        config.version = version
        marker.write_text(
            yaml.safe_dump(
                config.model_dump(mode="json", exclude_defaults=True, exclude_none=True),
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    def _load_ego_config(self) -> "DoloresEgoConfig":
        return self._load_config().ego

    def _materialize_dirs(self) -> None:
        for d in self._load_config().dirs:
            (self._home / d).mkdir(parents=True, exist_ok=True)

    # -- dsh home: provision + plugin bundle -----------------------------------

    def _prepare_dsh_home(self) -> None:
        """Make the dsh home whole at every start -- no parameters, no manual step.

        Four idempotent steps, in order:

        1. **provision**: when the profile has never existed, dsh creates it
           (``--dump-config`` composes without booting). The layout belongs to dsh, so a dsh
           upgrade is also a layout upgrade; we no longer copy a home skeleton of our own.
        2. **install the plugin bundle**: a content-fingerprinted copy under
           ``profiles/node_modules``, copied only when the shipped bytes changed. That is the
           whole upgrade story -- replace the package, restart the ghost.
        3. **retire the previous generation's trace**: a bare ``.ts`` beside the profile and a
           relative-path entry in the profile's own patch layer.
        4. **seed what is genuinely ours** into that profile layer: the host-plane
           suppressions (when absent), then the provider block (when absent).
        """
        from ghoshell_moss.deepseek_harness.v0_2_0 import (
            bundle_dir,
            installed_patch,
            refresh_bundle,
            resolve_dsh_binary,
        )

        config = self._load_config().dsh
        home = self._resolve_dsh_home(config.home)
        profile = config.profile or "web"
        binary = resolve_dsh_binary()
        if _kernel_has_builtin_plugins():
            # The optional ghoshell-dolores-kernel wheel already ships all three bundles in
            # its web-app patch. Do not copy them into this home and do not pass their
            # --patch layers: the same entry ids inserted twice would mount each plugin
            # twice. Old copies left by earlier boots are retired so profile-local resolution
            # cannot shadow the built-in code.
            self._retire_installed_bundles(home)
            self._plugin_patches = []
            self._ensure_profile(home, profile, binary)
        else:
            refresh_bundle(
                source=self._meta.dsh_plugin_bundle(),
                name=_DSH_PLUGIN_NAME,
                home=home,
                profile=profile,
                binary=binary,
                init=True,
                transform=_strip_types,
                # verify by package name: the loader entry id is also carried by the legacy layer
                # that migration has not removed yet, so it would not prove anything on the first
                # migrated boot.
                verify_marker=_DSH_PLUGIN_NAME,
            )
            self._plugin_patches = [installed_patch(home, _DSH_PLUGIN_NAME)]
            # The session verbs (anchor / chat off record) live in the ghoshell-dsh bundle, not in the
            # ghost's own plugin. Installing it here is what makes a ghost home able to talk to a past
            # context without inventing a second implementation of the same verb.
            #
            # A failure here degrades, it does not stop the ghost: without the bundle the ego still
            # boots, and only the verbs that ride on it answer with an error. That is the difference
            # between a missing capability and a dead body.
            try:
                refresh_bundle(
                    source=bundle_dir(),
                    name=_DSH_SERVICE_NAME,
                    home=home,
                    profile=profile,
                    binary=binary,
                    init=True,
                    verify_marker=_DSH_SERVICE_NAME,
                )
            except Exception:  # a missing verb must not take the ego down
                self.logger.exception("dolores: cannot install the %s bundle", _DSH_SERVICE_NAME)
            else:
                self._plugin_patches.append(installed_patch(home, _DSH_SERVICE_NAME))
        self._retire_legacy_plugin(home, profile)
        self._seed_profile_suppressions(home, profile)
        self._sync_providers(home, profile)

    def _retire_installed_bundles(self, home: Path) -> None:
        """Remove old copied plugin bundles once a bundled kernel supplies them.

        The launcher no longer passes their patch layers, and a leftover copy under
        ``profiles/node_modules/@local`` could shadow the installation's built-in package
        with stale code. Only our three exact package directories are removed.
        """
        root = home / "profiles" / "node_modules"
        for name in _BUILTIN_KERNEL_BUNDLES:
            target = root / name
            if not target.exists():
                continue
            try:
                shutil.rmtree(target)
            except OSError:
                self.logger.warning("dolores: cannot retire copied bundle %s", target)
            else:
                self.logger.info("dolores: retired copied bundle %s (bundled kernel)", name)

    def _ensure_profile(self, home: Path, profile: str, binary: str) -> None:
        """Provision the dsh home/profile through ``--dump-config`` when it does not exist yet."""
        if (home / "profiles" / profile / "package.json").is_file():
            return
        home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["DSH_HOME"] = str(home)
        result = subprocess.run(
            [str(binary), "--profile", profile, "--dump-config"],
            cwd=str(home),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if result.returncode != 0:
            tail = f"{result.stdout}\n{result.stderr}"[-2000:]
            raise RuntimeError(f"dsh could not provision profile {profile!r}:\n{tail}")

    def _retire_legacy_plugin(self, home: Path, profile: str) -> None:
        """Remove the plugin registration an older build planted in the profile's own layer.

        Left in place it would either load the plugin twice or point at a file that no longer
        exists. Removal is by id, and only for a block that still names the legacy file: the
        rest of that patch layer belongs to the ghost, so it is never rewritten wholesale.
        """
        profile_dir = home / "profiles" / profile
        legacy = profile_dir / _LEGACY_PLUGIN_FILE
        if legacy.is_file():
            legacy.unlink()
            self.logger.info("dolores: retired the legacy plugin copy at %s", legacy)
        patch = profile_dir / "cordis.patch.yml"
        if not patch.is_file():
            return
        text = patch.read_text(encoding="utf-8")
        stripped = _strip_legacy_insert(text)
        if stripped is None:
            return
        patch.write_text(stripped, encoding="utf-8")
        self.logger.info("dolores: retired the legacy plugin entry from %s", patch)

    def _seed_profile_suppressions(self, home: Path, profile: str) -> None:
        """Seed the host-plane suppressions once; an already seeded layer is left alone."""
        patch = home / "profiles" / profile / "cordis.patch.yml"
        text = patch.read_text(encoding="utf-8") if patch.is_file() else ""
        seeded = _seed_suppressions(text)
        if seeded == text:
            return
        patch.parent.mkdir(parents=True, exist_ok=True)
        patch.write_text(seeded, encoding="utf-8")

    def _sync_default_model(self) -> tuple[str, str] | None:
        """Seed-once ``agent-default-model`` into dsh settings — only when the section is absent.

        Reads the pair from ``DoloresMeta.default_model``; env fallback was removed (that was
        the wrong seam — the ghost home's settings.yaml is the right one). After the first
        seed the section belongs to the ghost home (dsh web Models page can rewrite it live);
        later Python-side changes to ``default_model`` do **not** chase an existing home.
        """
        pair = self._meta.default_model
        if pair is None:
            return None
        provider, model = pair[0].strip(), pair[1].strip()
        if not provider or not model:
            return None
        path = self._resolve_dsh_home(self._load_config().dsh.home) / _SETTINGS_FILE
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        seeded = _seed_model_section(text, provider, model)
        if seeded is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(seeded, encoding="utf-8")
        self.logger.info("dsh default model seeded as %s/%s", provider, model)
        return provider, model

    def _sync_providers(self, home: Path, profile: str) -> None:
        """Seed-once meta.providers into the profile's own patch layer.

        We append (never replace) an ``id: llm-pi-ai`` entry carrying the declared providers;
        the seed marker is that literal id, so once it is there we never append again. The
        provider map rides **under `config:`** -- the loader hands a plugin ``entry.config`` and
        ignores every other key on the entry, so a flat ``providers:`` would seed a file that
        reads correctly and does nothing.
        """
        providers = self._meta.llm_providers
        if not providers:
            return
        target = home / "profiles" / profile / "cordis.patch.yml"
        text = target.read_text(encoding="utf-8") if target.exists() else ""
        if re.search(r"^\s*-?\s*id:\s*" + re.escape(_PI_AI_ID) + r"\s*$", text, re.MULTILINE):
            return
        block = _render_provider_block(providers)
        if not block["providers"]:
            return
        rendered = yaml.safe_dump(
            [{"id": _PI_AI_ID, "config": block}], allow_unicode=True, sort_keys=False,
        )
        if text and not text.endswith("\n"):
            text += "\n"
        combined = text + "\n# llm-pi-ai providers -- seeded once from DoloresMeta.providers.\n" + rendered
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(combined, encoding="utf-8")
        self.logger.info("dsh providers seeded for routes: %s", list(block["providers"].keys()))

    def _resolve_dsh_home(self, home: str | Path | None) -> Path:
        if home is None:
            return self._home / ".dsh"
        p = Path(home)
        return p if p.is_absolute() else (self._home / p)
