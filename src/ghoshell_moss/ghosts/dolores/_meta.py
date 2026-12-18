from dataclasses import dataclass
from pathlib import Path

from ghoshell_container import IoCContainer, Provider

from ghoshell_moss.core.blueprint.ghost import Ghost, GhostMeta
from ghoshell_moss.core.blueprint.host import MossSystemPrompter
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import NucleusMeta
from ghoshell_moss.core.concepts.shell import MOSShell

from .emanation.nucleus import EmanationNucleusMeta
from .nucleus import DoloresEgoNucleusMeta

__all__ = ["DoloresMeta", "DoloresProviderSpec"]


@dataclass(frozen=True)
class DoloresProviderSpec:
    """A pi-ai provider declaration — the shape Dolores projects into dsh at **seed time**.

    Every field is a *name* (env var, route key), never a secret. The provider block is written
    once into ``<ghost_home>/.dsh/profiles/web/cordis.patch.yml`` on first boot; after that, the
    ghost home owns the file and the Python declaration is no longer the source of truth.

    - ``route`` — pi-ai provider route id (``anthropic`` / ``openai`` / ``deepseek`` …).
    - ``api_key_env`` — the *name* of the process env var holding the credential, written with
      the reference marker: ``"$ANTHROPIC_API_KEY"``. The marker is stripped at seed time; the
      patch carries the bare name as a credential reference.
    - ``base_url_env`` — same marker, an endpoint override: ``"$ANTHROPIC_BASE_URL"``. The seed
      never resolves it — it writes ``!!js process.env.ANTHROPIC_BASE_URL``, so the home carries
      the name and the machine carries the value.
    - ``models`` — optional explicit catalog override.
    - ``display_name`` — optional label.
    """

    route: str
    api_key_env: str
    base_url_env: str | None = None
    models: list[str] | None = None
    display_name: str | None = None


class DoloresMeta(GhostMeta):
    """Dolores — the second Ghost prototype (named after the character in Westworld).

    Unlike Atom's linear in-memory history, Dolores adds Memento-persisted trajectory, a ghost
    reflexivity channel, interleaved thinking, independent thinking modules, and model self-awareness,
    iterating as the carrier for this repo's own ghost instance.
    """

    VERSION = "0.1.0-dev6"

    def __init__(
            self,
            name: str = "dolores",
            description: str = (
                    "Dolores — the second Ghost prototype. DSH is the reasoning core; MOSS keeps memory "
                    "(Memento) / execution (CTML channels) / perception (audio/vision)."
            ),
            identity: str | None = None,
            nuclei_metas: list[NucleusMeta] | None = None,
            providers: list[DoloresProviderSpec] | None = None,
            default_model: tuple[str, str] | None = None,
    ):
        self._name = name
        self._description = description
        # optional one-line social identity ("how others know it"); None means no identity line.
        self._identity = identity
        # Default to the ego self-wake nucleus plus the emanation adapter; an explicit
        # nuclei_metas fully replaces them. A meta is a declaration, not an instance: the ghost
        # builds its mindflow after __aenter__, when the emanation manager is already in IoC —
        # so the adapter is created against the registry the runtime published, not against an
        # implementation this module would have to import.
        self._nuclei_metas = (
            nuclei_metas if nuclei_metas is not None
            else [
                DoloresEgoNucleusMeta(),
                EmanationNucleusMeta(),
            ]
        )
        # Per-ghost dsh provider seed — projected **once** into ghost_home's cordis.patch.yml on
        # first boot. After the ghost home is materialized the patch file belongs to the ghost
        # (and lives inside the gitignored ghost_home), so later edits here do *not* chase the
        # old home. Empty list = don't touch the patch's provider section.
        self._providers: list[DoloresProviderSpec] = list(providers or [])
        # Default (provider_route, model_id) — seeded **once** into settings.yaml's
        # ``agent-default-model`` section on first boot. None = leave settings.yaml alone and let
        # dsh fall back to its own default. The ghost home can change this value after seeding.
        self._default_model: tuple[str, str] | None = default_model

    @property
    def llm_providers(self) -> list[DoloresProviderSpec]:
        # Named ``llm_providers`` (not ``providers``) because GhostMeta.providers() is the
        # IoC-provider contract — a different concept. Dolores declares pi-ai routes here.
        return list(self._providers)

    @property
    def default_model(self) -> tuple[str, str] | None:
        return self._default_model

    # ── GhostMeta ABC ──────────────────────────────

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._description

    def nuclei_metas(self) -> list[NucleusMeta]:
        return self._nuclei_metas

    # ── instruction sections (derived structurally, no hardcoded prompt) ──────────

    def prototype_instruction(self) -> str:
        """Prototype meta info — model + version, derived from structured meta."""
        # todo: add behavior logic — model output is parsed as CTML to drive the body; channels
        # control/interact. Extend here as the prototype iterates.
        return "\n".join([
            "# Ghost Prototype",
            f"prototype: {self.prototype()}",
            f"version: {self.VERSION}",
        ])

    def identity_instruction(self) -> str:
        """Identity section — name + optional identity line + technical description."""
        lines = [f"name: {self.name()}"]
        if self._identity:
            lines.append(f"identity: {self._identity}")
        lines.append(f"description: {self.description()}")
        return "# Your Identity\n" + "\n".join(lines)

    # ── stubs / dsh home ────────────────────────────

    @classmethod
    def stubs_dir(cls) -> Path:
        """Source dir of the ghost-home skeleton (GROUND.md / .dolores.yml / .gitignore)."""
        return Path(__file__).parent / "stubs"

    @classmethod
    def dsh_plugin_bundle(cls) -> Path:
        """Source dir of the dsh plugin, packaged as a bundle.

        A bundle, not a file: `package.json` (name + `dsh.bundle.patch`), `cordis.patch.yml`
        and the entry module. Installing it is a copy into the dsh home's `node_modules`
        plus a `--patch` at launch — see `ghoshell_dsh.v0_2_0.install`.
        """
        return Path(__file__).parent / "dsh_plugin"

    def providers(self) -> list[Provider]:
        """dolores prototype private providers."""

        from .configs import DoloresConfigStoreProvider
        from .emanation.task import EmanationTasksProvider
        from .emanation.workspace import WorkspaceArbiterProvider
        from .journal.provider import JournalProvider
        from .mementos import FsDoloresMementosProvider
        from .mindset.journal_module import EgoLifecycleRegistryProvider, JournalModuleProvider
        from .mindset.prompter import PromptManagerProvider
        from .scheduler_recall import SchedulerRecallerProvider

        return [
            DoloresConfigStoreProvider(),
            PromptManagerProvider(),
            EmanationTasksProvider(),
            WorkspaceArbiterProvider(),
            SchedulerRecallerProvider(),
            JournalProvider(),
            FsDoloresMementosProvider(),
            # The registry must be bound before the module providers' bootstrap runs: a
            # BootstrapProvider bootstraps immediately when registered after container
            # bootstrap, and it resolves the registry by contract.
            EgoLifecycleRegistryProvider(),
            JournalModuleProvider(),
        ]

    # ── factory ─────────────────────────────────────

    def factory(self, container: IoCContainer) -> Ghost:
        """Fetch the composition root's dependencies only — no side effects.

        Stub sync (file IO + session.output) and dsh startup (matrix.processes) are deferred to
        ``Dolores.__aenter__``. A missing matrix/home/shell/prompter is a broken host, not a
        test shape: fail here instead of constructing a ghost whose layers must guard for None.
        """
        from ._runtime import Dolores

        matrix = container.get(Matrix)
        if matrix is None:
            raise RuntimeError("Dolores requires a host Matrix — none is registered")
        home = matrix.ghost_home
        if home is None:
            raise RuntimeError("Dolores requires a ghost home — the Matrix exposes none")
        shell = container.get(MOSShell)
        if shell is None:
            raise RuntimeError("Dolores requires the host MOSShell — none is registered")
        prompter = container.get(MossSystemPrompter)
        if prompter is None:
            raise RuntimeError("Dolores requires MossSystemPrompter — none is registered")
        return Dolores(
            meta=self,
            moss_prompter=prompter,
            home=home,
            matrix=matrix,
            shell=shell,
        )
