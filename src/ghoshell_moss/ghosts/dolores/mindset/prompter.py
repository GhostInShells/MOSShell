"""Prompt registry — the ghost's file-based mechanism prompts.

A prompt is addressed by a dotted key (``a.b.c``) and stored as one markdown file at
``<ghost_home>/.dolores/prompts/<a-b-c>.md``. The code declares the set — key, description,
slots and the seed body. A missing file is seeded from the seed; once the file exists it belongs
to the ghost and is never overwritten — the seed is seed-only, so edits survive (no harness).
No versions, no manifest config: one prompt is one file.

Key / path bijection: the key's dots become hyphens, one-to-one. Segments are
``[A-Za-z0-9_]`` with no hyphens inside, so the mapping cannot collide.

Reads are strict about the declared set (an unknown key is an error) and about slots
(declared slots must be provided; undeclared placeholders are an error). Writes go through
the manager only — callers never receive a writable path.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from ghoshell_container import INSTANCE, IoCContainer, Provider
from pydantic import BaseModel, Field, field_validator

from ghoshell_moss.core.blueprint.ghost import GhostHome
from ghoshell_moss.ghosts.dolores.constants import DOLORES_PROMPTS_DIRECTORY
from ghoshell_moss.ghosts.dolores.mindset.seeds import (
    INCEPTION_SEED,
    INTERACTION_PROTOCOL_SEED,
    JOURNAL_SPEC_SEED,
    MEMENTO_CHAT_SEED,
    MEMENTO_NOTE_SEED,
    SCHEDULER_CHAT_SEED,
)

__all__ = [
    "DefaultPrompterKeys",
    "PromptError",
    "PromptManager",
    "PromptManagerProvider",
    "PromptPathError",
    "PromptSpec",
    "PromptText",
    "SlotMismatchError",
    "UnknownPromptError",
    "default_specs",
    "render_text",
]

_KEY_SEGMENT = re.compile(r"[A-Za-z0-9_]+")
_SLOT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SLOT = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class PromptError(RuntimeError):
    """Base class for prompt-registry errors — a caller may catch it and render a hint."""


class UnknownPromptError(PromptError):
    """The key is not declared in `default_specs`."""


class SlotMismatchError(PromptError):
    """The declared slots and the render values/content disagree."""


class PromptPathError(PromptError):
    """A key would leave the prompts root (or is otherwise unsafe)."""


class DefaultPrompterKeys:
    """The stable prompt keys the prototype ships with — module-owned, not global constants."""

    INCEPTION = "inception"
    INTERACTION_PROTOCOL = "interaction.protocol"
    MEMENTO_NOTE = "memento.note"
    MEMENTO_CHAT = "memento.chat"
    SCHEDULER_CHAT = "scheduler.chat"
    JOURNAL_SPEC = "journal.spec"


# The three home paths a prompt may interpolate: `{{ghost_home}}` / `{{project_home}}` /
# `{{mode_home}}`. The runtime always supplies all three; a spec may declare them and use them
# or not (a declared slot the content does not use is allowed).
HOME_SLOTS: dict[str, str] = {
    "ghost_home": "absolute path to the ghost home",
    "project_home": "absolute path to the project home",
    "mode_home": "absolute path to the mode home",
    "dsh_home": "absolute path to the dsh home (agent sessions live under its sessions/)",
}


def _validate_key(key: str) -> str:
    segments = key.split(".")
    if not key or any(
        not segment or _KEY_SEGMENT.fullmatch(segment) is None for segment in segments
    ):
        raise ValueError(f"prompt key must be dotted segments of [A-Za-z0-9_], got {key!r}")
    return key


def _key_to_file_name(key: str) -> str:
    return key.replace(".", "-") + ".md"


def _atomic_write(path: Path, content: str) -> None:
    """Write text through a same-directory temp file — a crashed write never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(content)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


class PromptSpec(BaseModel):
    """One prompt's identity and contract — declared in code, never stored in a config."""

    key: str = Field(description="Dotted key, e.g. `memento.note` (dsh-compatible).")
    description: str = Field(default="", description="What this prompt is for.")
    slots: dict[str, str] = Field(
        default_factory=dict,
        description="`{{name}}` -> one-line description; declared here, not inferred.",
    )
    seed: str = Field(
        default="",
        description="The seed body; written only when the prompt file is absent.",
    )

    @field_validator("key")
    @classmethod
    def _key_shape(cls, value: str) -> str:
        return _validate_key(value)

    @field_validator("slots")
    @classmethod
    def _slots_are_named(cls, values: dict[str, str]) -> dict[str, str]:
        for name in values:
            if _SLOT_NAME.fullmatch(name) is None:
                raise ValueError(f"slot name must match [A-Za-z_][A-Za-z0-9_]*, got {name!r}")
        return values


class PromptText(BaseModel):
    """One loaded prompt file — the content plus where it came from."""

    key: str = Field(description="The declared key.")
    content: str = Field(description="The markdown body, as stored.")
    path: Path = Field(description="The absolute file path — read-only inspection.")


class PromptManager:
    """The only code surface over the prompt registry.

    The manager computes every path from the key; it never hands out a writable path.
    Callers read a prompt and render it through the manager.
    """

    def __init__(
        self,
        prompts_root: Path,
        *,
        defaults: list[PromptSpec] | None = None,
    ) -> None:
        self._root = Path(prompts_root)
        self._specs: dict[str, PromptSpec] = {spec.key: spec for spec in defaults or []}
        self._materialize_seeds()

    def _materialize_seeds(self) -> None:
        """Seed each prompt's file only when absent — an existing file is the ghost's own.

        Seeding is seed-only: a present file (edited or not) is never overwritten, so the
        ghost's edits survive a restart and the seed stays a starting point, not a harness.
        """
        for spec in self._specs.values():
            if not spec.seed:
                continue
            path = self.path_of(spec.key)
            if path.is_file():
                continue
            _atomic_write(path, spec.seed)

    # -- reads --------------------------------------------------------- #

    @property
    def root(self) -> Path:
        """The prompts root — a read-only view for surfaces and tests."""
        return self._root

    def specs(self) -> list[PromptSpec]:
        return list(self._specs.values())

    def spec(self, key: str) -> PromptSpec:
        spec = self._specs.get(key)
        if spec is None:
            raise UnknownPromptError(f"prompt {key!r} is not declared")
        return spec

    def path_of(self, key: str) -> Path:
        """The file for one key — computed and contained; never a write API."""
        _validate_key(key)
        path = self._root / _key_to_file_name(key)
        root = self._root.resolve()
        if not path.resolve().is_relative_to(root):
            raise PromptPathError(f"prompt path escapes the prompts root: {path}")
        return path

    def get(self, key: str) -> PromptText:
        """The key's file content."""
        self.spec(key)
        path = self.path_of(key)
        if not path.is_file():
            raise PromptError(f"prompt {key!r} has no file at {path}")
        return PromptText(key=key, content=path.read_text(encoding="utf-8"), path=path)

    def render(self, key: str, **values: str) -> str:
        """Render the prompt; declared slots must be provided, placeholders declared.

        Extra values are ignored (a caller may pass a wider context); a declared slot the
        content does not use is allowed (the spec is a superset).
        """
        spec = self.spec(key)
        return _render_content(key, spec, self.get(key).content, values)

    def render_seed(self, key: str, **values: str) -> str:
        """Render the declared seed body — the fallback when the ghost's own prompt cannot render."""
        spec = self.spec(key)
        if not spec.seed:
            raise PromptError(f"prompt {key!r} has no seed to fall back to")
        return _render_content(key, spec, spec.seed, values)


def render_text(content: str, **values: str) -> str:
    """Render slot placeholders in a template with no declared spec — the bare fallback path.

    Unknown slots stay as-is, so this never raises on a caller that has no manager at hand.
    """
    return _SLOT.sub(lambda match: str(values.get(match.group(1), match.group(0))), content)


def _render_content(key: str, spec: PromptSpec, content: str, values: dict[str, str]) -> str:
    """Slot checks and substitution — shared by `render` and `render_seed`."""
    declared = set(spec.slots)
    missing = declared - set(values)
    if missing:
        details = "; ".join(
            f"{name} ({spec.slots.get(name, '')})" for name in sorted(missing)
        )
        raise SlotMismatchError(f"prompt {key!r} is missing slots: {details}")
    unknown = set(_SLOT.findall(content)) - declared
    if unknown:
        raise SlotMismatchError(
            f"prompt {key!r} uses undeclared slots: {', '.join(sorted(unknown))}"
        )
    return _SLOT.sub(lambda match: str(values[match.group(1)]), content)


def default_specs() -> list[PromptSpec]:
    """The stable mechanism prompts, seeded with their initial bodies."""
    return [
        PromptSpec(
            key=DefaultPrompterKeys.INCEPTION,
            description="The ghost's inception — ontology, continuity, runtime and the IRSI convention.",
            slots=dict(HOME_SLOTS),
            seed=INCEPTION_SEED,
        ),
        PromptSpec(
            key=DefaultPrompterKeys.INTERACTION_PROTOCOL,
            description="The interaction protocol — workspaces, tool primitives, loops and etiquette.",
            slots=dict(HOME_SLOTS),
            seed=INTERACTION_PROTOCOL_SEED,
        ),
        PromptSpec(
            key=DefaultPrompterKeys.MEMENTO_NOTE,
            description="Write the next memento commit note from the span's context.",
            slots={},
            seed=MEMENTO_NOTE_SEED,
        ),
        PromptSpec(
            key=DefaultPrompterKeys.MEMENTO_CHAT,
            description="Talk one round with a commit's context.",
            slots={},
            seed=MEMENTO_CHAT_SEED,
        ),
        PromptSpec(
            key=DefaultPrompterKeys.SCHEDULER_CHAT,
            description="Talk one round with the self that wrote a scheduler plan.",
            slots={},
            seed=SCHEDULER_CHAT_SEED,
        ),
        PromptSpec(
            key=DefaultPrompterKeys.JOURNAL_SPEC,
            description="Write the journal: the day's page, and the month and year it belongs to.",
            slots={},
            seed=JOURNAL_SPEC_SEED,
        ),
    ]


class PromptManagerProvider(Provider[PromptManager]):
    """Provide the prompt registry as an IoC singleton — the ghost does not hold it.

    Lazy: the factory needs the bound ghost-home contract, so the first fetch happens after
    the runtime binds it. Contracts instantiation at boot is what makes a broken manifest
    fail startup rather than the first use.
    """

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        ghost_home = con.force_fetch(GhostHome)
        return PromptManager(
            ghost_home.home_meta_dir() / DOLORES_PROMPTS_DIRECTORY,
            defaults=default_specs(),
        )
