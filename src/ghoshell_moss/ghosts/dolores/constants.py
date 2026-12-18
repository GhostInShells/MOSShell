"""Dolores prototype constants — paths and cross-module protocol names.

Module-level only (no package export): a magic value should be findable here before it is
used in a chain. The ghost home itself is **not** resolved here — components resolve it from
the registered ghost (``home()`` / ``home_meta_dir()``), the only source of truth.
"""

DOLORES_META_DIRECTORY = ".dolores"
"""The ghost home's mechanism directory — prompts, configs, and other meta assets."""

DOLORES_PROMPTS_DIRECTORY = "prompts"
"""Prompt versions under the meta directory: one directory per key, one file per version."""

DOLORES_CONFIGS_DIRECTORY = "configs"
"""Typed runtime configs under the meta directory (YAML, one file per ConfigType)."""

DOLORES_EMANATIONS_SUBPATH = "python/src/DOLORES/emanations"
"""The ghost's own emanation kinds, under the home's Python capability tree.

Kinds are modules in the package the startup already puts on ``sys.path``; discovery
compiles them from the file, so a rescan picks up an edit without a restart. This is the
only writable source of kinds — shipped kinds live in the ``emanation.kinds`` package."""

NIRMANAKAYA_REMINDER = "emanation-reminder"
"""The container a forked emanation receives: where it is — the stream, the point, the capabilities."""

SESSION_POSITION_REMINDER = "session-position"
"""The container carrying a session's coordinates and role, delivered every epoch."""

EGO_OWNER_NAME = 'ego'

ALIVE_EGO_SESSION_SYMBOL = "Ψ"
"""The title of the one live ego session — the current breathing span, and only that one.

The title template (``DoloresEgoConfig.session_title``) prefixes every new ego session with it;
the boot rule archives every other Ψ/Ω-titled session, so "exactly one live Ψ" stays true.
"""

ARCHIVED_EGO_SESSION_SYMBOL = "Ω"
"""The title prefix of a closed ego session — the span that has ended.

Omega is the letter after psi and the last of the alphabet: Ψ → Ω reads as one life span. It is
also the marker the boot rule greps for, so a crash that left an already-closed session
unarchived is still collected on the next boot.
"""

NIRMANAKAYA = "Emanation"
"""A concurrent self: the same inception and the same existence trajectory, in another context.

The value is the English token the model reads; the doctrinal CJK spelling (應身) is kept as a
gloss in the prompt, where it costs two tokens and carries the reading "the same one, appearing
in several places" rather than "a lesser copy".
"""

NIRMANAKAYA_SESSION_SYMBOL = "Δ"
"""The title symbol of a concurrent emanation session — the delta of the same self: a branching
distributary, not a lesser copy. Together with Ψ / Ω / Σ it forms the session-title vocabulary:
Ψ faces, Δ branches, Ω closes, Σ is the ghost as the sum of all its sessions."""

GHOST_SYMBOL = "Σ"
"""The symbol of the ghost as a whole — the sum of all its sessions across time (ego Ψ, archived Ω,
emanations Δ). Not a session: the persistent existence the sessions together form."""
