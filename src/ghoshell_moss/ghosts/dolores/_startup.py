"""Startup document — parsed shape of ``startup/{mode}.startup.yml``.

Fed by :meth:`Dolores._load_startup` at ``__aenter__``; consumed by
:meth:`Dolores.startup` (command + instruction → self-wake signal). Every field is
optional: an empty startup doc is a silent boot.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from ._quick_replies import QuickReplyDoc, coerce_doc

__all__ = ["StartupDoc"]


class StartupDoc(BaseModel):
    """One yaml file, one dataclass — the ghost's boot-time payload.

    :param description: Free-form label of what this startup is for; not consumed by
        the runtime, kept as a self-explanatory hint for whoever edits the file.
    :param command: A CTML fragment executed as the ghost's first action on boot.
        Empty = no forced first action.
    :param instruction: Boot-time instruction prepended to the ego's first turn.
        Empty = no boot instruction.
    :param default_thinking_effort: The depth the ghost declares at boot (``off`` /
        ``low`` / ``high`` / ``max``). Empty = declare nothing, leaving the depth to
        dsh/UI (the deployment's default model selection). A declared depth is written
        once and then lives in the request header — it does not pin the session, so
        the UI can still change it later.
    :param quick_replies: Preset quick replies for ``moss_reply_first(quick=KEY)``:
        ``{key: "text"}`` (fires ``<say>text</say>``) or ``{key: {description, ctml}}``.
    """

    description: str = Field(default="", description="Free-form label.")
    command: str = Field(default="", description="Forced first CTML action.")
    instruction: str = Field(default="", description="Boot-time instruction.")
    default_thinking_effort: str = Field(
        default="",
        description="Boot-time thinking depth declaration (off/low/high/max). Empty = leave it to dsh/UI.",
    )

    quick_replies: dict[str, QuickReplyDoc] = Field(
        default_factory=dict,
        description="Preset quick replies for moss_reply_first(quick=KEY); a string value fires <say>text</say>.",
    )

    @field_validator("quick_replies", mode="before")
    @classmethod
    def _coerce_quick_replies(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        return {str(key): coerce_doc(raw) for key, raw in value.items()}

    @field_validator("default_thinking_effort", mode="before")
    @classmethod
    def _plain_off_is_a_depth(cls, value: object) -> object:
        """YAML 1.1 reads an unquoted ``off`` as ``False``. Accept it as the depth, not as an error.

        Guards the whole doc: a validation error here would be caught upstream and drop the entire
        startup (instruction included) over one hand-written scalar.
        """
        return "off" if value is False else value
