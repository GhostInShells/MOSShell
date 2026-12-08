"""ModelFunc — a model call whose data structure is its answer."""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING

from pydantic import BaseModel
from typing_extensions import Self

from ghoshell_moss.code_as_prompt import CAP
from ghoshell_moss.message import Prompt

if TYPE_CHECKING:
    from ghoshell_moss.contracts.llms import LLMFuncResult, LLMFuncs

__all__ = ["ModelFunc", "ModelFuncConfig", "call_model"]


class ModelFuncConfig(BaseModel):
    """What a class fixes about the call — the only part a caller may replace for one turn."""

    instruction: str = ""


class ModelFunc(CAP, BaseModel, ABC):
    """The fields are what the model answers with.

        class NameProject(ModelFunc):
            '''Name a software project from its idea, in one word.'''

            name: str
            why: str = ""

        answer = await NameProject.run("a shell for ghosts")
        answer.name                     # the field, typed and validated

    `run()` returns an instance of the class itself — the model's answer, validated against
    these fields. The prompt is a string or a `Prompt` (the `@` file protocol applies).
    """

    def __repr__(self) -> str:
        """Print the answer as the data structure it is — indented JSON, field order kept.

        The default pydantic repr is one long line; a nested answer read from a terminal is
        worth more than a compact one.
        """
        return self.model_dump_json(indent=2)

    def __str__(self) -> str:
        """`print(answer)` reads the same as `repr(answer)` — pydantic keeps its own `__str__`."""
        return self.model_dump_json(indent=2)

    @classmethod
    def default_config(cls) -> ModelFuncConfig:
        """The instruction this class always uses — override to fix one."""
        return ModelFuncConfig()

    @classmethod
    def result_type(cls) -> type[BaseModel]:
        """The shape the model must answer in — this class, unless a subclass says otherwise."""
        return cls

    @classmethod
    async def run(cls, prompt: "str | Prompt" = "", config: ModelFuncConfig | None = None) -> Self:
        """Ask the model, and answer as this class."""
        cfg = config or cls.default_config()
        answer = await call_model(
            prompt,
            instruction=cfg.instruction or (cls.__doc__ or "").strip(),
            result_type=cls.result_type(),
        )
        if answer.result is None:
            raise ValueError(f"{cls.__name__}: the model answered without structured output")
        return cls.model_validate(answer.result)


async def call_model(
        prompt: "str | Prompt",
        *,
        instruction: str,
        result_type: type[BaseModel],
) -> "LLMFuncResult":
    """One structured call: a prompt source becomes message blocks, the engine does the rest."""
    engine = model_engine()
    blocks = (prompt if isinstance(prompt, Prompt) else Prompt(prompt)).messages()
    return await engine.call_messages(
        instruction=instruction,
        prompt=blocks,
        result_type=result_type,
    )


def model_engine() -> "LLMFuncs":
    """The process's model engine — a provider of the project, so every caller reaches the same one."""
    from ghoshell_moss.contracts.llms import LLMFuncs
    from ghoshell_moss.core.blueprint.project import Project

    project = Project.discover()
    project.bootstrap()
    return project.container.force_fetch(LLMFuncs)
