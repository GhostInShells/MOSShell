"""ModelFunc — the class is the answer: `run()` hands back its own typed instance."""

import asyncio
import types

from ghoshell_moss.caps.model_func import ModelFunc, ModelFuncConfig
from ghoshell_moss.message import Prompt


class _NameProject(ModelFunc):
    """Name a software project from one idea, in one word."""

    name: str
    why: str = ""

    @classmethod
    def default_config(cls) -> ModelFuncConfig:
        return ModelFuncConfig(instruction="You name software projects.")


class _Engine:
    def __init__(self, result=None) -> None:
        self.calls: list[dict] = []
        self._result = result

    async def call_messages(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(result=self._result, content="raw", usage={}, cast=0.0, retries=0)


def _bind(monkeypatch, engine: _Engine) -> None:
    monkeypatch.setattr("ghoshell_moss.caps.model_func.model_engine", lambda: engine)


def test_the_answer_is_the_class_itself(monkeypatch):
    engine = _Engine(result={"name": "ghosts", "why": "a shell for them"})
    _bind(monkeypatch, engine)

    answer = asyncio.run(_NameProject.run("a shell for ghosts"))

    assert isinstance(answer, _NameProject)
    assert (answer.name, answer.why) == ("ghosts", "a shell for them")
    call = engine.calls[0]
    assert call["instruction"] == "You name software projects."
    assert call["result_type"] is _NameProject  # the class is what the model fills
    assert call["prompt"][0].to_content_string() == "a shell for ghosts"


def test_a_prompt_object_carries_its_own_files(monkeypatch):
    engine = _Engine(result={"name": "x"})
    _bind(monkeypatch, engine)

    asyncio.run(_NameProject.run(Prompt("name this")))

    assert engine.calls[0]["prompt"][0].to_content_string() == "name this"


def test_an_empty_instruction_falls_back_to_the_docstring(monkeypatch):
    engine = _Engine(result={"name": "x"})
    _bind(monkeypatch, engine)

    class _Bare(ModelFunc):
        """Repeat what you were given."""

        text: str = ""

    asyncio.run(_Bare.run("hi"))

    assert engine.calls[0]["instruction"] == "Repeat what you were given."


def test_a_config_replaces_the_classes_instruction(monkeypatch):
    engine = _Engine(result={"name": "x"})
    _bind(monkeypatch, engine)

    asyncio.run(_NameProject.run("x", config=ModelFuncConfig(instruction="other")))

    assert engine.calls[0]["instruction"] == "other"


def test_an_answer_without_structure_is_refused(monkeypatch):
    _bind(monkeypatch, _Engine(result=None))

    try:
        asyncio.run(_NameProject.run("x"))
    except ValueError as exc:
        assert "structured output" in str(exc)
    else:
        raise AssertionError("a plain-text answer must not become an instance")
