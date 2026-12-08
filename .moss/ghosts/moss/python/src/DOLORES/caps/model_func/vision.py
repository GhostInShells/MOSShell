"""Vision caps — one file in, one typed answer out.

Every cap here takes a `Path` and nothing else: the file IS the prompt. Reading this module
should tell you how to call it without reading how `ModelFunc` works.

It is also this home's reference cap — kept small enough to read whole and indexed by
`moss codex cap`, so "how do I write one of these" has a running answer instead of a
paragraph. When a new cap is needed, copy this shape rather than invent one.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field
from typing_extensions import Self

from ghoshell_moss.caps import ModelFunc
from ghoshell_moss.message import Prompt

__all__ = ["Clothing", "Person", "DetectPeople"]


class Clothing(BaseModel):
    """What one body is wearing, split so each part is checkable on its own."""

    upper: str = Field(description="上衣：颜色 + 品类 + 显著图案")
    lower: str = Field(description="下装：颜色 + 品类")
    accessories: list[str] = Field(default_factory=list, description="眼镜、帽子、饰物等，逐件列出")


class Person(BaseModel):
    """One person the model found in the frame — index, look, dress, posture, place."""

    index: int = Field(description="从左到右的序号，从 1 开始")
    appearance: str = Field(description="一句话外观：年龄感、发型、体态")
    clothing: Clothing
    posture: str = Field(description="姿态：手放哪里、朝向、与相邻的人的关系")
    region: str = Field(description="在画面里的位置：left / center / right")


class DetectPeople(ModelFunc):
    """Count the people in one image and describe each, left to right.

    `detected` is the answer: one `Person` per body in the frame, in reading order.
    """

    detected: list[Person]

    @classmethod
    async def detect(cls, path: str | Path, ask: str = "") -> Self:
        """Ask about one image file — the only entry point a source reader needs.

        :param path: the image; a relative path resolves against cwd.
        :param ask: extra question-words appended after the image; empty uses the class
            docstring alone. To ask a different shape, define another class instead.
        """
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"{cls.__name__}: no such file: {p}")
        text = f"@{p.name}" if not ask else f"@{p.name}\n{ask}"
        return await super().run(Prompt(text, base_dir=p.parent))
