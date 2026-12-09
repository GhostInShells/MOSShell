"""Persona first, role second — and the nine chairs stay public."""

from __future__ import annotations

from stage.engine import Role
from stage.personas import PERSONAS, intro_prompt, persona_prompt, role_prompt


def test_nine_personas_unique_in_name_seat_and_voice() -> None:
    assert len(PERSONAS) == 9
    assert sorted(persona.seat for persona in PERSONAS.values()) == list(range(1, 10))
    names = [persona.name for persona in PERSONAS.values()]
    voices = [persona.speaker for persona in PERSONAS.values()]
    assert len(set(names)) == 9
    assert len(set(voices)) == 9
    assert all(persona.description and persona.voice_note for persona in PERSONAS.values())


def test_persona_prompt_does_not_name_a_role() -> None:
    for persona in PERSONAS.values():
        text = persona_prompt(persona)
        assert "你的身份" not in text
        for role in ("预言家", "女巫", "猎人", "村民"):
            assert role not in text
        assert "狼人" not in text.replace("狼人杀", "")


def test_intro_puts_persona_before_role() -> None:
    persona = PERSONAS[2]
    text = intro_prompt(persona, Role.WOLF, [5, 8])
    assert text.index(persona.name) < text.index("你的身份 · 狼人")
    assert "梁雪" in text and "田禾" in text


def test_special_roles_carry_their_mechanics() -> None:
    witch = role_prompt(PERSONAS[1], Role.WITCH)
    assert "解药" in witch and "毒药" in witch and "不能救自己" in witch
    hunter = role_prompt(PERSONAS[1], Role.HUNTER)
    assert "开枪" in hunter and "毒死" in hunter
    seer = role_prompt(PERSONAS[1], Role.SEER)
    assert "查验" in seer
