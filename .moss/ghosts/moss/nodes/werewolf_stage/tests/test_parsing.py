"""The answer formats: seat, potion, shot."""

from __future__ import annotations

from stage.game import parse_poison, parse_save, parse_seat, parse_shoot

BY_NAME = {"林岚": 1, "赵川": 2, "许星": 3}


def test_parse_seat_reads_marker_name_or_number() -> None:
    names = {1: "林岚", 2: "赵川", 3: "许星"}
    assert parse_seat("VOTE: 2", [1, 2], names) == 2
    assert parse_seat("我投赵川", [1, 2], names) == 2
    assert parse_seat("就 3 号吧", [1, 2], names) is None
    assert parse_seat("VOTE: 9", [1, 2], names) is None


def test_parse_witch_lines() -> None:
    assert parse_save("SAVE: yes\nPOISON: 4") is True
    assert parse_save("SAVE: no") is False
    assert parse_save("随便") is None
    assert parse_poison("POISON: none", BY_NAME) == (True, None)
    assert parse_poison("POISON: 7", BY_NAME) == (True, 7)
    assert parse_poison("POISON: 许星", BY_NAME) == (True, 3)
    assert parse_poison("不毒", BY_NAME) == (False, None)


def test_parse_hunter_shot() -> None:
    assert parse_shoot("SHOOT: 5", BY_NAME) == (True, 5)
    assert parse_shoot("SHOOT: 赵川", BY_NAME) == (True, 2)
    assert parse_shoot("SHOOT: none", BY_NAME) == (True, None)
    assert parse_shoot("不开枪", BY_NAME) == (False, None)
