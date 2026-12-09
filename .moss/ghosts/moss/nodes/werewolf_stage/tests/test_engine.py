"""The engine: deterministic transitions, no agents."""

from __future__ import annotations

import random

from stage.engine import DAY_LIMIT, Game, Role

NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
DECK = [
    Role.WOLF,
    Role.WOLF,
    Role.WOLF,
    Role.SEER,
    Role.WITCH,
    Role.HUNTER,
    Role.VILLAGER,
    Role.VILLAGER,
    Role.VILLAGER,
]


def _game(seed: int = 7) -> Game:
    return Game(NAMES, random.Random(seed))


def _fixed() -> Game:
    return Game(NAMES, random.Random(7), roles=list(DECK), shuffle=False)


def test_deck_is_three_wolves_one_seer_witch_hunter_three_villagers() -> None:
    game = _game()
    roles = sorted(player.role.value for player in game.players.values())
    assert roles == ["hunter", "seer", "villager", "villager", "villager", "witch", "wolf", "wolf", "wolf"]


def test_wolves_kill_the_agreed_target() -> None:
    game = _fixed()
    result = game.night({1: 7, 2: 7, 3: 7}, 4)
    assert result.wolf_victim == 7
    assert result.killed == [7]
    assert not game.players[7].alive


def test_witch_saves_the_victim_and_spends_the_antidote() -> None:
    game = _fixed()
    result = game.night({1: 7, 2: 7, 3: 7}, 4, witch_save=True)
    assert result.saved is True
    assert result.killed == []
    assert game.witch().antidote is False


def test_witch_cannot_save_herself() -> None:
    game = _fixed()
    result = game.night({1: 5, 2: 5, 3: 5}, 4, witch_save=True)
    assert result.wolf_victim == 5
    assert result.saved is False
    assert 5 in result.killed


def test_poison_kills_a_second_player() -> None:
    game = _fixed()
    result = game.night({1: 7, 2: 7, 3: 7}, 4, witch_poison=8)
    assert sorted(result.killed) == [7, 8]
    assert game.witch().poison is False


def test_one_potion_per_night() -> None:
    game = _fixed()
    result = game.night({1: 7, 2: 7, 3: 7}, 4, witch_save=True, witch_poison=8)
    assert result.saved is True
    assert result.poisoned is None
    assert game.witch().antidote is False
    assert game.witch().poison is True


def test_hunter_can_be_killed_by_a_shot() -> None:
    game = _fixed()
    assert game.kill(6) is True
    assert game.players[6].alive is False
    assert game.kill(6) is False


def test_vote_ignores_self_and_dead_votes() -> None:
    game = _fixed()
    result = game.vote({7: 7, 8: 999})
    assert result.votes == {}
    assert result.exiled is None


def test_vote_tie_exiles_nobody() -> None:
    game = _fixed()
    result = game.vote({7: 8, 8: 9})
    assert result.tie is True
    assert result.exiled is None


def test_parity_wins_for_wolves() -> None:
    game = _fixed()
    for seat in (7, 8, 9):
        game.kill(seat)
        if game.winner() is not None:
            break
    assert game.winner() == "wolves"


def test_no_wolves_wins_for_villagers() -> None:
    game = _fixed()
    for seat in (1, 2, 3):
        game.kill(seat)
    assert game.winner() == "villagers"


def test_day_limit_is_a_draw() -> None:
    game = _fixed()
    game.day = DAY_LIMIT
    assert game.winner() == "draw"
