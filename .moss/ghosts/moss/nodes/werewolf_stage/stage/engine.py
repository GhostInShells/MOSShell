"""Nine-player Werewolf — pure state and transitions; no agents, no I/O.

The table: 3 wolves, 1 seer, 1 witch, 1 hunter, 3 villagers.

Night: the wolves pick one non-wolf victim (a tie among their proposals picks one at
random); the witch — after seeing the victim — may use her one antidote (never on herself)
or her one poison, at most one potion per night; the seer checks one player. A victim of
the wolves' knife dies unless saved; the poison kills whoever it names.

Day: the dead are announced; the living speak in seat order; then one vote — most votes
exiled, a tie exiles nobody. The hunter may shoot one player when he dies by the wolves'
knife or by exile, never when poisoned.

Wolves win at parity, villagers at zero wolves, and the day limit turns a stalemate into a
draw. This module is the typed substrate the rest of the node trusts: every transition is
here, and nothing else invents a rule.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "DAY_LIMIT",
    "Game",
    "NightResult",
    "Player",
    "ROLE_CN",
    "Role",
    "VoteResult",
    "role_cn",
]

DAY_LIMIT = 8

_UNSET: object = object()

ROLE_DECK = [
    "wolf",
    "wolf",
    "wolf",
    "seer",
    "witch",
    "hunter",
    "villager",
    "villager",
    "villager",
]


class Role(str, Enum):
    WOLF = "wolf"
    SEER = "seer"
    WITCH = "witch"
    HUNTER = "hunter"
    VILLAGER = "villager"


ROLE_CN = {
    Role.WOLF: "狼人",
    Role.SEER: "预言家",
    Role.WITCH: "女巫",
    Role.HUNTER: "猎人",
    Role.VILLAGER: "村民",
}


def role_cn(role: Role) -> str:
    return ROLE_CN[role]


@dataclass
class Player:
    seat: int
    name: str
    role: Role
    alive: bool = True
    checks: list[tuple[int, bool]] = field(default_factory=list)
    antidote: bool = True
    poison: bool = True


@dataclass(frozen=True)
class NightResult:
    wolf_victim: int | None
    saved: bool
    poisoned: int | None
    killed: list[int]
    seer_target: int | None
    seer_is_wolf: bool | None


@dataclass(frozen=True)
class VoteResult:
    votes: dict[int, int]
    exiled: int | None
    tie: bool


def _role_deck() -> list[Role]:
    return [Role(value) for value in ROLE_DECK]


class Game:
    """One nine-player game's state. Every read is honest; every transition is a rule."""

    def __init__(
        self,
        names: list[str],
        rng: random.Random | None = None,
        roles: list[Role] | None = None,
        shuffle: bool = True,
    ) -> None:
        if len(names) != 9:
            raise ValueError("a nine-player game needs exactly nine names")
        self.rng = rng or random.Random()
        deck = list(roles) if roles is not None else _role_deck()
        if sorted(role.value for role in deck) != sorted(ROLE_DECK):
            raise ValueError("the role deck must be 3 wolves, 1 seer, 1 witch, 1 hunter, 3 villagers")
        if shuffle:
            self.rng.shuffle(deck)
        self.players: dict[int, Player] = {
            seat: Player(seat=seat, name=name, role=deck[seat - 1])
            for seat, name in enumerate(names, start=1)
        }
        self.day = 0
        self.log: list[str] = []

    # -- reads ----------------------------------------------------------- #

    def alive(self) -> list[Player]:
        return [player for player in self.players.values() if player.alive]

    def alive_seats(self) -> list[int]:
        return [player.seat for player in self.alive()]

    def wolves(self) -> list[Player]:
        return [player for player in self.players.values() if player.role is Role.WOLF and player.alive]

    def seer(self) -> Player | None:
        for player in self.players.values():
            if player.role is Role.SEER:
                return player
        return None

    def witch(self) -> Player | None:
        for player in self.players.values():
            if player.role is Role.WITCH:
                return player
        return None

    def hunter(self) -> Player | None:
        for player in self.players.values():
            if player.role is Role.HUNTER:
                return player
        return None

    def partner_of(self, seat: int) -> list[int]:
        return [
            player.seat
            for player in self.players.values()
            if player.seat != seat and player.role is Role.WOLF
        ]

    def winner(self) -> str | None:
        """``wolves`` / ``villagers`` / ``draw``; None while the game is still open."""
        wolves = len(self.wolves())
        others = len(self.alive()) - wolves
        if wolves == 0:
            return "villagers"
        if wolves >= others:
            return "wolves"
        if self.day >= DAY_LIMIT:
            return "draw"
        return None

    def public_state(self) -> list[str]:
        living = "、".join(f"{p.seat} 号 {p.name}" for p in self.alive()) or "无"
        dead = "、".join(f"{p.seat} 号 {p.name}" for p in self.players.values() if not p.alive) or "无"
        return [f"存活：{living}", f"死亡：{dead}"]

    # -- transitions ------------------------------------------------------ #

    def start_day(self) -> None:
        self.day += 1

    def wolf_victim(self, wolf_targets: dict[int, int]) -> int | None:
        """The target the wolves' proposals resolve to (a tie is broken by fate)."""
        legal = [
            target
            for target in wolf_targets.values()
            if target in self.players
            and self.players[target].alive
            and self.players[target].role is not Role.WOLF
        ]
        if not legal:
            return None
        counts = Counter(legal)
        top = counts.most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:
            return top[0][0]
        tied = [seat for seat, count in counts.items() if count == top[0][1]]
        return self.rng.choice(tied)

    def night(
        self,
        wolf_targets: dict[int, int],
        seer_target: int | None,
        *,
        witch_save: bool = False,
        witch_poison: int | None = None,
        wolf_victim: int | None | object = _UNSET,
    ) -> NightResult:
        """Resolve one night: wolf knife, witch's one potion, seer's check, then deaths.

        Pass ``wolf_victim`` when the session already showed the knife to the witch; the
        tie-break must not be rolled twice.
        """
        victim = self.wolf_victim(wolf_targets) if wolf_victim is _UNSET else wolf_victim
        witch = self.witch()
        saved = False
        if (
            victim is not None
            and witch is not None
            and witch.alive
            and witch.antidote
            and witch_save
            and victim != witch.seat
        ):
            saved = True
            witch.antidote = False
        poisoned: int | None = None
        if (
            witch is not None
            and witch.alive
            and witch.poison
            and witch_poison is not None
            and witch_poison in self.players
            and self.players[witch_poison].alive
            and witch_poison != witch.seat
        ):
            # One potion per night: the antidote and the poison never share a night.
            if not saved:
                poisoned = witch_poison
                witch.poison = False
        killed: list[int] = []
        if victim is not None and not saved:
            killed.append(victim)
        if poisoned is not None and poisoned not in killed:
            killed.append(poisoned)
        for seat in killed:
            self.players[seat].alive = False
        seer_is_wolf: bool | None = None
        seer = self.seer()
        if seer is not None and seer_target is not None and seer_target in self.players:
            seer_is_wolf = self.players[seer_target].role is Role.WOLF
            seer.checks.append((seer_target, seer_is_wolf))
        return NightResult(
            wolf_victim=victim,
            saved=saved,
            poisoned=poisoned,
            killed=killed,
            seer_target=seer_target,
            seer_is_wolf=seer_is_wolf,
        )

    def kill(self, seat: int) -> bool:
        """Kill one player now (the hunter's shot); True when a living player died."""
        if seat in self.players and self.players[seat].alive:
            self.players[seat].alive = False
            return True
        return False

    def vote(self, votes: dict[int, int]) -> VoteResult:
        """Resolve one day's vote. Self-votes and votes for the dead are ignored."""
        legal = {
            voter: target
            for voter, target in votes.items()
            if voter in self.players
            and self.players[voter].alive
            and target in self.players
            and self.players[target].alive
            and target != voter
        }
        counts = Counter(legal.values())
        exiled: int | None = None
        tie = False
        if counts:
            top = counts.most_common()
            if len(top) == 1 or top[0][1] > top[1][1]:
                exiled = top[0][0]
            else:
                tie = True
        if exiled is not None:
            self.players[exiled].alive = False
        return VoteResult(votes=legal, exiled=exiled, tie=tie)
