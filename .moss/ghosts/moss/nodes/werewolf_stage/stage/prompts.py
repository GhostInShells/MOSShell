"""What a player sees, and the exact words it is asked with.

The state packet is injected without a turn; every ask is one short question. Two rules
shape this module:

- **Names, not numbers.** The table talks about people ("阿川", "阿雪"); a seat number is a
  fallback the parser still accepts, not the way a player is addressed.
- **A shared roster.** Everyone gets the same public table — name, one-line description,
  voice — plus who is alive; only the private block differs per player.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .engine import Role, role_cn

__all__ = [
    "View",
    "hunter_ask",
    "hunter_retry",
    "speak_ask",
    "state_text",
    "target_ask",
    "target_retry",
    "vote_ask",
    "vote_retry",
    "witch_ask",
    "witch_retry",
]


@dataclass(frozen=True)
class View:
    """One player's slice of the game, at the moment it is asked to act."""

    seat: int
    name: str
    role: Role
    day: int
    phase: str  # "night" | "day" | "death"
    alive: list[tuple[int, str]]
    dead: list[tuple[int, str]]
    public_log: list[str]
    private: list[str]
    candidates: list[int] = field(default_factory=list)
    roster: list[dict] = field(default_factory=list)

    def name_of(self, seat: int) -> str:
        for row in self.roster:
            if row["seat"] == seat:
                return str(row["name"])
        return f"{seat} 号"

    def names_of(self, seats: list[int]) -> list[str]:
        return [self.name_of(seat) for seat in seats]


def state_text(view: View) -> str:
    """The per-turn state packet — injected, never asked."""
    living = "、".join(name for _, name in view.alive) or "无"
    dead = "、".join(name for _, name in view.dead) or "无"
    private = "\n".join(f"- {line}" for line in view.private) or "- 无"
    log = "\n".join(f"- {line}" for line in view.public_log[-16:]) or "- 无"
    roster = "\n".join(
        f"- {row['seat']} {row['name']} — {row['description']} · 声音：{row['voice_note']} · "
        f"{'在座' if row.get('alive', True) else '出局'}"
        for row in view.roster
    )
    phase = {"night": f"第 {view.day} 夜", "death": "出局", "day": f"第 {view.day} 天"}[view.phase]
    return f"""【{phase} · {view.name}】
存活：{living}
死亡：{dead}
你的身份：{role_cn(view.role)}（私有）
你的私有信息：
{private}

【圆桌 · 公开印象】
{roster}

最近的公开记录：
{log}"""


def speak_ask(view: View) -> str:
    return (
        f"现在轮到「{view.name}」发言。以{view.name}的口吻说 2-3 句中文，分析局势并指出你怀疑的人。"
        "称呼别人用名字。不要使用任何工具。"
    )


def _candidate_names(view: View) -> str:
    return "、".join(view.names_of(view.candidates)) or "无"


def vote_ask(view: View) -> str:
    return (
        f"现在投票。候选：{_candidate_names(view)}。以「{view.name}」的口吻用一句话说明理由，"
        "最后一行必须是：VOTE: 名字"
    )


def vote_retry(view: View) -> str:
    return f"你上一轮没有给出合法的 VOTE 行。只输出一行：VOTE: 名字（候选：{_candidate_names(view)}）"


def target_ask(view: View, kind: str) -> str:
    names = _candidate_names(view)
    action = "选择一名玩家击杀" if kind == "kill" else "选择一名玩家查验"
    return f"今晚你要{action}。候选：{names}。用一句话说明，最后一行必须是：TARGET: 名字"


def target_retry(view: View) -> str:
    return f"你上一轮没有给出合法的 TARGET 行。只输出一行：TARGET: 名字（候选：{_candidate_names(view)}）"


def witch_ask(view: View, victim: int | None, antidote: bool, poison: bool) -> str:
    """The witch wakes after the wolves: she sees the knife, then chooses one potion."""
    if victim is None:
        head = "今晚没有人被狼人袭击。"
    elif victim == view.seat:
        head = "今晚狼人袭击了你。女巫不能自救。"
    else:
        head = f"今晚狼人袭击了「{view.name_of(victim)}」。"
    return f"""{head}
你的药：解药{"未用" if antidote else "已用"}，毒药{"未用" if poison else "已用"}。
同一晚只能用一瓶药。你要救人吗？要毒谁？用一句话说明，最后两行必须是：
SAVE: yes 或 SAVE: no
POISON: 名字 或 POISON: none
（可毒候选：{_candidate_names(view)}）"""


def witch_retry(view: View, victim: int | None) -> str:
    return """你上一轮没有给出合法的用药格式。只输出两行：
SAVE: yes 或 SAVE: no
POISON: 名字 或 POISON: none"""


def hunter_ask(view: View, cause: str) -> str:
    reason = "狼人的刀" if cause == "wolf" else "投票放逐"
    return f"""你被{reason}出局了。你是猎人，可以开枪带走一名存活玩家。
候选：{_candidate_names(view)}。用一句话说明，最后一行必须是：SHOOT: 名字（放弃写 SHOOT: none）"""


def hunter_retry(view: View) -> str:
    return f"你上一轮没有给出合法的 SHOOT 行。只输出一行：SHOOT: 名字 或 SHOOT: none（候选：{_candidate_names(view)}）"
