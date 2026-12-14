#!/usr/bin/env python3
"""
策略执行器（低层动作）：参考 EA SEED 论文《Reinforcement Learning for High-Level Strategic Control in
Tower Defense Games》（arXiv 2406.07980）的结构——高层只决定"现在执行哪一类策略"，
每个执行器负责"种哪张卡、种在哪一格"。

执行器：
  SOW_SUN   产阳光：向日葵等，种在最后两列
  ATTACK    进攻：射手类，优先补"有僵尸但没射手"的行，否则补射手最少的行
  DEFEND    防御：坚果类，种在有射手的危险行、射手前方、僵尸左侧
  PREPARE   铺垫：睡莲，铺在空水面上
  EMERGENCY 急救：樱桃/窝瓜/辣椒等一次性植物，打最靠左的僵尸

同一份代码同时用于模拟器训练（sim/hrl_env.py）和真实游戏（src/strategy.py），保证学到的策略能直接搬到实机。
输入只依赖 GameState（真实感知层/模拟器都能产出）、卡槽信息和"每格上是什么角色的植物"。
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from state import GameState

NOOP, SOW_SUN, ATTACK, DEFEND, PREPARE, EMERGENCY = range(6)
ACTION_NAMES = ["等待", "产阳光", "进攻", "防御", "铺垫", "急救"]
ROLE_OF_ACTION = {SOW_SUN: "sunflower", ATTACK: "attacker", DEFEND: "defender",
                  PREPARE: "aquatic", EMERGENCY: "emergency"}

# 植物名 -> 角色（与 strategy.CHOOSER_ROLES 一致，但用名字索引，便于模拟器使用）
PLANT_ROLE = {
    "sunflower": "sunflower", "sunshroom": "sunflower", "twinsunflower": "sunflower",
    "peashooter": "attacker", "snowpea": "attacker", "repeater": "attacker", "threepeater": "attacker",
    "splitpea": "attacker", "starfruit": "attacker", "cactus": "attacker", "gatlingpea": "attacker",
    "puffshroom": "attacker", "fumeshroom": "attacker", "scaredyshroom": "attacker", "chomper": "attacker",
    "cabbagepult": "attacker", "kernelpult": "attacker", "melonpult": "attacker", "wintermelon": "attacker",
    "gloomshroom": "attacker", "cattail": "attacker", "seashroom": "attacker",
    "wallnut": "defender", "tallnut": "defender", "pumpkin": "defender",
    "lilypad": "aquatic", "flowerpot": "aquatic",
    "cherrybomb": "emergency", "squash": "emergency", "jalapeno": "emergency", "potatomine": "emergency",
    "doomshroom": "emergency", "iceshroom": "emergency", "tanglekelp": "emergency",
}


@dataclass
class Card:
    slot: int
    name: str
    role: str
    cost: int
    ready: bool  # 冷却完毕且阳光足够


Placement = Tuple[int, int, int]  # (卡槽, 行, 列)


def _lead(st: GameState) -> Dict[int, int]:
    """每行最靠左的僵尸所在列"""
    out: Dict[int, int] = {}
    for t in st.threats:
        out[t.row] = min(out.get(t.row, 9), t.leftmost_col)
    return out


def _land_free(st, r, c, roles) -> bool:
    if not (0 <= r < st.rows and 0 <= c < st.cols):
        return False
    if st.grid[r][c].terrain == "water":
        return roles.get((r, c)) == "aquatic"  # 睡莲上还没种东西（种了之后角色会被覆盖）
    return not st.grid[r][c].occupied and (r, c) not in roles


def _cards(cards: List[Card], role: str) -> List[Card]:
    return [c for c in cards if c.role == role and c.ready]


def sow_sun(st: GameState, cards: List[Card], roles) -> Optional[Placement]:
    cs = _cards(cards, "sunflower")
    if not cs:
        return None
    card = min(cs, key=lambda c: c.cost)
    lead = _lead(st)
    rows = sorted(range(st.rows), key=lambda r: (lead.get(r, 9) < 4, abs(r - (st.rows - 1) / 2)))
    for c in (0, 1, 2):
        for r in rows:
            if lead.get(r, 9) <= c + 1:
                continue  # 僵尸已逼近，别往这里种向日葵
            if _land_free(st, r, c, roles):
                return card.slot, r, c
    return None


def attack(st: GameState, cards: List[Card], roles) -> Optional[Placement]:
    cs = _cards(cards, "attacker")
    if not cs:
        return None
    lead = _lead(st)
    n_atk = {r: sum(1 for (rr, _), v in roles.items() if rr == r and v == "attacker") for r in range(st.rows)}
    uncovered = sorted([r for r in lead if n_atk[r] == 0], key=lambda r: lead[r])
    if uncovered:
        card = min(cs, key=lambda c: c.cost)   # 急需：最便宜的射手
        rows = uncovered
    else:
        card = max(cs, key=lambda c: c.cost)   # 平时：买得起的最强射手
        rows = sorted(range(st.rows), key=lambda r: (n_atk[r], lead.get(r, 9)))
    for r in rows:
        for c in (2, 3, 1, 4, 0, 5):
            if c >= lead.get(r, 9) - 1:
                continue  # 射手要种在僵尸左侧，留出至少一格射击距离
            if _land_free(st, r, c, roles):
                return card.slot, r, c
    return None


def defend(st: GameState, cards: List[Card], roles) -> Optional[Placement]:
    cs = _cards(cards, "defender")
    if not cs:
        return None
    card = min(cs, key=lambda c: c.cost)
    lead = _lead(st)
    atk_cols = {}
    for (r, c), v in roles.items():
        if v == "attacker":
            atk_cols[r] = max(atk_cols.get(r, -1), c)
    # 有射手的行，按僵尸距离排序（没僵尸的行排在后面，提前布防）
    rows = sorted(atk_cols, key=lambda r: lead.get(r, 9))
    for r in rows:
        front = atk_cols[r]
        for c in range(min(lead.get(r, 9) - 1, 7), front, -1):  # 尽量靠前（右），但在僵尸左侧
            if (r, c) in roles and roles[(r, c)] == "defender":
                break  # 这一行已经有坚果在这个位置之前
            if _land_free(st, r, c, roles):
                return card.slot, r, c
    return None


def prepare(st: GameState, cards: List[Card], roles) -> Optional[Placement]:
    cs = _cards(cards, "aquatic")
    if not cs:
        return None
    card = cs[0]
    for c in (0, 1, 2, 3, 4, 5):
        for r in range(st.rows):
            if st.grid[r][c].terrain == "water" and (r, c) not in roles and not st.grid[r][c].occupied:
                return card.slot, r, c
    return None


def emergency(st: GameState, cards: List[Card], roles) -> Optional[Placement]:
    cs = _cards(cards, "emergency")
    if not cs or not st.threats:
        return None
    lead = _lead(st)
    target_r = min(lead, key=lambda r: lead[r])
    col = lead[target_r]
    if col > 4:
        return None  # 僵尸还远，不浪费一次性植物
    # 卡：窝瓜（便宜）优先，其次辣椒、樱桃
    pref = {"squash": 0, "potatomine": 1, "jalapeno": 2, "cherrybomb": 3}
    card = min(cs, key=lambda c: pref.get(c.name, 5))
    for c in (col, col - 1, col + 1):
        if 0 <= c < st.cols and _land_free(st, target_r, c, roles):
            return card.slot, target_r, c
    return None


EXECUTORS = {SOW_SUN: sow_sun, ATTACK: attack, DEFEND: defend, PREPARE: prepare, EMERGENCY: emergency}


def available(st: GameState, cards: List[Card], roles) -> Dict[int, Placement]:
    """每个高层动作当前能执行的具体摆放；不在字典里的动作即不可用（用于动作屏蔽）"""
    out = {}
    for a, fn in EXECUTORS.items():
        p = fn(st, cards, roles)
        if p is not None:
            out[a] = p
    return out


def heuristic_choice(st: GameState, avail: Dict[int, Placement], roles) -> int:
    """手写优先级（论文中的 HAI 基线）：急救 > 补无射手的危险行 > 铺垫 > 经济(上限10) > 进攻 > 防御"""
    lead = _lead(st)
    n_sun = sum(1 for v in roles.values() if v == "sunflower")
    n_atk = sum(1 for v in roles.values() if v == "attacker")
    atk_rows = {r for (r, _), v in roles.items() if v == "attacker"}
    if EMERGENCY in avail and any(c <= 1 or (r not in atk_rows and c <= 3) for r, c in lead.items()):
        return EMERGENCY
    if ATTACK in avail and any(r not in atk_rows and c <= 6 for r, c in lead.items()):
        return ATTACK
    if PREPARE in avail:
        return PREPARE
    if SOW_SUN in avail and n_sun < min(10, max(6, 3 + 2 * n_atk)):
        return SOW_SUN
    if ATTACK in avail:
        return ATTACK
    if DEFEND in avail:
        return DEFEND
    return NOOP
