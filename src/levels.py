#!/usr/bin/env python3
"""
冒险模式关卡表（规则与数值取自开源逆向工程项目 Patoke/re-plants-vs-zombies 的源码：
Lawn/Zombie.cpp gZombieDefs、Lawn/Plant.cpp gPlantDefs、LawnApp.cpp、Board.cpp）。

关卡编号：level = (area - 1) * 10 + sub，例如 1-1 -> 1，5-10 -> 50。
本存档已通关过一次冒险模式（二周目）：每关都可自选卡、所有植物已解锁、有 10 个卡槽，
二周目还会出现"戴夫替你选几张卡"的关卡。下面的规则同时注明了一周目才有的差异。
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---- 僵尸：(内部名, 中文名, 最早出现关卡, 是否只在泳池) ----
ZOMBIES = [
    ("normal", "普通僵尸", 1, False),
    ("flag", "旗帜僵尸", 1, False),
    ("cone", "路障僵尸", 3, False),
    ("pole", "撑杆僵尸", 6, False),
    ("bucket", "铁桶僵尸", 8, False),
    ("newspaper", "读报僵尸", 11, False),
    ("door", "铁栅门僵尸", 13, False),
    ("football", "橄榄球僵尸", 16, False),
    ("dancer", "舞王僵尸", 18, False),
    ("ducky", "鸭子救生圈僵尸", 21, False),
    ("snorkel", "潜水僵尸", 23, True),
    ("zomboni", "冰车僵尸", 26, False),
    ("bobsled", "雪橇僵尸小队", 26, False),
    ("dolphin", "海豚骑士僵尸", 28, True),
    ("jack", "小丑僵尸", 31, False),
    ("balloon", "气球僵尸", 33, False),
    ("digger", "矿工僵尸", 36, False),
    ("pogo", "跳跳僵尸", 38, False),
    ("bungee", "蹦极僵尸", 41, False),
    ("ladder", "扶梯僵尸", 43, False),
    ("catapult", "投篮车僵尸", 46, False),
    ("gargantuar", "巨人僵尸", 48, False),
    ("imp", "小鬼僵尸", 48, False),
    ("boss", "僵王博士", 50, False),
]

# ---- 植物：选卡网格坐标 (行, 列) -> (内部名, 阳光, 冷却秒) ----
# 选卡网格按枚举顺序每行 8 个排列（实测与 Replanted 选卡页一致）
_PLANTS_IN_ORDER = [
    ("peashooter", 100, 7.5), ("sunflower", 50, 7.5), ("cherrybomb", 150, 50), ("wallnut", 50, 30),
    ("potatomine", 25, 30), ("snowpea", 175, 7.5), ("chomper", 150, 7.5), ("repeater", 200, 7.5),
    ("puffshroom", 0, 7.5), ("sunshroom", 25, 7.5), ("fumeshroom", 75, 7.5), ("gravebuster", 75, 7.5),
    ("hypnoshroom", 75, 30), ("scaredyshroom", 25, 7.5), ("iceshroom", 75, 50), ("doomshroom", 125, 50),
    ("lilypad", 25, 7.5), ("squash", 50, 30), ("threepeater", 325, 7.5), ("tanglekelp", 25, 30),
    ("jalapeno", 125, 50), ("spikeweed", 100, 7.5), ("torchwood", 175, 7.5), ("tallnut", 125, 30),
    ("seashroom", 0, 30), ("plantern", 25, 30), ("cactus", 125, 7.5), ("blover", 100, 7.5),
    ("splitpea", 125, 7.5), ("starfruit", 125, 7.5), ("pumpkin", 125, 30), ("magnetshroom", 100, 7.5),
    ("cabbagepult", 100, 7.5), ("flowerpot", 25, 7.5), ("kernelpult", 100, 7.5), ("coffeebean", 75, 7.5),
    ("garlic", 50, 7.5), ("umbrella", 100, 7.5), ("marigold", 50, 30), ("melonpult", 300, 7.5),
    ("gatlingpea", 250, 50), ("twinsunflower", 150, 50), ("gloomshroom", 150, 50), ("cattail", 225, 50),
    ("wintermelon", 200, 50), ("goldmagnet", 50, 50), ("spikerock", 125, 50), ("cobcannon", 500, 50),
]
PLANTS: Dict[Tuple[int, int], Tuple[str, int, float]] = {
    (i // 8, i % 8): p for i, p in enumerate(_PLANTS_IN_ORDER)
}
PLANT_POS: Dict[str, Tuple[int, int]] = {name: rc for rc, (name, _, _) in PLANTS.items()}

# 夜间型蘑菇：白天会睡着（除非用咖啡豆唤醒）
MUSHROOMS = {"puffshroom", "sunshroom", "fumeshroom", "hypnoshroom", "scaredyshroom", "iceshroom",
             "doomshroom", "seashroom", "magnetshroom", "gloomshroom"}

# ---- 特殊关卡 ----
SPECIAL = {
    5: "wallnut_bowling",     # 1-5 坚果保龄球
    10: "conveyor",           # 1-10 传送带（小 Boss 关）
    15: "whack_a_zombie",     # 2-5 锤僵尸
    20: "conveyor",           # 2-10 传送带
    25: "little_trouble",     # 3-5 小僵尸大麻烦（传送带）
    30: "conveyor",           # 3-10 传送带
    35: "vasebreaker",        # 4-5 罐子关（砸罐子）
    40: "conveyor",           # 4-10 暴风雨夜（传送带）
    45: "conveyor",           # 5-5 蹦极闪电战（传送带）
    50: "boss",               # 5-10 僵王博士（传送带）
}


@dataclass
class LevelInfo:
    area: int
    sub: int
    level: int
    scene: str                 # day / night / pool / fog / roof / boss
    night: bool
    rows: int                  # 草坪行数（含水路）
    water_rows: List[int]      # 水路所在行（0 起）
    special: Optional[str]     # None 表示普通关
    zombies: List[str] = field(default_factory=list)   # 可能出现的僵尸（上限集合）
    new_plant_first_time: Optional[str] = None         # 一周目通关该关解锁的植物

    @property
    def name(self) -> str:
        return f"{self.area}-{self.sub}"


def level_number(area: int, sub: int) -> int:
    return (area - 1) * 10 + sub


def scene_of(level: int) -> str:
    if level == 35:
        return "night"  # 4-5 罐子关在夜晚背景
    if level <= 10:
        return "day"
    if level <= 20:
        return "night"
    if level <= 30:
        return "pool"
    if level <= 40:
        return "fog"
    if level <= 49:
        return "roof"
    return "boss"


def award_plant(level: int) -> Optional[str]:
    """一周目通关该关解锁的植物（LawnApp::GetAwardSeedForLevel）"""
    area, sub = (level - 1) // 10 + 1, (level - 1) % 10 + 1
    v = (area - 1) * 8 + sub
    if sub >= 10:
        v -= 2
    elif sub >= 5:
        v -= 1
    v = min(v, 40)
    prev = 0
    if level > 1:
        pa, ps = (level - 2) // 10 + 1, (level - 2) % 10 + 1
        prev = (pa - 1) * 8 + ps - (2 if ps >= 10 else 1 if ps >= 5 else 0)
        prev = min(prev, 40)
    return _PLANTS_IN_ORDER[v - 1][0] if v > prev else None


def level_info(area: int, sub: int) -> LevelInfo:
    lv = level_number(area, sub)
    scene = scene_of(lv)
    night = (11 <= lv <= 20) or (31 <= lv <= 40) or lv == 50
    has_pool = scene in ("pool", "fog")
    rows = 6 if has_pool else 5
    water = [2, 3] if has_pool else []
    zombies = []
    for key, _, start, pool_only in ZOMBIES:
        if key in ("boss",) and lv != 50:
            continue
        if lv < start:
            continue
        if pool_only and not has_pool:
            continue
        if key in ("digger",) and scene == "roof":
            continue  # 屋顶没有泥土可钻
        if key in ("bobsled",) and scene not in ("pool", "fog"):
            continue  # 雪橇需要冰道，只跟着冰车出现在有冰道的关卡（近似）
        zombies.append(key)
    return LevelInfo(area, sub, lv, scene, night, rows, water, SPECIAL.get(lv), zombies, award_plant(lv))


ALL_LEVELS = [level_info(a, s) for a in range(1, 6) for s in range(1, 11)]


if __name__ == "__main__":
    for li in ALL_LEVELS:
        print(f"{li.name:>5} {li.scene:<5} {'夜' if li.night else '昼'} {li.rows}行 "
              f"{li.special or '':<16} 新植物:{li.new_plant_first_time or '-':<13} 僵尸:{','.join(li.zombies)}")
