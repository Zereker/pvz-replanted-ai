#!/usr/bin/env python3
"""
冒险模式模拟环境：基于 PvZ-Emulator（dnartz/PvZ-Emulator，原版 PvZ 战斗逻辑的 C++ 复刻，Python 模块名 pvzemu）。

模拟器原本只模拟生存无尽模式（每波 50 只僵尸）。我们给它加了 3 个接口（见 sim/README.md 的补丁说明）：
  - World.set_sun(n)            设定阳光
  - World.set_spawn_list(waves) 设定每波刷哪些僵尸
  - Scene.adventure = True      关闭生存模式特有的潜伏小队、夜间墓碑僵尸
  - World.set_next_wave_countdown(n)  设定下一波倒计时（冒险模式第一波为 1800 帧）
本文件按原版冒险模式规则（取自 re-plants-vs-zombies 源码 Board::PickZombieWaves）生成刷怪表，
并把模拟器状态转换成真实游戏感知层输出的 GameState，从而可以直接用 src/strategy.py 在模拟器里打关、统计胜率。
"""
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import pvzemu as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from levels import level_info  # noqa: E402
from state import CellState, GameState, SlotState, ZombieThreat  # noqa: E402

FPS = 100  # 模拟器每秒 100 帧（游戏内时间）

# 植物：levels.py 内部名 -> pvzemu.PlantType 名
_PLANT_ALIAS = {
    "peashooter": "pea_shooter", "cherrybomb": "cherry_bomb", "potatomine": "potato_mine",
    "snowpea": "snow_pea", "gravebuster": "grave_buster", "lilypad": "lily_pad", "tanglekelp": "tangle_kelp",
    "splitpea": "split_pea", "flowerpot": "flower_pot", "coffeebean": "coffee_bean",
    "umbrella": "umbrella_leaf", "gatlingpea": "gatling_pea", "twinsunflower": "twin_sunflower",
    "wintermelon": "winter_melon", "goldmagnet": "gold_magnet", "cobcannon": "cob_cannon",
}


def plant_type(name: str):
    return getattr(P.PlantType, _PLANT_ALIAS.get(name, name))


# 僵尸：levels.py 内部名 -> (pvzemu.ZombieType 名, 点数, 权重, 最早出现的波次(1 起))
# 点数/权重/最早波次取自 re-plants-vs-zombies Lawn/Zombie.cpp gZombieDefs
ZOMBIE_DEFS = {
    "normal": ("zombie", 1, 4000, 1),
    "cone": ("conehead", 2, 4000, 1),
    "pole": ("pole_vaulting", 2, 2000, 5),
    "bucket": ("buckethead", 4, 3000, 1),
    "newspaper": ("newspaper", 2, 1000, 1),
    "door": ("screendoor", 4, 3500, 5),
    "football": ("football", 7, 2000, 5),
    "dancer": ("dancing", 5, 1000, 5),
    "ducky": ("ducky_tube", 1, 0, 5),
    "snorkel": ("snorkel", 3, 2000, 10),
    "zomboni": ("zomboni", 7, 2000, 10),
    "dolphin": ("dolphin_rider", 3, 1500, 10),
    "jack": ("jack_in_the_box", 3, 1000, 10),
    "balloon": ("balloon", 2, 2000, 10),
    "digger": ("digger", 4, 1000, 10),
    "pogo": ("pogo", 4, 1000, 10),
    "bungee": ("bungee", 3, 1000, 10),
    "ladder": ("ladder", 4, 1000, 10),
    "catapult": ("catapult", 5, 1500, 10),
    "gargantuar": ("gargantuar", 10, 1500, 15),
}
NUM_WAVES = 20
# 重装僵尸（对应真实游戏 YOLO 的 heavy_zombie 类）：铁桶、铁栅门、橄榄球、冰车、投篮车、巨人
HEAVY = {int(getattr(P.ZombieType, n)) for n in
         ("buckethead", "screendoor", "football", "zomboni", "catapult", "gargantuar", "giga_gargantuar")}  # 二周目早期关卡：20 波（与模拟器的 MAX_WAVES 一致）


def gen_waves(level_no: int, rng: random.Random, replay: bool = True) -> List[List[int]]:
    """按原版规则生成 20 波刷怪表：每波点数 = 波次*2/5+1（二周目）或 波次/3+1（一周目），
    旗帜波（第 10、20 波）额外加最多 8 个普通僵尸 + 旗帜僵尸，点数 ×2.5；在本关允许的僵尸里按权重抽取。"""
    li = level_info((level_no - 1) // 10 + 1, (level_no - 1) % 10 + 1)
    allowed = [z for z in li.zombies if z in ZOMBIE_DEFS and ZOMBIE_DEFS[z][2] > 0]
    waves = []
    for w in range(NUM_WAVES):
        pts = (w * 2 // 5 + 1) if replay else (w // 3 + 1)
        wave: List[int] = []
        flag = (w + 1) % 10 == 0
        if flag:
            wave += [int(P.ZombieType.zombie)] * min(8, pts) + [int(P.ZombieType.flag)]
            pts = int(pts * 2.5)
        cands = [z for z in allowed if ZOMBIE_DEFS[z][3] <= w + 1]
        while pts > 0 and len(wave) < 50:
            ok = [z for z in cands if ZOMBIE_DEFS[z][1] <= pts]
            if not ok:
                break
            z = rng.choices(ok, weights=[ZOMBIE_DEFS[x][2] for x in ok])[0]
            wave.append(int(getattr(P.ZombieType, ZOMBIE_DEFS[z][0])))
            pts -= ZOMBIE_DEFS[z][1]
        waves.append(wave)
    return waves


_SCENE = {"day": "day", "night": "night", "pool": "pool", "fog": "fog", "roof": "roof", "boss": "roof"}


class AdventureSim:
    def __init__(self, level_no: int, deck: List[Tuple[int, int]], seed: Optional[int] = None,
                 start_sun: int = 50):
        self.level_no = level_no
        self.li = level_info((level_no - 1) // 10 + 1, (level_no - 1) % 10 + 1)
        self.deck = deck  # 选卡网格坐标列表，顺序即卡槽顺序
        self.rng = random.Random(seed)
        self.world = P.World(getattr(P.SceneType, _SCENE[self.li.scene]))
        self.world.scene.adventure = True
        names = [__import__("levels").PLANTS[rc][0] for rc in deck]
        self.types = [plant_type(n) for n in names]
        assert self.world.select_plants(self.types, P.PlantType.none), "选卡失败"
        self.world.set_sun(start_sun)
        self.waves = gen_waves(level_no, self.rng)
        self.world.set_spawn_list(self.waves)
        self.world.set_next_wave_countdown(1800)  # 冒险模式第一波 18 秒后到来（原版 ZOMBIE_COUNTDOWN_FIRST_WAVE）
        self.frame = 0

    @property
    def t(self) -> float:
        return self.frame / FPS

    def done(self) -> Optional[str]:
        s = self.world.scene
        if s.is_game_over:
            return "lose"
        if s.spawn.wave >= NUM_WAVES and not any(not z.is_dead for z in s.zombies):
            return "win"
        return None

    def advance(self, frames: int):
        for _ in range(frames):
            self.world.update()
            self.frame += 1
            if self.world.scene.is_game_over:
                return

    def plant(self, slot: int, row: int, col: int) -> bool:
        return self.world.plant(self.types[slot], row, col)

    def game_state(self) -> GameState:
        """把模拟器状态转换成真实游戏感知层输出的 GameState（字段含义一致）"""
        s = self.world.scene
        rows = s.rows
        st = GameState(timestamp=self.t, screen="IN_BATTLE", sun=int(s.sun.sun), rows=rows, cols=9)
        occ = {(p.row, p.col) for p in s.plants if not p.is_dead}
        st.grid = [[CellState(r, c, "water" if s.is_water_grid(r, c) and (r, c) not in occ else "grass",
                              (r, c) in occ) for c in range(9)] for r in range(rows)]
        st.slots = [SlotState(i, c.cold_down == 0, False) for i, c in enumerate(s.cards) if i < len(self.types)]
        lead: Dict[int, Tuple[int, float]] = {}
        for z in s.zombies:
            if z.is_dead or z.is_hypno or z.x > 800:  # 还没进场（x>800）的不计入威胁
                continue
            col = max(0, min(8, int((z.x + 20) // 80)))
            st.zombies.append((z.row, col, int(z.type) in HEAVY))
            prev = lead.get(z.row, (9, 0.0))
            lead[z.row] = (min(prev[0], col), prev[1] + 20.0)
        st.threats = sorted([ZombieThreat(r, c, w) for r, (c, w) in lead.items()],
                            key=lambda t: (t.leftmost_col, -t.intensity))
        return st


def run_strategy(level_no: int, seed: int = 0, decide_every: int = 20, max_frames: int = 100 * 60 * 15,
                 deck=None) -> Tuple[str, float, int]:
    """用 src/strategy.py 的规则策略在模拟器里打一关，返回 (结果, 用时秒, 种植次数)"""
    from strategy import CHOOSER_ROLES, StrategyEngine, deck_for
    strat = StrategyEngine()
    strat.level = level_info((level_no - 1) // 10 + 1, (level_no - 1) % 10 + 1)
    deck = deck or deck_for(strat.level)
    sim = AdventureSim(level_no, deck, seed=seed)
    strat.reset_round()
    strat.speed = 1.0
    strat.set_slot_roles({i: CHOOSER_ROLES.get(rc, "attacker") for i, rc in enumerate(deck)})
    strat.slot_cards = {i: rc for i, rc in enumerate(deck)}
    plants = 0
    while sim.frame < max_frames:
        res = sim.done()
        if res:
            return res, sim.t, plants
        a = strat.decide(sim.game_state())
        if a.kind == "PLANT" and sim.plant(a.slot_idx, a.row, a.col):
            plants += 1
        sim.advance(decide_every)
    return "timeout", sim.t, plants


if __name__ == "__main__":
    import time
    levels = [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 6, 7, 8, 9]
    for lv in levels:
        t0 = time.time()
        res = [run_strategy(lv, seed=s) for s in range(20)]
        wins = sum(r[0] == "win" for r in res)
        print(f"关卡 {level_info((lv - 1) // 10 + 1, (lv - 1) % 10 + 1).name}: 胜率 {wins}/20  "
              f"平均用时 {sum(r[1] for r in res) / len(res):.0f}s(游戏内)  耗时 {time.time() - t0:.1f}s", flush=True)
