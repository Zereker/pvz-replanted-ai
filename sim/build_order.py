#!/usr/bin/env python3
"""模拟器难度校准：固定的"标准开局"打法（不看僵尸、按顺序能买就种，被吃掉的会补种），
用来判断模拟器生成的关卡难度是否合理——人类玩家二周目轻松过的白天关，这套打法也应该大多能过。"""
import sys
from adventure_env import AdventureSim

ORDER = (
    [("sunflower", r, 0) for r in (2, 1, 3)] + [("peashooter", 2, 2)] +
    [("sunflower", r, 0) for r in (0, 4)] + [("peashooter", r, 2) for r in (1, 3, 0, 4)] +
    [("sunflower", r, 1) for r in range(5)] + [("repeater", r, 3) for r in range(5)] +
    [("wallnut", r, 6) for r in range(5)] + [("repeater", r, 4) for r in range(5)]
)
DECK = [(0, 1), (0, 0), (0, 7), (0, 3), (0, 2)]  # 向日葵 豌豆 双发 坚果 樱桃


def play(level_no, seed):
    sim = AdventureSim(level_no, DECK, seed=seed)
    names = {"sunflower": 0, "peashooter": 1, "repeater": 2, "wallnut": 3, "cherrybomb": 4}
    while sim.frame < 100 * 60 * 15:
        r = sim.done()
        if r:
            return r
        s = sim.world.scene
        occ = {(p.row, p.col) for p in s.plants if not p.is_dead}
        # 有僵尸进场、但该行还没有射手：优先在该行第 2 列补豌豆（标准打法：射手跟着僵尸走）
        shooters = {p.row for p in s.plants if not p.is_dead and int(p.type) in (0, 7)}
        lanes = [z.row for z in s.zombies if not z.is_dead and z.x < 800 and z.row not in shooters]
        if lanes:
            sim.plant(1, lanes[0], 2)
            sim.advance(20)
            continue
        for name, row, col in ORDER:  # 顺序里第一个还空着的位置
            if (row, col) in occ:
                continue
            sim.plant(names[name], row, col)  # 买不起/冷却中会失败，下次再试
            break
        # 急救：僵尸走到第 1 列以内时扔樱桃
        for z in s.zombies:
            if not z.is_dead and z.x < 160 and z.row is not None:
                sim.plant(4, z.row, max(0, int((z.x + 20) // 80)))
                break
        sim.advance(20)
    return "timeout"


if __name__ == "__main__":
    for lv in [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 6, 7, 8, 9]:
        res = [play(lv, s) for s in range(20)]
        print(f"关卡 1-{lv}: 标准开局胜率 {res.count('win')}/20", flush=True)
