#!/usr/bin/env python3
"""
分层策略的观测构造与推理（模拟器训练 sim/hrl_env.py 与真实游戏 src/strategy.py 共用）。

观测只使用真实游戏里也能稳定获得的信息（避免"训练时有、实机没有"导致策略失效）：
  - 阳光数、开战以来的游戏内时间
  - 每类卡（产阳光/进攻/防御/铺垫/急救）：有没有、是否可用、最低价格
  - 每行：僵尸数、最靠左僵尸所在列、重装僵尸数（YOLO 的 heavy 类）、过半场僵尸数、各类植物数量
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from executors import NOOP, Card, available
from state import GameState

ROLES = ["sunflower", "attacker", "defender", "aquatic", "emergency"]
MAX_ROWS = 6
OBS_DIM = 2 + len(ROLES) * 3 + MAX_ROWS * (4 + len(ROLES))
LEVEL_SECONDS = 600.0  # 时间归一化尺度（一关约 6~10 分钟游戏内时间）


def build_obs(st: GameState, elapsed: float, cards: List[Card], roles: Dict[Tuple[int, int], str]) -> np.ndarray:
    v = [min(2.0, (st.sun or 0) / 1000.0), min(2.0, elapsed / LEVEL_SECONDS)]
    for role in ROLES:
        cs = [c for c in cards if c.role == role]
        v += [1.0 if cs else 0.0, 1.0 if any(c.ready for c in cs) else 0.0,
              min(c.cost for c in cs) / 500.0 if cs else 0.0]
    per_row = {r: [0, 9, 0, 0] for r in range(MAX_ROWS)}
    for row, col, heavy in st.zombies:
        if row >= MAX_ROWS:
            continue
        pr = per_row[row]
        pr[0] += 1
        pr[1] = min(pr[1], col)
        pr[2] += 1 if heavy else 0
        pr[3] += 1 if col <= 4 else 0
    for r in range(MAX_ROWS):
        n, lead, heavy, mid = per_row[r]
        v += [min(1.0, n / 10.0), lead / 9.0, min(1.0, heavy / 5.0), min(1.0, mid / 5.0)]
        for role in ROLES:
            v.append(sum(1 for (rr, _), x in roles.items() if rr == r and x == role) / 9.0)
    return np.asarray(v, dtype=np.float32)


def action_mask(avail: Dict[int, Tuple[int, int, int]]) -> np.ndarray:
    m = np.zeros(6, dtype=bool)
    m[NOOP] = True
    for a in avail:
        m[a] = True
    return m


class HRLPolicy:
    """加载训练好的 MaskablePPO 模型，在真实游戏里选择高层动作，再由执行器给出具体摆放"""

    def __init__(self, path: str):
        from sb3_contrib import MaskablePPO
        self.model = MaskablePPO.load(path, device="cpu")
        self.path = path

    def decide(self, st: GameState, elapsed: float, cards: List[Card],
               roles: Dict[Tuple[int, int], str]) -> Tuple[int, Optional[Tuple[int, int, int]]]:
        avail = available(st, cards, roles)
        obs = build_obs(st, elapsed, cards, roles)
        a, _ = self.model.predict(obs, action_masks=action_mask(avail), deterministic=True)
        a = int(a)
        return a, avail.get(a)


def find_model(scene: Optional[str], models_dir: str) -> Optional[str]:
    """按场景找模型：models/hrl_<scene>.zip，找不到时退回 models/hrl_day.zip"""
    for name in ([f"hrl_{scene}.zip"] if scene else []) + ["hrl_day.zip"]:
        p = os.path.join(models_dir, name)
        if os.path.exists(p):
            return p
    return None
