#!/usr/bin/env python3
"""
分层强化学习环境（参考 EA SEED 论文 arXiv 2406.07980 的 HRL 设计）：
  - 高层动作 6 个：等待 / 产阳光 / 进攻 / 防御 / 铺垫 / 急救（src/executors.py 负责具体种在哪）
  - 动作屏蔽：执行器当前没有可行摆放（没卡、冷却中、阳光不够、没位置）的动作不可选
  - 奖励（论文原文）：每消灭 1 个僵尸 +1.2；每有 1 个僵尸向左推进一格 -1/200；胜 +1，负 -5
  - 每 1~3 秒（游戏内时间，随机）做一次决策，与实机测得的决策间隔一致
"""
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pvzemu as P  # noqa: E402
from adventure_env import AdventureSim, _PLANT_ALIAS  # noqa: E402
from executors import NOOP, PLANT_ROLE, Card, available, heuristic_choice  # noqa: E402
from hrl_policy import OBS_DIM, build_obs  # noqa: E402
from levels import PLANTS, level_info  # noqa: E402
from state import GameState  # noqa: E402


# pvzemu.PlantType 整数值 -> 我们的植物名
_ALIAS_REV = {v: k for k, v in _PLANT_ALIAS.items()}
EMU_TO_NAME = {int(getattr(P.PlantType, n)): _ALIAS_REV.get(n, n)
               for n in P.PlantType.__members__ if n != "none"}


def deck_for_level(level_no: int) -> List[Tuple[int, int]]:
    from strategy import deck_for
    return deck_for(level_info((level_no - 1) // 10 + 1, (level_no - 1) % 10 + 1))


class PvZHRLEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, levels: List[int], decide_frames=(100, 300), seed: Optional[int] = None,
                 max_seconds: int = 900):
        super().__init__()
        self.levels = levels
        self.decide_frames = decide_frames
        self.max_frames = max_seconds * 100
        self.rng = random.Random(seed)
        self.observation_space = spaces.Box(0.0, 2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(6)
        self.sim: Optional[AdventureSim] = None
        self._avail: Dict[int, Tuple[int, int, int]] = {}

    # ---------- 状态 ----------
    def _roles(self) -> Dict[Tuple[int, int], str]:
        """每格上植物的角色（睡莲上种了别的植物时，以上层植物为准）"""
        roles: Dict[Tuple[int, int], str] = {}
        for p in self.sim.world.scene.plants:
            if p.is_dead:
                continue
            role = PLANT_ROLE.get(EMU_TO_NAME.get(int(p.type), ""), "other")
            if (p.row, p.col) in roles and role == "aquatic":
                continue
            roles[(p.row, p.col)] = role
        return roles

    def _cards(self, sun: int) -> List[Card]:
        out = []
        for i, c in enumerate(self.sim.world.scene.cards):
            if i >= len(self.deck):
                break
            name, cost, _ = PLANTS[self.deck[i]]
            out.append(Card(i, name, PLANT_ROLE.get(name, "other"), cost, c.cold_down == 0 and sun >= cost))
        return out

    def _refresh(self):
        self.st: GameState = self.sim.game_state()
        self.roles = self._roles()
        self.cards = self._cards(self.st.sun)
        self._avail = available(self.st, self.cards, self.roles)

    def _obs(self) -> np.ndarray:
        return build_obs(self.st, self.sim.t, self.cards, self.roles)

    def action_masks(self) -> np.ndarray:
        m = np.zeros(6, dtype=bool)
        m[NOOP] = True
        for a in self._avail:
            m[a] = True
        return m

    # ---------- 交互 ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        level = (options or {}).get("level") or self.rng.choice(self.levels)
        self.level = level
        self.deck = deck_for_level(level)
        self.sim = AdventureSim(level, self.deck, seed=self.rng.randrange(1 << 30))
        self._alive = 0
        self._spawned_waves = 0
        self._lead = {}
        self.kills = 0
        self._refresh()
        return self._obs(), {}

    def _count_alive(self) -> int:
        return sum(1 for z in self.sim.world.scene.zombies if not z.is_dead and not z.is_hypno)

    def step(self, action: int):
        action = int(action)
        if action != NOOP and action in self._avail:
            slot, r, c = self._avail[action]
            self.sim.plant(slot, r, c)
        # 推进 decide_frames 帧。实机每轮决策约 0.8 秒（p90 1.2 秒）现实时间，2.5 倍速下即游戏内 2~3 秒、
        # 1.5 倍速下约 1.2 秒；按区间随机抽取，让策略适应真实的决策间隔及其抖动
        df = self.decide_frames
        n = self.rng.randint(df[0], df[1]) if isinstance(df, (tuple, list)) else int(df)
        self.sim.advance(n)
        # 击杀数 = 上一步存活 + 本步新刷出 - 当前存活（伴舞、小鬼等额外刷出的僵尸会造成少量误差）
        s = self.sim.world.scene
        new = 0
        while self._spawned_waves < s.spawn.wave:
            new += len(self.sim.waves[self._spawned_waves])
            self._spawned_waves += 1
        alive = self._count_alive()
        killed = max(0, self._alive + new - alive)
        self._alive = alive
        self.kills += killed
        # 推进惩罚：每行最靠左僵尸向左推进的格数
        lead = {}
        for z in s.zombies:
            if z.is_dead or z.is_hypno or z.x > 800:
                continue
            col = max(0, min(8, int((z.x + 20) // 80)))
            lead[z.row] = min(lead.get(z.row, 9), col)
        advanced = sum(max(0, self._lead.get(r, 9) - c) for r, c in lead.items() if r in self._lead)
        self._lead = lead
        reward = 1.2 * killed - advanced / 200.0
        result = self.sim.done()
        terminated = result is not None
        truncated = not terminated and self.sim.frame >= self.max_frames
        if result == "win":
            reward += 1.0
        elif result == "lose":
            reward -= 5.0
        self._refresh()
        info = {"result": result or ("timeout" if truncated else None), "kills": self.kills,
                "seconds": self.sim.t, "level": self.level}
        return self._obs(), float(reward), terminated, truncated, info


def run_heuristic(level: int, seed: int, decide_frames=(100, 300)) -> str:
    """论文中的 HAI 基线：手写优先级（executors.heuristic_choice）"""
    env = PvZHRLEnv([level], seed=seed, decide_frames=decide_frames)
    env.reset(seed=seed)
    while True:
        a = heuristic_choice(env.st, env._avail, env.roles)
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            return info["result"]


if __name__ == "__main__":
    levels = [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 6, 7, 8, 9]
    for lv in levels:
        res = [run_heuristic(lv, s) for s in range(20)]
        print(f"1-{lv}: 手写优先级(HAI) 胜率 {res.count('win')}/20", flush=True)
