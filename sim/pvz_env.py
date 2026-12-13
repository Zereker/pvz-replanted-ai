#!/usr/bin/env python3
"""
Sim-to-Real 高速无头 PvZ 仿真环境（Gymnasium 标准接口）
状态空间与 V3 真实感知层 1:1 对齐，支持每秒数千步极速训练 PPO 策略大脑。

统一观测向量（Observation, float32, 长度 = 6*9*2 + 5 = 113）：
  - [0..53]:   6x9 网格植物状态 (0=空, 0.25=向日葵, 0.5=输出, 0.75=坚果, 1.0=水池)
  - [54..107]: 6x9 网格僵尸密度 (0.0 ~ 1.0, 按每格僵尸血量归一化)
  - [108]:     当前阳光 / 500.0 (clip 0..2)
  - [109..112]:4 类核心角色卡槽是否就绪 (sunflower, attacker, defender, emergency)

离散动作空间（Discrete(1 + 4 * 6) = 25）：
  - 0: NOOP（攒阳光等待）
  - 1..6:   在行 0..5 种向日葵（自动选最靠左空闲后排列 0..1）
  - 7..12:  在行 0..5 种主力输出（自动选最靠左空闲中排列 1..4）
  - 13..18: 在行 0..5 种前排坚果（自动选最靠左空闲前排列 5..6）
  - 19..24: 在行 0..5 放救急炸弹（自动放在该行最靠左僵尸位置，清除附近僵尸）
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class PvZSimEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, rows: int = 6, cols: int = 9, max_steps: int = 360):
        super().__init__()
        self.rows = rows
        self.cols = cols
        self.max_steps = max_steps

        self.observation_space = spaces.Box(
            low=0.0, high=2.0, shape=(rows * cols * 2 + 5,), dtype=np.float32
        )
        # 5 个高阶战略宏动作：0=攒阳光, 1=补向日葵, 2=最危险行补输出, 3=最危险行补坚果, 4=最危险行放炸弹
        self.action_space = spaces.Discrete(5)
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.sun = 50.0
        # 植物类型: 0=空, 1=向日葵, 2=输出, 3=坚果
        self.plants = np.zeros((self.rows, self.cols), dtype=np.int32)
        self.plant_hp = np.zeros((self.rows, self.cols), dtype=np.float32)
        # 僵尸列表: [row, col_float, hp, speed]
        self.zombies = []
        # 4 类卡槽冷却（步数）
        self.cd = np.zeros(4, dtype=np.int32)
        self.costs = [50.0, 100.0, 50.0, 150.0]
        self.cd_max = [6, 5, 16, 28]
        self.kills = 0
        self.won = False
        return self._get_obs(), {}

    def _ready_flags(self):
        return [1.0 if (self.sun >= self.costs[i] and self.cd[i] <= 0) else 0.0 for i in range(4)]

    def _get_obs(self):
        plant_norm = (self.plants.astype(np.float32) * 0.25).flatten()
        z_grid = np.zeros((self.rows, self.cols), dtype=np.float32)
        for r, cf, hp, _ in self.zombies:
            c = max(0, min(self.cols - 1, int(cf)))
            z_grid[r, c] = min(1.0, z_grid[r, c] + hp / 200.0)
        sun_norm = np.array([min(2.0, self.sun / 500.0)], dtype=np.float32)
        ready = np.array(self._ready_flags(), dtype=np.float32)
        return np.concatenate([plant_norm, z_grid.flatten(), sun_norm, ready])

    def _find_free_col(self, r: int, cols):
        for c in cols:
            if self.plants[r, c] == 0:
                return c
        return -1

    def step(self, action: int):
        self.step_count += 1
        reward = 0.0  # 取消白嫖存活分，防止策略摆烂躺平

        # 1. 执行 5 维高阶战略宏动作
        if action > 0:
            role = action - 1  # 0:sun, 1:atk, 2:def, 3:emerg
            # 按僵尸最靠左排序选最危险行
            row_threat = {}
            for z in self.zombies:
                row_threat[z[0]] = min(row_threat.get(z[0], 99.0), z[1])
            row_order = sorted(range(self.rows), key=lambda r: row_threat.get(r, 99.0))

            if self.sun >= self.costs[role] and self.cd[role] <= 0:
                if role == 0:
                    placed = False
                    for r in reversed(row_order):  # 向日葵优先种安全行
                        c = self._find_free_col(r, [0, 1])
                        if c != -1:
                            self.plants[r, c] = 1
                            self.plant_hp[r, c] = 60.0
                            self.sun -= self.costs[0]
                            self.cd[0] = self.cd_max[0]
                            reward += 2.5 if int(np.sum(self.plants == 1)) <= 6 else 0.3
                            placed = True
                            break
                    if not placed:
                        reward -= 0.2
                elif role == 1:
                    placed = False
                    for r in row_order:  # 输出优先种最危险行
                        c = self._find_free_col(r, [2, 3, 1, 4])
                        if c != -1:
                            self.plants[r, c] = 2
                            self.plant_hp[r, c] = 60.0
                            self.sun -= self.costs[1]
                            self.cd[1] = self.cd_max[1]
                            reward += 4.0 if r in row_threat else 0.8
                            placed = True
                            break
                    if not placed:
                        reward -= 0.2
                elif role == 2:
                    placed = False
                    for r in row_order:
                        c = self._find_free_col(r, [5, 6, 4])
                        if c != -1:
                            self.plants[r, c] = 3
                            self.plant_hp[r, c] = 400.0
                            self.sun -= self.costs[2]
                            self.cd[2] = self.cd_max[2]
                            reward += 1.5 if r in row_threat else 0.2
                            placed = True
                            break
                    if not placed:
                        reward -= 0.2
                elif role == 3:
                    if row_threat:
                        r = row_order[0]
                        target_c = row_threat[r]
                        before = len(self.zombies)
                        self.zombies = [
                            z for z in self.zombies
                            if not (abs(z[0] - r) <= 1 and abs(z[1] - target_c) <= 1.5)
                        ]
                        killed = before - len(self.zombies)
                        self.kills += killed
                        self.sun -= self.costs[3]
                        self.cd[3] = self.cd_max[3]
                        reward += killed * 5.0
                    else:
                        reward -= 1.0
            else:
                reward -= 0.05

        # 2. 冷却推进与产阳光
        self.cd = np.maximum(0, self.cd - 1)
        if self.step_count % 12 == 0:
            self.sun += 25.0  # 天降阳光
        sunflowers = int(np.sum(self.plants == 1))
        if self.step_count % 10 == 0 and sunflowers > 0:
            self.sun += sunflowers * 25.0

        # 3. 刷僵尸（随波次逐渐变强）
        spawn_prob = 0.04 if self.step_count < 60 else (0.10 if self.step_count < 180 else 0.18)
        if self.step_count >= 20 and self.np_random.random() < spawn_prob:
            zr = int(self.np_random.integers(0, self.rows))
            is_heavy = self.step_count > 120 and self.np_random.random() < 0.30
            hp = 240.0 if is_heavy else 100.0
            spd = 0.14 if is_heavy else 0.18
            self.zombies.append([zr, float(self.cols - 1) + 0.4, hp, spd])

        # 4. 植物攻击（每行每个输出植物攻击该行最靠左的僵尸）
        for r in range(self.rows):
            attackers = int(np.sum(self.plants[r] == 2))
            if attackers > 0:
                row_idx = [i for i, z in enumerate(self.zombies) if z[0] == r]
                if row_idx:
                    front_i = min(row_idx, key=lambda idx: self.zombies[idx][1])
                    self.zombies[front_i][2] -= attackers * 14.0

        # 清理死亡僵尸
        alive = []
        for z in self.zombies:
            if z[2] <= 0:
                self.kills += 1
                reward += 3.0
            else:
                alive.append(z)
        self.zombies = alive

        # 5. 僵尸移动与啃食
        terminated = False
        for z in self.zombies:
            r, cf, hp, spd = z
            c = max(0, min(self.cols - 1, int(cf)))
            if self.plants[r, c] > 0:
                self.plant_hp[r, c] -= 18.0
                if self.plant_hp[r, c] <= 0:
                    self.plants[r, c] = 0
                    self.plant_hp[r, c] = 0.0
                    reward -= 1.5
            else:
                z[1] -= spd
                if z[1] < 0.0:
                    terminated = True
                    reward -= 100.0
                    break

        truncated = False
        if not terminated and self.step_count >= self.max_steps:
            truncated = True
            self.won = True
            reward += 100.0

        return self._get_obs(), float(reward), terminated, truncated, {"kills": self.kills, "won": self.won}
