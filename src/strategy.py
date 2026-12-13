#!/usr/bin/env python3
"""
V4 纯决策策略层（StrategyEngine）：
结合 AI 开局识别出的 10 卡角色标签（slot_roles）与实时 GameState，
实现按角色精准分列布阵：
  - emergency（炸弹/辣椒/窝瓜）：仅在僵尸逼近左侧前 3 列时投放
  - sunflower（向日葵/阳光菇）：优先种第 0~1 列后排
  - aquatic（睡莲/海蘑菇/海草）：优先种裸露水池（第 0~4 列）
  - attacker（主力输出）：优先在有僵尸威胁的行、第 1~4 列补火力
  - utility（路灯花等）：种在第 4~5 列照亮迷雾
  - defender（坚果/火炬）：种在第 5~6 列前排抗伤/增伤
"""
from dataclasses import dataclass
import os
from typing import Dict
import numpy as np
from state import GameState

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Action:
    kind: str
    slot_idx: int = -1
    row: int = -1
    col: int = -1
    px: int = 0
    py: int = 0
    reason: str = ""


class StrategyEngine:
    def __init__(self):
        self.no_hud_ticks = 0
        self.recent_clicks = []
        self.last_plant_ts = 0.0
        self.last_emergency_ts = 0.0
        self.slot_roles: Dict[int, str] = {}
        self.cell_cooldown: Dict[tuple, float] = {}  # (r, c) -> expire_ts，防止小蘑菇边缘低导致重复种同一格
        self.ppo = None
        ppo_path = os.path.join(BASE_DIR, "models", "pvz_ppo.zip")
        if os.path.exists(ppo_path):
            try:
                from stable_baselines3 import PPO
                self.ppo = PPO.load(ppo_path, device="cpu")
                print(f"🧠 已加载 Sim-to-Real PPO 强化学习策略大脑: {ppo_path}", flush=True)
            except Exception as e:
                print(f"⚠️  PPO 加载失败，使用规则策略: {e}", flush=True)

    def _build_obs(self, state: GameState, by_role: dict) -> np.ndarray:
        """将真实游戏 GameState 翻译为与 PvZSimEnv 1:1 对齐的 113 维状态向量"""
        plant_grid = np.zeros((state.rows, state.cols), dtype=np.float32)
        for row in state.grid:
            for cell in row:
                if cell.terrain == "water":
                    plant_grid[cell.row, cell.col] = 1.0
                elif cell.occupied:
                    plant_grid[cell.row, cell.col] = 0.5
        z_grid = np.zeros((state.rows, state.cols), dtype=np.float32)
        for t in state.threats:
            c = max(0, min(state.cols - 1, t.leftmost_col))
            z_grid[t.row, c] = min(1.0, t.intensity / 60.0)
        sun_norm = np.array([min(2.0, (state.sun or 100) / 500.0)], dtype=np.float32)
        ready = np.array([
            1.0 if by_role["sunflower"] else 0.0,
            1.0 if by_role["attacker"] else 0.0,
            1.0 if by_role["defender"] else 0.0,
            1.0 if by_role["emergency"] else 0.0,
        ], dtype=np.float32)
        return np.concatenate([plant_grid.flatten(), z_grid.flatten(), sun_norm, ready])

    def _cell_available(self, cell, now: float, want_terrain: str) -> bool:
        if cell.terrain != want_terrain or cell.occupied:
            return False
        return now >= self.cell_cooldown.get((cell.row, cell.col), 0.0)

    def _mark_planted(self, r: int, c: int, now: float, cd: float = None):
        self.last_plant_ts = now
        if cd is None:
            # 后排几乎不会被啃(180s)，中排(90s)，前排防御(40s)
            cd = 180.0 if c <= 1 else (90.0 if c <= 4 else 40.0)
        self.cell_cooldown[(r, c)] = now + cd

    def set_slot_roles(self, roles: Dict[int, str]):
        self.slot_roles = dict(roles)

    def _is_recent(self, px: int, py: int, now: float) -> bool:
        self.recent_clicks = [(t, x, y) for (t, x, y) in self.recent_clicks if now - t < 3.0]
        for _, x, y in self.recent_clicks:
            if abs(x - px) < 40 and abs(y - py) < 40:
                return True
        return False

    def _role_of(self, slot_idx: int, is_aquatic_fallback: bool) -> str:
        if slot_idx in self.slot_roles:
            return self.slot_roles[slot_idx]
        return "aquatic" if is_aquatic_fallback else "attacker"

    def decide(self, state: GameState) -> Action:
        if state.screen == "MAIN_MENU":
            self.no_hud_ticks = 0
            return Action("CLICK_MAIN_START", reason="主菜单点击开始冒险")

        if state.screen == "LEVEL_SELECT":
            self.no_hud_ticks = 0
            return Action("CLICK_LEVEL_START", reason="选关卡页点击开始游戏")

        if state.screen == "GAME_OVER":
            self.no_hud_ticks = 0
            return Action("CLICK_TRY_AGAIN", reason="检测到游戏结束弹窗，复盘并再次尝试")

        if state.screen == "PAUSE_MENU":
            self.no_hud_ticks = 0
            return Action("CLICK_RESUME", reason="暂停菜单恢复战斗")

        if state.screen == "PLANT_SELECT":
            self.no_hud_ticks = 0
            return Action("AUTO_SELECT_CARDS", reason="选卡页补选核心卡并开战")

        if state.screen != "IN_BATTLE":
            self.no_hud_ticks += 1
            if self.no_hud_ticks >= 10:
                self.no_hud_ticks = 0
                return Action("CLICK_CONTINUE", reason="非战斗结算/重试/对话界面点击继续")
            return Action("NOOP", reason="等待过渡画面")

        self.no_hud_ticks = 0

        # 1. 优先保证种植物（每 1.2s 有就绪卡就按角色精准布阵，不被掉落物误检饿死）
        ready_slots = [s for s in state.slots if s.ready]
        if ready_slots and state.grid and (state.timestamp - self.last_plant_ts >= 1.2):
            threat_rows = [t.row for t in state.threats]
            row_order = threat_rows + [r for r in range(state.rows) if r not in threat_rows]

            by_role = {"emergency": [], "sunflower": [], "aquatic": [], "attacker": [], "utility": [], "defender": []}
            for s in ready_slots:
                rname = self._role_of(s.index, s.is_aquatic)
                by_role.setdefault(rname, []).append(s)

            # 0. Sim-to-Real：若已加载 5 维宏动作 PPO 强化学习大脑，优先由 PPO 决策战略动作
            if self.ppo is not None:
                obs = self._build_obs(state, by_role)
                ppo_act, _ = self.ppo.predict(obs, deterministic=True)
                ppo_act = int(ppo_act)
                if 1 <= ppo_act <= 4:
                    role_map = [
                        ("sunflower", [0, 1], list(reversed(row_order)), "PPO大脑:补产阳光"),
                        ("attacker", [2, 3, 1, 4], row_order, "PPO大脑:最危险行补火力"),
                        ("defender", [5, 6, 4], row_order, "PPO大脑:最危险行补防线"),
                        ("emergency", [1, 2, 3], row_order, "PPO大脑:危急爆发救急"),
                    ]
                    rname, cols, r_list, reason = role_map[ppo_act - 1]
                    if by_role[rname]:
                        for r in r_list:
                            for c in cols:
                                if self._cell_available(state.grid[r][c], state.timestamp, "grass"):
                                    self._mark_planted(r, c, state.timestamp)
                                    return Action("PLANT", slot_idx=by_role[rname][0].index, row=r, col=c, reason=reason)

            # 1a. 危急救急：僵尸逼近左侧 3 列内，放樱桃炸弹/辣椒/窝瓜
            if by_role["emergency"] and state.threats and state.threats[0].leftmost_col <= 3:
                if state.timestamp - self.last_emergency_ts >= 5.0:
                    t = state.threats[0]
                    c = max(1, min(t.leftmost_col, 5))
                    if state.grid[t.row][c].terrain != "water":
                        self.last_plant_ts = state.timestamp
                        self.last_emergency_ts = state.timestamp
                        return Action("PLANT", slot_idx=by_role["emergency"][0].index, row=t.row, col=c, reason="危急爆发救急")

            # 1b. 经济优先：向日葵/阳光菇种第 0~1 列后排
            if by_role["sunflower"]:
                for c in [0, 1]:
                    for r in range(state.rows):
                        cell = state.grid[r][c]
                        if self._cell_available(cell, state.timestamp, "grass"):
                            self._mark_planted(r, c, state.timestamp)
                            return Action("PLANT", slot_idx=by_role["sunflower"][0].index, row=r, col=c, reason="后排补产阳光")

            # 1c. 水生植物：优先铺裸露水池（第 0~4 列）
            if by_role["aquatic"]:
                for c in [0, 1, 2, 3, 4]:
                    for r in row_order:
                        cell = state.grid[r][c]
                        if self._cell_available(cell, state.timestamp, "water"):
                            self._mark_planted(r, c, state.timestamp, cd=8.0)
                            return Action("PLANT", slot_idx=by_role["aquatic"][0].index, row=r, col=c, reason="水生植物铺水池")

            # 1d. 主力输出：按列优先（先把 6 行每行都铺上火力防漏怪，再往右扩展）
            if by_role["attacker"]:
                for c in [2, 3, 1, 4]:
                    for r in row_order:
                        cell = state.grid[r][c]
                        if self._cell_available(cell, state.timestamp, "grass"):
                            self._mark_planted(r, c, state.timestamp)
                            return Action("PLANT", slot_idx=by_role["attacker"][0].index, row=r, col=c, reason="均衡补全行火力")

            # 1e. 路灯花等功能植物：种在第 4~5 列照亮迷雾
            if by_role["utility"]:
                for c in [4, 5]:
                    for r in [1, 4, 2, 3]:
                        if r < state.rows:
                            cell = state.grid[r][c]
                            if self._cell_available(cell, state.timestamp, "grass"):
                                self._mark_planted(r, c, state.timestamp)
                                return Action("PLANT", slot_idx=by_role["utility"][0].index, row=r, col=c, reason="功能植物(照亮/辅助)")

            # 1f. 前排防御：坚果/火炬树桩种在第 5~6 列
            if by_role["defender"]:
                for r in row_order:
                    for c in [5, 6]:
                        cell = state.grid[r][c]
                        if self._cell_available(cell, state.timestamp, "grass"):
                            self._mark_planted(r, c, state.timestamp)
                            return Action("PLANT", slot_idx=by_role["defender"][0].index, row=r, col=c, reason="前排补防线")

        # 2. 其余时间全速收集掉落物（优先阳光，其次礼盒/金币）
        for d in state.drops:
            if not self._is_recent(d.px, d.py, state.timestamp):
                self.recent_clicks.append((state.timestamp, d.px, d.py))
                return Action("COLLECT_DROP", px=d.px, py=d.py, reason=f"收集掉落物:{d.kind}")

        return Action("NOOP", reason="当前无合适空位或掉落物")
