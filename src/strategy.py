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
from typing import Dict, Optional
import numpy as np
from executors import ACTION_NAMES, PLANT_ROLE, Card
from hrl_policy import HRLPolicy, find_model
from levels import PLANTS
from state import GameState

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# 选卡界面 6x8 网格（行, 列）-> 角色。选卡顺序即卡槽顺序，据此可直接推出每个卡槽的角色，无需 AI 认卡
CHOOSER_ROLES = {
    (0, 0): "attacker", (0, 1): "sunflower", (0, 2): "emergency", (0, 3): "defender",
    (0, 4): "emergency", (0, 5): "attacker", (0, 6): "attacker", (0, 7): "attacker",
    (1, 0): "attacker", (1, 1): "sunflower", (1, 2): "attacker", (1, 3): "utility",
    (1, 4): "utility", (1, 5): "attacker", (1, 6): "emergency", (1, 7): "emergency",
    (2, 0): "aquatic", (2, 1): "emergency", (2, 2): "attacker", (2, 3): "aquatic",
    (2, 4): "emergency", (2, 5): "defender", (2, 6): "defender", (2, 7): "defender",
    (3, 0): "aquatic", (3, 1): "utility", (3, 2): "attacker", (3, 3): "utility",
    (3, 4): "attacker", (3, 5): "attacker", (3, 6): "defender", (3, 7): "utility",
    (4, 0): "attacker", (4, 1): "utility", (4, 2): "attacker", (4, 3): "utility",
    (4, 4): "garlic", (4, 5): "defender", (4, 6): "utility", (4, 7): "attacker",
}

# 默认阵容（白天）：向日葵、豌豆、双发、寒冰、坚果、高坚果、樱桃、窝瓜、辣椒、三线。
# 带一张 100 阳光的豌豆射手，保证开局能尽快有输出。
DEFAULT_PICKS = [(0, 1), (0, 0), (0, 7), (0, 5), (0, 3), (2, 7), (0, 2), (2, 1), (2, 4), (2, 2)]
# 泳池/浓雾：把三线换成睡莲（水路要先铺睡莲才能种别的）
POOL_PICKS = [(0, 1), (0, 0), (0, 7), (0, 5), (0, 3), (2, 7), (0, 2), (2, 1), (2, 4), (2, 0)]


def deck_for(level) -> list:
    """按关卡选卡（level 为 levels.LevelInfo 或 None）。黑夜/屋顶的专用阵容待实测后补充。"""
    if level is not None and level.scene in ("pool", "fog"):
        return POOL_PICKS
    return DEFAULT_PICKS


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
        self.roles_pending = False  # Gemini 认卡结果未返回前不种植，避免把樱桃炸弹当输出植物乱种
        self.speed = 1.0            # 游戏倍速：下面所有"游戏内时间"间隔按现实时间 = 游戏时间 / 倍速 换算
        self.level = None           # 当前关卡 LevelInfo（levels.py），未识别时为 None
        self.planted: Dict[tuple, str] = {}  # 本局自己种下的植物：(r, c) -> 角色
        self.slot_cards: Dict[int, tuple] = {}  # 卡槽 -> 选卡网格坐标（即是什么植物），由卡牌图库识别得到
        self.slot_last_plant: Dict[int, float] = {}  # 卡槽上次确认种植成功的时间（用于冷却）
        self.pending = None  # 待确认的种植：(slot, r, c, 种植前阳光, 时间)
        self.battle_start = 0.0  # 本局开战的现实时间
        # 分层策略模型（sim/train_hrl.py 在模拟器里训练）：设 PVZ_STRATEGY=rules 可强制用旧规则
        self.hrl: Optional[HRLPolicy] = None
        self._hrl_scene = None
        self.cell_cooldown: Dict[tuple, float] = {}  # (r, c) -> expire_ts，防止小蘑菇边缘低导致重复种同一格
        self.ppo = None
        ppo_path = os.path.join(BASE_DIR, "models", "pvz_ppo.zip")
        # PPO 默认关闭：仿真观测与真实感知尚未对齐（植物编码/僵尸密度/时间步），设 PVZ_USE_PPO=1 手动开启
        if os.environ.get("PVZ_USE_PPO") != "1":
            print("🧠 PPO 策略未启用（设置环境变量 PVZ_USE_PPO=1 开启），使用规则策略", flush=True)
        elif os.path.exists(ppo_path):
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
        if state.rows < 6:  # PPO 在 6x9 仿真里训练，5 行关卡补一行空草地
            pad = np.zeros((6 - state.rows, state.cols), dtype=np.float32)
            plant_grid = np.vstack([plant_grid, pad])
            z_grid = np.vstack([z_grid, pad])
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
        cd /= self.speed
        self.cell_cooldown[(r, c)] = now + cd

    def reset_round(self):
        """新的一局开始：清空本局的种植记录与各种冷却"""
        self.planted.clear()
        self.cell_cooldown.clear()
        self.slot_last_plant.clear()
        self.pending = None
        self.battle_start = None  # 以本局第一帧战斗画面的时间戳为起点（真实游戏是现实时间，模拟器是游戏内时间）
        self.recent_clicks = []
        self.last_plant_ts = 0.0
        self.last_emergency_ts = 0.0

    def _ensure_hrl(self):
        """按当前场景加载对应的分层策略模型（只在场景变化时重新加载）"""
        if os.environ.get("PVZ_STRATEGY") == "rules":
            return
        scene = self.level.scene if self.level is not None else None
        if self.hrl is not None and self._hrl_scene == scene:
            return
        path = find_model(scene, os.path.join(BASE_DIR, "models"))
        if path and (self.hrl is None or self.hrl.path != path):
            self.hrl = HRLPolicy(path)
            if os.environ.get("PVZ_QUIET") != "1":
                print(f"🧠 已加载分层策略模型: {path}", flush=True)
        self._hrl_scene = scene

    def _hrl_decide(self, state: GameState) -> Optional[Action]:
        """用模拟器训练的分层策略选高层动作，执行器给出摆放；模型选"等待"或无可行摆放时返回 None"""
        cards = []
        for s in state.slots:
            card = self._card(s.index)
            if card is None:
                continue
            name, cost, _ = card
            cards.append(Card(s.index, name, PLANT_ROLE.get(name, "other"), cost,
                              self._slot_ready(s, state.sun, state.timestamp)))
        elapsed = (state.timestamp - (self.battle_start or state.timestamp)) * self.speed
        # 封禁中的格子（刚种失败）以 "blocked" 角色传给执行器：执行器视为占用、但不计入任何角色的数量
        roles = dict(self.planted)
        for rc, until in self.cell_cooldown.items():
            if until > state.timestamp and rc not in roles:
                roles[rc] = "blocked"
        a, placement = self.hrl.decide(state, elapsed, cards, roles)
        if placement is None:
            return None
        slot, r, c = placement
        self.last_plant_ts = state.timestamp
        self._mark_planted(r, c, state.timestamp)
        return Action("PLANT", slot_idx=slot, row=r, col=c, reason=f"分层策略:{ACTION_NAMES[a]}")

    def _pick(self, slots, cheapest: bool = False):
        """从可用卡中挑一张：cheapest=True 挑最便宜的（急需时），否则挑最贵（通常最强）的"""
        def cost(s):
            c = self._card(s.index)
            return c[1] if c else 0
        return min(slots, key=cost) if cheapest else max(slots, key=cost)

    def _count(self, role: str) -> int:
        return sum(1 for v in self.planted.values() if v == role)

    def _card(self, slot: int):
        rc = self.slot_cards.get(slot)
        return PLANTS.get(rc) if rc is not None else None  # (名字, 阳光, 冷却秒)

    def _slot_ready(self, s, sun, now: float) -> bool:
        """卡片可用 = 卡面无冷却遮罩 且 阳光够 且 距上次成功种下已过冷却时间（按倍速换算）。
        Replanted 里阳光不足时卡片几乎不变暗，所以不能只看亮度。"""
        if not s.ready:
            return False
        card = self._card(s.index)
        if card is None or sun is None:
            return True  # 不认识的卡或读不到阳光：退回只看亮度
        _, cost, cd = card
        if sun < cost:
            return False
        last = self.slot_last_plant.get(s.index)
        return last is None or now - last >= cd / self.speed

    def _verify_pending(self, state: GameState):
        """确认上一次种植：阳光按价格减少 => 成功，记下冷却；超时没减少 => 失败，撤销该格记录"""
        if self.pending is None:
            return
        slot, r, c, sun_before, ts = self.pending
        card = self._card(slot)
        if card is None or sun_before is None:
            self.slot_last_plant[slot] = ts
            self.pending = None
            return
        # 成功的两个信号（满足其一）：卡片进入冷却变暗；或阳光按价格减少。
        # 每帧都在捡阳光，阳光会同时增减，只看阳光会把成功误判成失败，所以以卡片冷却为主
        slot_state = next((x for x in state.slots if x.index == slot), None)
        cooling = slot_state is not None and not slot_state.ready and state.timestamp > ts
        if cooling or (state.sun is not None and sun_before - state.sun >= card[1] - 30):
            self.slot_last_plant[slot] = ts
            self.pending = None
        elif state.timestamp - ts > 2.5 / self.speed:
            # 种植失败（格子其实被占、或点击没生效）：撤销记录，并把该格封禁约 15 秒（游戏内），避免反复种同一格
            self.planted.pop((r, c), None)
            self.cell_cooldown[(r, c)] = state.timestamp + 15.0 / self.speed
            self.pending = None

    def _forget_lost_plants(self, state: GameState):
        """普通僵尸无法越过植物：某行最靠左的僵尸已经在某株植物左边，说明这株植物已经被吃掉（或压扁），
        从种植记录里删掉，之后会补种。（撑杆/跳跳僵尸会越过植物，可能误删，代价只是多补种一次）"""
        lead = {}
        for t in state.threats:
            lead[t.row] = min(lead.get(t.row, 9), t.leftmost_col)
        for (r, c) in list(self.planted):
            # 正在啃植物的僵尸，YOLO 框中心常落在植物左侧一格，所以要越过至少一整格才算植物没了
            if lead.get(r, 9) < c:
                self.planted.pop((r, c), None)
                self.cell_cooldown.pop((r, c), None)

    def decide(self, state: GameState) -> Action:
        if state.screen == "IN_BATTLE":
            if self.battle_start is None:
                self.battle_start = state.timestamp
            self._verify_pending(state)
            self._forget_lost_plants(state)
        action = self._decide(state)
        if action.kind == "PLANT":
            role = self.slot_roles.get(action.slot_idx, "?")
            card = self._card(action.slot_idx)
            # 一次性植物（樱桃/窝瓜/辣椒）用完即消失，不记入种植记录；土豆雷会留在场上，照常记录
            if role != "emergency" or (card and card[0] == "potatomine"):
                self.planted[(action.row, action.col)] = role
            self.pending = (action.slot_idx, action.row, action.col, state.sun, state.timestamp)
        return action

    def set_slot_roles(self, roles: Dict[int, str]):
        self.slot_roles = dict(roles)

    def _is_recent(self, px: int, py: int, now: float) -> bool:
        self.recent_clicks = [(t, x, y) for (t, x, y) in self.recent_clicks if now - t < 3.0 / self.speed]
        for _, x, y in self.recent_clicks:
            if abs(x - px) < 40 and abs(y - py) < 40:
                return True
        return False

    def _role_of(self, slot_idx: int, is_aquatic_fallback: bool):
        """卡槽角色；未识别的卡槽返回 None（不猜，避免把樱桃炸弹、向日葵当输出植物乱种）"""
        return self.slot_roles.get(slot_idx)

    def _decide(self, state: GameState) -> Action:
        if state.screen == "MAIN_MENU":
            self.no_hud_ticks = 0
            return Action("CLICK_MAIN_START", reason="主菜单点击开始冒险")

        if state.screen == "LEVEL_SELECT":
            self.no_hud_ticks = 0
            return Action("CLICK_LEVEL_START", reason="选关卡页点击开始游戏")

        if state.screen == "GAME_OVER":
            self.no_hud_ticks = 0
            return Action("CLICK_TRY_AGAIN", reason="检测到游戏结束弹窗，复盘并再次尝试")

        if state.screen == "CONTINUE_DIALOG":
            self.no_hud_ticks = 0
            return Action("CLICK_CONTINUE_GAME", reason="继续上次未完成的对局")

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

        # 0. 通关奖励出现 = 本关获胜，点击领取（结束本关）
        if state.award is not None:
            return Action("COLLECT_AWARD", px=state.award[0], py=state.award[1], reason="通关！领取奖励")

        # 0.5 有训练好的分层策略模型时，由模型决策（参考 EA SEED 论文的 HRL 方案）
        self._ensure_hrl()
        if self.hrl is not None and state.grid and self.pending is None \
                and state.timestamp - self.last_plant_ts >= 0.3 / self.speed:
            act = self._hrl_decide(state)
            if act is not None:
                return act
        if self.hrl is not None:
            return self._collect(state)

        # 1. 优先保证种植物（每 1.2s 有就绪卡就按角色精准布阵，不被掉落物误检饿死）
        ready_slots = [s for s in state.slots if self._slot_ready(s, state.sun, state.timestamp)]
        if (ready_slots and state.grid and not self.roles_pending and self.pending is None
                and state.timestamp - self.last_plant_ts >= 1.2 / self.speed):
            threat_rows = [t.row for t in state.threats]
            row_order = threat_rows + [r for r in range(state.rows) if r not in threat_rows]

            by_role = {"emergency": [], "sunflower": [], "aquatic": [], "attacker": [], "utility": [], "defender": []}
            for s in ready_slots:
                rname = self._role_of(s.index, s.is_aquatic)
                if rname is not None:
                    by_role.setdefault(rname, []).append(s)

            # 0. Sim-to-Real：若已加载 5 维宏动作 PPO 强化学习大脑，优先由 PPO 决策战略动作
            ppo_act = -1
            if self.ppo is not None:
                obs = self._build_obs(state, by_role)
                ppo_act, _ = self.ppo.predict(obs, deterministic=True)
                ppo_act = int(ppo_act)
                if ppo_act == 4:
                    # 救急炸弹要投在僵尸所在位置，交给下面 1a 的规则处理
                    pass
                elif 1 <= ppo_act <= 3:
                    role_map = [
                        ("sunflower", [0, 1], list(reversed(row_order)), "PPO大脑:补产阳光"),
                        ("attacker", [2, 3, 1, 4], row_order, "PPO大脑:最危险行补火力"),
                        ("defender", [5, 6, 4], row_order, "PPO大脑:最危险行补防线"),
                    ]
                    rname, cols, r_list, reason = role_map[ppo_act - 1]
                    if by_role[rname]:
                        for r in r_list:
                            for c in cols:
                                if self._cell_available(state.grid[r][c], state.timestamp, "grass"):
                                    self._mark_planted(r, c, state.timestamp)
                                    return Action("PLANT", slot_idx=by_role[rname][0].index, row=r, col=c, reason=reason)

            # 1a. 危急救急：放樱桃炸弹/辣椒/窝瓜。只在"这一行没射手且僵尸已到第 3 列内"或"僵尸已到第 1 列内"时用，
            #     有射手守着的行交给射手，避免把阳光浪费在急救上
            atk_rows = {r for (r, _), v in self.planted.items() if v == "attacker"}
            urgent = [t for t in state.threats
                      if (t.row not in atk_rows and t.leftmost_col <= 3) or t.leftmost_col <= 1]
            if by_role["emergency"] and (urgent or (ppo_act == 4 and state.threats)):
                if state.timestamp - self.last_emergency_ts >= 5.0 / self.speed:
                    t = urgent[0] if urgent else state.threats[0]
                    c = max(1, min(t.leftmost_col, 5))
                    if state.grid[t.row][c].terrain != "water":
                        self.last_plant_ts = state.timestamp
                        self.last_emergency_ts = state.timestamp
                        return Action("PLANT", slot_idx=by_role["emergency"][0].index, row=t.row, col=c, reason="危急爆发救急")

            # PPO 选择攒阳光（动作 0）时，除上面的救急外本轮不再种植
            if ppo_act == 0:
                by_role = {k: [] for k in by_role}

            rows_with_attacker = {r for (r, _), v in self.planted.items() if v == "attacker"}
            # 僵尸走到第 6 列以内才算"急需射手"；更远的僵尸还要走很久，先继续发展经济
            need_rows = [t for t in state.threats if t.row not in rows_with_attacker and t.leftmost_col <= 6]
            has_attacker_card = any(v == "attacker" for v in self.slot_roles.values())

            # 1a2. 出现僵尸的行还没有射手：用最便宜的能买的射手，种在僵尸左侧（优先第 2、3、1、4、0 列）
            if need_rows and by_role["attacker"]:
                slot = self._pick(by_role["attacker"], cheapest=True)
                for t in need_rows:
                    for c in [2, 3, 1, 4, 0]:
                        if c >= t.leftmost_col:
                            continue
                        if self._cell_available(state.grid[t.row][c], state.timestamp, "grass"):
                            self._mark_planted(t.row, c, state.timestamp)
                            return Action("PLANT", slot_idx=slot.index, row=t.row, col=c, reason="僵尸行补第一个射手")

            # 省钱：有僵尸的行还没射手、但射手暂时买不起时，不买向日葵/坚果，把阳光攒给射手
            if not (need_rows and has_attacker_card):
                n_atk = self._count("attacker")

                # 1b. 经济：向日葵种第 0~1 列。开局先种到 6 棵，之后不超过 3 + 2×射手数，上限 10（两整列）
                if by_role["sunflower"] and self._count("sunflower") < min(10, max(6, 3 + 2 * n_atk)):
                    for c in [0, 1]:
                        for r in range(state.rows):
                            if self._cell_available(state.grid[r][c], state.timestamp, "grass"):
                                self._mark_planted(r, c, state.timestamp)
                                return Action("PLANT", slot_idx=by_role["sunflower"][0].index, row=r, col=c,
                                              reason="后排补产阳光")

                # 1c. 水生植物：优先铺裸露水池（第 0~4 列）
                if by_role["aquatic"]:
                    for c in [0, 1, 2, 3, 4]:
                        for r in row_order:
                            if self._cell_available(state.grid[r][c], state.timestamp, "water"):
                                self._mark_planted(r, c, state.timestamp, cd=8.0)
                                return Action("PLANT", slot_idx=by_role["aquatic"][0].index, row=r, col=c,
                                              reason="水生植物铺水池")

                # 1d. 主力输出：买得起的最强射手。先让每一行都有射手（防漏怪），再往右加厚
                if by_role["attacker"]:
                    slot = self._pick(by_role["attacker"])
                    uncovered = [r for r in row_order if r not in rows_with_attacker]
                    covered = [r for r in row_order if r in rows_with_attacker]
                    for c in [2, 3, 1, 4]:
                        for r in uncovered + covered:
                            if self._cell_available(state.grid[r][c], state.timestamp, "grass"):
                                self._mark_planted(r, c, state.timestamp)
                                return Action("PLANT", slot_idx=slot.index, row=r, col=c, reason="补全行火力")

                # 1e. 路灯花等功能植物：种在第 4~5 列照亮迷雾
                if by_role["utility"]:
                    for c in [4, 5]:
                        for r in [1, 4, 2, 3]:
                            if r < state.rows and self._cell_available(state.grid[r][c], state.timestamp, "grass"):
                                self._mark_planted(r, c, state.timestamp)
                                return Action("PLANT", slot_idx=by_role["utility"][0].index, row=r, col=c,
                                              reason="功能植物(照亮/辅助)")

                # 1f. 前排防御：坚果只种在已有射手的行（第 5~6 列），保护射手
                if by_role["defender"]:
                    for r in row_order:
                        if r not in rows_with_attacker:
                            continue
                        lead = min((t.leftmost_col for t in state.threats if t.row == r), default=9)
                        for c in [5, 6]:
                            if c >= lead:
                                continue  # 僵尸已经走到这一格或更左：坚果种在它身后没用
                            if self._cell_available(state.grid[r][c], state.timestamp, "grass"):
                                self._mark_planted(r, c, state.timestamp)
                                return Action("PLANT", slot_idx=by_role["defender"][0].index, row=r, col=c,
                                              reason="前排补防线")

        return self._collect(state)

    def _collect(self, state: GameState) -> Action:
        """收集掉落物（优先阳光，其次礼盒/金币）"""
        for d in state.drops:
            if not d.settled:
                continue  # 正在下落：等它落地再点
            if d.kind == "sun" and os.environ.get("PVZ_SPACE_SUN", "1") == "1":
                continue  # 阳光由空格键统一收；剩下的"阳光"多半是误检（水管、自行车等），不去点
            if not self._is_recent(d.px, d.py, state.timestamp):
                self.recent_clicks.append((state.timestamp, d.px, d.py))
                return Action("COLLECT_DROP", px=d.px, py=d.py, reason=f"收集掉落物:{d.kind}")
        return Action("NOOP", reason="当前无合适空位或掉落物")
