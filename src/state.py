#!/usr/bin/env python3
"""
V3 核心数据结构：把游戏画面彻底抽象为干净的结构化战场状态（GameState）。
策略层只读 GameState 做决策，与 OpenCV/截图完全解耦，支持离线回放与单元测试。
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


@dataclass
class SlotState:
    index: int               # 0..9
    ready: bool              # 冷却完毕且阳光足够
    is_aquatic: bool         # 是否水生植物（睡莲/海蘑菇/缠绕海草）
    mean_v: float = 0.0
    mean_s: float = 0.0


@dataclass
class CellState:
    row: int
    col: int
    terrain: str             # "grass" | "water" | "fog"
    occupied: bool           # 视觉检测到该格已有植物（不再靠假数组瞎猜）
    edge_density: float = 0.0


@dataclass
class ZombieThreat:
    row: int
    leftmost_col: int        # 0..8，越小越危险
    intensity: float         # 威胁强度


@dataclass
class DropItem:
    kind: str                # "sun" | "coin_gold" | "coin_silver" | "diamond" | "gift"
    px: int
    py: int
    area: float
    settled: bool = True     # 已落地（与上一帧位置基本相同）
    vy: float = 0.0          # 下落速度（像素/秒，现实时间）；点击时用来预判位置


@dataclass
class GameState:
    timestamp: float
    screen: str              # "MAIN_MENU" | "PLANT_SELECT" | "PAUSE_MENU" | "IN_BATTLE" | "OTHER_UI"
    sun: Optional[int]       # 精确识别出的阳光数（None 表示未识别）
    rows: int = 6
    cols: int = 9
    slots: List[SlotState] = field(default_factory=list)
    grid: List[List[CellState]] = field(default_factory=list)
    threats: List[ZombieThreat] = field(default_factory=list)
    drops: List[DropItem] = field(default_factory=list)
    zombies: List[Tuple[int, int, bool]] = field(default_factory=list)  # 每只僵尸 (行, 列, 是否重装)
    award: Optional[Tuple[int, int]] = None  # 通关奖励（钱袋/新植物卡片）的点击位置；出现即表示本关已获胜

    def to_summary(self) -> dict:
        ready_slots = [s.index + 1 for s in self.slots if s.ready]
        water_empty = sum(
            1 for row in self.grid for c in row if c.terrain == "water" and not c.occupied
        )
        grass_occupied = sum(
            1 for row in self.grid for c in row if c.terrain == "grass" and c.occupied
        )
        return {
            "screen": self.screen,
            "sun": self.sun,
            "ready_slots": ready_slots,
            "grass_occupied": grass_occupied,
            "water_empty": water_empty,
            "threats": [(t.row + 1, t.leftmost_col + 1, round(t.intensity, 1)) for t in self.threats],
            "drops": len(self.drops),
            "award": self.award,
        }

    def to_dict(self) -> dict:
        return asdict(self)
