#!/usr/bin/env python3
"""
界面定位（Layout）：从画面里算出所有 UI 元素的位置，而不是写死窗口比例。

原理：游戏 UI 随窗口等比缩放，宽高比不同时各组 UI 还会各自平移、缩放（实测 4:3 下卡槽栏比选卡面板小约 2.5%）。
所以每组元素用它自己的锚点定位：在画面里多尺度匹配锚点模板，得到位置和缩放 s，
该组任一元素位置 = 锚点位置 + (参考坐标 - 参考锚点) * s。

  - bank 锚点（卡槽栏左端的阳光图标）：卡槽、阳光数、草坪（战斗镜头固定）
  - chooser 锚点（选卡面板标题"选择你的植物吧！"）：选卡网格、底部开战按钮

参考坐标全部在 1440x900 窗口截图（含标题栏，1x 像素）上实测。
窗口模式、全屏、Retina、不同宽高比都适用；也不受标题栏有无影响。
"""
import os
from typing import Optional, Tuple

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL_DIR = os.path.join(BASE_DIR, "templates")

REF_FRAME_H = 900
ANCHOR_MIN_SCORE = 0.75

# ---- bank 锚点组（参考坐标）----
BANK_ANCHOR_XY = (30, 64)            # templates/bank_anchor.png 在参考截图中的左上角
SLOT0 = (171.0, 112.0)               # 第 1 个卡槽卡面中心
SLOT_STEP = 84.3                     # 卡槽间距
SUN_ROI = (26, 139, 109, 174)        # 阳光数字区域 x1, y1, x2, y2
BANK_STRIP = (115, 36, 995, 171)     # 10 个卡槽所在的条带
CHOOSER_HEADER = (201, 153, 460, 198)  # 选卡面板标题栏的大致位置（棕色），用于快速判断是否可能在选卡页
# 战斗中草坪范围（镜头固定时）。5 行实测；6 行（泳池/浓雾）按原版 PvZ 规律与 5 行共用纵向范围
LAWN = (300, 245, 1110, 830)
# 草坪属于游戏世界（镜头），不随卡槽栏贴左上角：世界画面按高度缩放、水平居中。
# 参考截图宽 1440，世界水平中心 x=720；纵向与卡槽栏同一缩放、同一顶边（实测 16:10 与 16:9 全屏都吻合）
REF_CENTER_X = 720.0

# ---- chooser 锚点组（参考坐标）----
CHOOSER_ANCHOR_XY = (226, 180)       # templates/chooser_anchor.png 在参考截图中的左上角
CHOOSER0 = (82.0, 281.0)             # 选卡网格 (0,0) 卡片中心
CHOOSER_STEP = (80.4, 101.0)         # 选卡网格列/行间距
LETS_ROCK = ((334, 855), (369, 860))   # 选卡页底部"一起摇滚吧"按钮（未实测，沿用旧标定换算）
CONFIRM_YES = (608, 583)               # 选卡警告弹窗"是"（未实测，沿用旧标定换算）


class Anchor:
    """一个锚点模板：在画面中定位，给出位置和缩放，并把参考坐标换算到当前画面"""

    def __init__(self, tpl_name: str, ref_xy: Tuple[int, int], search: Tuple[float, float]):
        path = os.path.join(TPL_DIR, tpl_name)
        tpl = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if tpl is None:
            raise FileNotFoundError(f"缺少锚点模板: {path}")
        self.tpl = tpl
        self.ref_xy = ref_xy
        self.search = search              # 搜索区域：画面左上角 (宽比例, 高比例)
        self.s: Optional[float] = None
        self.ax = 0.0
        self.ay = 0.0
        self.score = 0.0
        self._shape: Optional[Tuple[int, int]] = None
        self._last_full = 0.0

    def _match(self, gray, s, region):
        x1, y1, x2, y2 = region
        roi = gray[max(0, y1):y2, max(0, x1):x2]
        t = cv2.resize(self.tpl, (0, 0), fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if roi.shape[0] <= t.shape[0] or roi.shape[1] <= t.shape[1]:
            return -1.0, (0, 0)
        _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED))
        return float(mv), (ml[0] + max(0, x1), ml[1] + max(0, y1))

    def verify(self, gray: np.ndarray) -> bool:
        """只在上次位置附近、按上次缩放复核（每帧调用，耗时 ~1ms）"""
        if self.s is None or self._shape != gray.shape:
            return False
        pad = int(12 * self.s)
        th, tw = int(self.tpl.shape[0] * self.s), int(self.tpl.shape[1] * self.s)
        region = (int(self.ax) - pad, int(self.ay) - pad, int(self.ax) + tw + pad, int(self.ay) + th + pad)
        mv, loc = self._match(gray, self.s, region)
        if mv >= ANCHOR_MIN_SCORE:
            self.score, (self.ax, self.ay) = mv, loc
            return True
        return False

    def locate(self, gray: np.ndarray) -> bool:
        """先快速复核，失败再全范围多尺度搜索。另外每 10 秒强制完整搜索一次：
        若首次定位发生在画面过渡期（尺度略偏），快速复核仍可能通过，偏差会一直保留"""
        import time
        now = time.time()
        if now - self._last_full < 10.0 and self.verify(gray):
            return True
        self._last_full = now
        h, w = gray.shape
        region = (0, 0, int(w * self.search[0]), int(h * self.search[1]))
        s0 = h / REF_FRAME_H
        best = (-1.0, s0, (0, 0))
        for mul in np.arange(0.80, 1.21, 0.02):
            mv, loc = self._match(gray, s0 * mul, region)
            if mv > best[0]:
                best = (mv, s0 * mul, loc)
        for s in np.arange(best[1] - 0.015, best[1] + 0.016, 0.0025):
            mv, loc = self._match(gray, s, region)
            if mv > best[0]:
                best = (mv, s, loc)
        self.score = best[0]
        if best[0] >= ANCHOR_MIN_SCORE:
            self.s, (self.ax, self.ay) = float(best[1]), best[2]
            self._shape = gray.shape
            return True
        return False

    def pt(self, x: float, y: float) -> Tuple[int, int]:
        return (int(round(self.ax + (x - self.ref_xy[0]) * self.s)),
                int(round(self.ay + (y - self.ref_xy[1]) * self.s)))

    def to_ref(self, px: float, py: float) -> Tuple[float, float]:
        return self.ref_xy[0] + (px - self.ax) / self.s, self.ref_xy[1] + (py - self.ay) / self.s


class Layout:
    def __init__(self):
        self.bank = Anchor("bank_anchor.png", BANK_ANCHOR_XY, (0.6, 0.35))
        self.chooser_anchor = Anchor("chooser_anchor.png", CHOOSER_ANCHOR_XY, (0.6, 0.45))

    # ---------------- 定位 ----------------
    def locate(self, bgr: np.ndarray) -> bool:
        """定位卡槽栏锚点（选卡页和战斗中都有）"""
        return self.bank.locate(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    def locate_chooser(self, bgr: np.ndarray) -> bool:
        return self.chooser_anchor.locate(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    def verify_chooser(self, bgr: np.ndarray) -> bool:
        return self.chooser_anchor.verify(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    @property
    def ready(self) -> bool:
        return self.bank.s is not None

    @property
    def s(self) -> Optional[float]:
        return self.bank.s

    # ---------------- bank 组 ----------------
    def pt(self, x: float, y: float) -> Tuple[int, int]:
        return self.bank.pt(x, y)

    def rect(self, r: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        x1, y1 = self.bank.pt(r[0], r[1])
        x2, y2 = self.bank.pt(r[2], r[3])
        return x1, y1, x2, y2

    def length(self, v: float) -> int:
        return max(1, int(round(v * self.bank.s)))

    def slot(self, i: int) -> Tuple[int, int]:
        return self.bank.pt(SLOT0[0] + SLOT_STEP * i, SLOT0[1])

    # ---------------- 草坪（世界坐标）组 ----------------
    def world_pt(self, x: float, y: float) -> Tuple[int, int]:
        b = self.bank
        cx = b._shape[1] / 2.0
        return (int(round(cx + (x - REF_CENTER_X) * b.s)), int(round(b.ay + (y - b.ref_xy[1]) * b.s)))

    def world_to_ref(self, px: float, py: float) -> Tuple[float, float]:
        b = self.bank
        cx = b._shape[1] / 2.0
        return REF_CENTER_X + (px - cx) / b.s, b.ref_xy[1] + (py - b.ay) / b.s

    def lawn_rect(self) -> Tuple[int, int, int, int]:
        x1, y1 = self.world_pt(LAWN[0], LAWN[1])
        x2, y2 = self.world_pt(LAWN[2], LAWN[3])
        return x1, y1, x2, y2

    def cell(self, r: int, c: int, rows: int, cols: int = 9) -> Tuple[int, int]:
        x1, y1, x2, y2 = LAWN
        cw, ch = (x2 - x1) / cols, (y2 - y1) / rows
        return self.world_pt(x1 + cw * (c + 0.5), y1 + ch * (r + 0.5))

    def px_to_cell(self, px: float, py: float, rows: int, cols: int = 9) -> Tuple[int, int, bool]:
        """画面像素 -> (row, col, 是否在草坪内)；越界时夹到边界"""
        rx, ry = self.world_to_ref(px, py)
        x1, y1, x2, y2 = LAWN
        c = int(np.floor((rx - x1) / ((x2 - x1) / cols)))
        r = int(np.floor((ry - y1) / ((y2 - y1) / rows)))
        inside = 0 <= r < rows and 0 <= c < cols
        return max(0, min(rows - 1, r)), max(0, min(cols - 1, c)), inside

    # ---------------- chooser 组 ----------------
    def chooser(self, r: int, c: int) -> Tuple[int, int]:
        return self.chooser_anchor.pt(CHOOSER0[0] + CHOOSER_STEP[0] * c, CHOOSER0[1] + CHOOSER_STEP[1] * r)

    def chooser_pt(self, x: float, y: float) -> Tuple[int, int]:
        return self.chooser_anchor.pt(x, y)
