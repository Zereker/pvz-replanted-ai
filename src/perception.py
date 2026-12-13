#!/usr/bin/env python3
"""
V3 视觉感知层（PerceptionEngine）：
将单帧 BGR 截图转化为结构化 GameState：
  - 界面状态（模板匹配 + 结构特征）
  - 10 卡槽就绪状态 & 水生植物属性
  - 6x9 网格地形（grass / water / fog）与真实占用状态（基于边缘密度，不再靠假数组）
  - 僵尸行威胁检测（帧间差分）
  - 掉落物检测（阳光/金币/银币/钻石/礼物盒）
  - 可视化调试图渲染（用于人工与自动迭代验收）
"""
import os
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np
from state import CellState, DropItem, GameState, SlotState, ZombieThreat

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PerceptionEngine:
    def __init__(self, rows: int = 6, cols: int = 9):
        self.rows = rows
        self.cols = cols
        self.tpl_start = self._load_tpl("btn_start_adventure.png")
        self.tpl_resume = self._load_tpl("btn_resume.png")
        self.tpl_level_start = self._load_tpl("btn_level_start.png")
        self.tpl_try_again = self._load_tpl("btn_try_again.png")
        self.tpl_sun = self._load_tpl("sun.png")
        self.kernel = np.ones((5, 5), np.uint8)
        self.prev_gray: Optional[np.ndarray] = None
        self.yolo = None
        yolo_path = os.path.join(BASE_DIR, "models", "pvz_yolov8n.pt")
        if os.path.exists(yolo_path):
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(yolo_path)
                print(f"🔥 已加载专属 YOLOv8n 模型: {yolo_path}", flush=True)
            except Exception as e:
                print(f"⚠️  YOLOv8n 加载失败，回退模板模式: {e}", flush=True)

    def _load_tpl(self, name: str):
        p = os.path.join(BASE_DIR, "templates", name)
        return cv2.imread(p) if os.path.exists(p) else None

    def find_template(self, bgr: np.ndarray, tpl: Optional[np.ndarray], thresh: float = 0.72):
        if tpl is None:
            return None
        # 按当前截图高度相对基准高度 (2110px) 自动缩放模板，彻底兼容任意窗口大小/Dock 位置
        base_sc = bgr.shape[0] / 2110.0
        best = None
        for mul in (1.0, 0.96, 1.04):
            sc = base_sc * mul
            t = tpl if abs(sc - 1.0) < 0.01 else cv2.resize(tpl, (0, 0), fx=sc, fy=sc)
            if bgr.shape[0] < t.shape[0] or bgr.shape[1] < t.shape[1]:
                continue
            res = cv2.matchTemplate(bgr, t, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= thresh and (best is None or max_val > best[2]):
                best = (max_loc[0] + t.shape[1] // 2, max_loc[1] + t.shape[0] // 2, float(max_val))
        return best

    def slot_px(self, w: int, h: int, idx: int) -> Tuple[int, int]:
        sx = int(w * (0.138 + (0.602 - 0.138) * idx / 9))
        sy = int(h * 0.118)
        return sx, sy

    def grid_px(self, w: int, h: int, r: int, c: int) -> Tuple[int, int]:
        gx = int(w * (0.303 + (0.872 - 0.303) * c / (self.cols - 1)))
        gy = int(h * (0.315 + (0.892 - 0.315) * r / (self.rows - 1)))
        return gx, gy

    def detect_screen(self, bgr: np.ndarray) -> str:
        if self.find_template(bgr, self.tpl_start, 0.78):
            return "MAIN_MENU"
        if self.find_template(bgr, self.tpl_level_start, 0.75):
            return "LEVEL_SELECT"
        if self.find_template(bgr, self.tpl_try_again, 0.65):
            return "GAME_OVER"
        if self.find_template(bgr, self.tpl_resume, 0.78):
            return "PAUSE_MENU"

        h, w = bgr.shape[:2]
        # 选卡界面棕色标题栏
        p_sel = bgr[int(h * 0.17):int(h * 0.22), int(w * 0.14):int(w * 0.32)]
        hsv_s = cv2.cvtColor(p_sel, cv2.COLOR_BGR2HSV)
        if float(np.mean(cv2.inRange(hsv_s, np.array([5, 120, 40]), np.array([28, 255, 230])) > 0)) > 0.60:
            return "PLANT_SELECT"

        # 战斗顶部棕色卡槽栏
        p_hud = bgr[int(h * 0.05):int(h * 0.08), int(w * 0.08):int(w * 0.58)]
        hsv_h = cv2.cvtColor(p_hud, cv2.COLOR_BGR2HSV)
        if float(np.mean(cv2.inRange(hsv_h, np.array([5, 80, 40]), np.array([28, 255, 190])) > 0)) > 0.35:
            return "IN_BATTLE"

        return "OTHER_UI"

    def parse_slots(self, bgr: np.ndarray) -> List[SlotState]:
        h, w = bgr.shape[:2]
        slots = []
        r = max(10, int(w * 0.013))
        for i in range(10):
            sx, sy = self.slot_px(w, h, i)
            patch = bgr[sy - r:sy + r, sx - r:sx + r]
            if patch.size == 0:
                slots.append(SlotState(i, False, False))
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            mean_v = float(np.mean(hsv[:, :, 2]))
            mean_s = float(np.mean(hsv[:, :, 1]))
            ready = mean_v > 125 and mean_s > 45
            blue_ratio = float(np.mean(cv2.inRange(hsv, np.array([95, 70, 60]), np.array([135, 255, 255])) > 0))
            slots.append(SlotState(i, ready, blue_ratio > 0.12, round(mean_v, 1), round(mean_s, 1)))
        return slots

    def parse_grid(self, bgr: np.ndarray) -> List[List[CellState]]:
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        rad = max(14, int(w * 0.016))
        grid = []
        for r in range(self.rows):
            row_cells = []
            for c in range(self.cols):
                gx, gy = self.grid_px(w, h, r, c)
                patch = bgr[gy - rad:gy + rad, gx - rad:gx + rad]
                edge_patch = edges[gy - rad:gy + rad, gx - rad:gx + rad]
                if patch.size == 0:
                    row_cells.append(CellState(r, c, "grass", False, 0.0))
                    continue
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                blue_ratio = float(np.mean(cv2.inRange(hsv, np.array([95, 80, 70]), np.array([135, 255, 255])) > 0))
                fog_ratio = float(np.mean((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 120)))
                edge_density = float(np.mean(edge_patch > 0))

                if blue_ratio > 0.35:
                    terrain = "water"
                    occupied = False
                elif fog_ratio > 0.65:
                    terrain = "fog"
                    occupied = edge_density > 0.12
                else:
                    terrain = "grass"
                    # 空草坪非常平滑，降低阈值到 0.045 让小阳光菇/小喷菇也能准确识别为已占用
                    occupied = edge_density > 0.045

                row_cells.append(CellState(r, c, terrain, occupied, round(edge_density, 3)))
            grid.append(row_cells)
        return grid

    def detect_threats(self, bgr: np.ndarray) -> List[ZombieThreat]:
        h, w = bgr.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return []
        diff = cv2.absdiff(self.prev_gray, gray)
        self.prev_gray = gray
        _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)

        threats = []
        rad = max(14, int(w * 0.018))
        for r in range(self.rows):
            score_sum = 0.0
            leftmost = self.cols
            for c in range(1, self.cols):
                gx, gy = self.grid_px(w, h, r, c)
                patch = thresh[gy - rad:gy + rad, gx - rad:gx + rad]
                if patch.size == 0:
                    continue
                s = float(np.mean(patch))
                if s > 6.0:
                    score_sum += s
                    if c < leftmost:
                        leftmost = c
            if score_sum > 12.0:
                threats.append(ZombieThreat(r, leftmost, round(score_sum, 1)))
        threats.sort(key=lambda t: (t.leftmost_col, -t.intensity))
        return threats

    def detect_drops(self, bgr: np.ndarray, scale_x: float) -> List[DropItem]:
        """使用真实阳光模板多尺度匹配（兼容大阳光 1.0x 与阳光菇小阳光 0.65x）+ 红丝带礼盒检测"""
        h, w = bgr.shape[:2]
        x1, y1 = int(w * 0.285), int(h * 0.22)
        x2, y2 = int(w * 0.91), int(h * 0.89)
        roi = bgr[y1:y2, x1:x2]
        drops: List[DropItem] = []

        # 1. 多尺度模板匹配真实阳光（快且零水池/浓雾误检）
        if self.tpl_sun is not None:
            roi_small = cv2.resize(roi, (0, 0), fx=0.5, fy=0.5)
            for sc in (0.5, 0.34):  # 0.5 对应 1.0x 大阳光，0.34 对应阳光菇小阳光
                tpl_s = cv2.resize(self.tpl_sun, (0, 0), fx=sc, fy=sc)
                if roi_small.shape[0] <= tpl_s.shape[0] or roi_small.shape[1] <= tpl_s.shape[1]:
                    continue
                res = cv2.matchTemplate(roi_small, tpl_s, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= 0.68)
                pts = sorted(zip(xs, ys, res[ys, xs]), key=lambda t: -t[2])
                for mx, my, score in pts:
                    cx = int((mx + tpl_s.shape[1] / 2) * 2) + x1
                    cy = int((my + tpl_s.shape[0] / 2) * 2) + y1
                    if all(abs(d.px - cx) > 60 or abs(d.py - cy) > 60 for d in drops):
                        drops.append(DropItem("sun", cx, cy, round(float(score), 3)))
                        if len(drops) >= 5:
                            break

        # 2. 双保险：暖黄高亮核心检测（专门兜底阳光菇吐出的小阳光 & 贴近植物的阳光）
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        s2 = scale_x ** 2
        mask_sun = cv2.inRange(hsv, np.array([18, 45, 232]), np.array([42, 255, 255]))
        ms = cv2.morphologyEx(mask_sun, cv2.MORPH_OPEN, self.kernel)
        ms = cv2.morphologyEx(ms, cv2.MORPH_CLOSE, self.kernel)
        contours_s, _ = cv2.findContours(ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours_s:
            area = cv2.contourArea(cnt)
            if 150 * s2 <= area <= 7500 * s2:
                peri = cv2.arcLength(cnt, True)
                if peri > 0 and (4 * np.pi * area / (peri * peri)) >= 0.42:
                    M = cv2.moments(cnt)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"]) + x1
                        cy = int(M["m01"] / M["m00"]) + y1
                        if all(abs(d.px - cx) > 50 or abs(d.py - cy) > 50 for d in drops):
                            drops.append(DropItem("sun", cx, cy, round(area, 1)))

        # 3. 补充检测红丝带礼盒
        mask_gift = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 195, 195]), np.array([8, 255, 255])),
            cv2.inRange(hsv, np.array([172, 195, 195]), np.array([180, 255, 255])),
        )
        m = cv2.morphologyEx(mask_gift, cv2.MORPH_OPEN, self.kernel)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 160 * s2 <= area <= 4500 * s2:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"]) + x1
                    cy = int(M["m01"] / M["m00"]) + y1
                    drops.append(DropItem("gift", cx, cy, round(area, 1)))
        return drops

    def perceive(self, bgr: np.ndarray, scale_x: float = 2.0) -> GameState:
        screen = self.detect_screen(bgr)
        state = GameState(timestamp=time.time(), screen=screen, sun=None, rows=self.rows, cols=self.cols)
        if screen == "IN_BATTLE":
            state.slots = self.parse_slots(bgr)
            state.grid = self.parse_grid(bgr)
            state.threats = self.detect_threats(bgr)
            state.drops = self.detect_drops(bgr, scale_x)
            # 若已训好专属 YOLOv8n 模型，用 YOLO 结果增强阳光与僵尸行感知
            if self.yolo is not None:
                h, w = bgr.shape[:2]
                res = self.yolo.predict(bgr, imgsz=640, conf=0.35, verbose=False)[0]
                yolo_threats = {}
                for box in res.boxes:
                    cls_id = int(box.cls[0])
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    if cls_id in (0, 5):  # sun or coin/gift
                        kind = "sun" if cls_id == 0 else "coin"
                        if all(abs(d.px - cx) > 50 or abs(d.py - cy) > 50 for d in state.drops):
                            state.drops.insert(0, DropItem(kind, cx, cy, round(float(box.conf[0]), 3)))
                    elif cls_id in (1, 3, 4):  # zombie / balloon_zombie / heavy_zombie
                        r_idx = max(0, min(self.rows - 1, int((cy / h - 0.26) / 0.115)))
                        c_idx = max(0, min(self.cols - 1, int((cx / w - 0.27) / 0.071)))
                        weight = 50.0 if cls_id in (3, 4) else 20.0
                        prev_c, prev_cnt = yolo_threats.get(r_idx, (self.cols, 0.0))
                        yolo_threats[r_idx] = (min(prev_c, c_idx), prev_cnt + weight)
                if yolo_threats:
                    state.threats = sorted(
                        [ZombieThreat(r, lc, sc) for r, (lc, sc) in yolo_threats.items()],
                        key=lambda t: (t.leftmost_col, -t.intensity),
                    )
        return state

    def render_overlay(self, bgr: np.ndarray, state: GameState) -> np.ndarray:
        out = bgr.copy()
        h, w = out.shape[:2]
        if state.screen == "IN_BATTLE":
            for s in state.slots:
                sx, sy = self.slot_px(w, h, s.index)
                r = max(10, int(w * 0.013))
                col = (255, 200, 0) if s.is_aquatic else ((0, 255, 0) if s.ready else (120, 120, 120))
                cv2.rectangle(out, (sx - r, sy - r), (sx + r, sy + r), col, 3)
            for row in state.grid:
                for cell in row:
                    gx, gy = self.grid_px(w, h, cell.row, cell.col)
                    if cell.terrain == "water":
                        cv2.rectangle(out, (gx - 18, gy - 18), (gx + 18, gy + 18), (255, 120, 0), 3)
                    elif cell.occupied:
                        cv2.circle(out, (gx, gy), 14, (0, 255, 0), 3)
                    else:
                        cv2.circle(out, (gx, gy), 8, (180, 180, 180), 2)
            for d in state.drops:
                cv2.circle(out, (d.px, d.py), 22, (0, 255, 255), 3)
        cv2.putText(out, f"V3 STATE: {state.screen}", (40, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        return cv2.resize(out, (1280, int(1280 * h / w)))
