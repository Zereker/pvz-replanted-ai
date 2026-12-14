#!/usr/bin/env python3
"""
V3 视觉感知层（PerceptionEngine）：
将单帧 BGR 截图转化为结构化 GameState：
  - 界面状态（按钮模板匹配 + 卡槽栏锚点）；所有坐标由 layout.py 从画面锚点计算
  - 10 卡槽就绪状态 & 水生植物属性
  - 6x9 网格地形（grass / water / fog）与真实占用状态（基于边缘密度，不再靠假数组）
  - 僵尸行威胁检测（帧间差分）
  - 掉落物检测（阳光/金币/银币/钻石/礼物盒）
  - 可视化调试图渲染（用于人工与自动迭代验收）
"""
import os
import re
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np
from state import CellState, DropItem, GameState, SlotState, ZombieThreat
from layout import CHOOSER_HEADER, SUN_ROI, Layout
from ocr import read_number, read_text
from sun_reader import SunReader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# templates/ 下的按钮与阳光模板采自约 2110px 高的 Retina 画面，相对 layout 参考截图的缩放
TPL_REF_SCALE = 2.34

# 界面按钮：(界面名, 模板文件, 匹配方式, 阈值)。界面判定和点击共用同一次匹配结果。
# 各按钮的石头底纹相同，彼此会有较高的交叉得分（实测可达 0.9），所以不按顺序"先过线先得"，
# 而是所有按钮都打分后取最高分者——每个界面上它自己的按钮总是得分最高。
# （"green" 方式只比绿色文字形状，区分度高但对缩放误差极敏感，保留备用。）
BUTTONS = (
    ("MAIN_MENU", "btn_start_adventure.png", "color", 0.78),
    ("LEVEL_SELECT", "btn_level_start.png", "color", 0.80),
    ("GAME_OVER", "btn_try_again.png", "color", 0.80),
    ("PAUSE_MENU", "btn_resume.png", "color", 0.80),
    ("CONTINUE_DIALOG", "btn_continue_game.png", "color", 0.80),
)


def _green_text(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array([35, 90, 90]), np.array([90, 255, 255]))


class PerceptionEngine:
    def __init__(self, rows: int = 6, cols: int = 9):
        self.rows = rows
        self.cols = cols
        self.buttons = [(name, self._load_tpl(f), mode, th) for name, f, mode, th in BUTTONS]
        self.tpl_sun = self._load_tpl("sun.png")
        self.tpl_award = self._load_tpl("award_arrow.png")  # 通关奖励上方的黄色向下箭头（参考尺度）
        self.kernel = np.ones((5, 5), np.uint8)
        self.layout = Layout()
        self._sun_cache = (None, 0.0)
        self._prev_drops = ([], 0.0)
        self._last_ocr_check = 0.0
        self._last_sun_ocr = 0.0
        self.card_lib = self._load_card_library()
        # 同一帧画面的预处理缓存，供多个按钮模板共用
        self._cache_key = self._cache_img = self._cache_key2 = self._cache_img2 = None
        self._frame_no = 0
        self._tpl_cache = {}
        self.prev_gray: Optional[np.ndarray] = None
        self.screen_hit: Optional[Tuple[int, int, float]] = None
        self.sun_reader = SunReader(os.path.join(BASE_DIR, "templates", "digits"))
        if self.sun_reader.enabled():
            print(f"☀️  已加载阳光数字模板 {len(self.sun_reader.templates)} 个", flush=True)
        else:
            print("☀️  未找到阳光数字模板，阳光数暂不识别（运行 src/calibrate_sun.py 标定）", flush=True)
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

    def match_button(self, bgr: np.ndarray, tpl: Optional[np.ndarray], mode: str):
        """返回按钮中心与匹配分 (x, y, score)。按钮模板采自约 2110px 高的 Retina 画面（相对参考截图缩放约 2.34）。"""
        if tpl is None:
            return None
        base_sc = self.layout.s / TPL_REF_SCALE if self.layout.ready else bgr.shape[0] / 2110.0
        if mode == "green":
            # 全分辨率（Retina 先减半）比较绿色文字形状，保留笔画细节
            f = 0.5 if bgr.shape[0] > 1200 else 1.0
            key = ("green", self._frame_no, f)
            if self._cache_key != key:
                img = bgr if f == 1.0 else cv2.resize(bgr, (0, 0), fx=f, fy=f, interpolation=cv2.INTER_AREA)
                self._cache_key, self._cache_img = key, _green_text(img)
            src = self._cache_img
        else:
            # 黑字按钮（开始冒险）在约 600px 高的缩小画面上按颜色匹配
            f = min(1.0, 600.0 / bgr.shape[0])
            key = ("color", self._frame_no, f)
            if self._cache_key2 != key:
                self._cache_key2 = key
                self._cache_img2 = bgr if f == 1.0 else cv2.resize(bgr, (0, 0), fx=f, fy=f, interpolation=cv2.INTER_AREA)
            src = self._cache_img2
        best = None
        # 锚点已定位时缩放已知，通常只需一个尺度；每 5 帧做一次多尺度兜底（锚点尺度略偏时单尺度会漏掉按钮）。
        # 缩放后的模板按 (模板, 尺度) 缓存，避免每帧重新缩放
        multi = not self.layout.ready or self._frame_no % 5 == 0
        for mul in ((1.0, 0.97, 1.03) if multi else (1.0,)):
            sc = round(base_sc * mul * f, 3)
            key_t = (id(tpl), sc, mode)
            t = self._tpl_cache.get(key_t)
            if t is None:
                t = cv2.resize(tpl, (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                if mode == "green":
                    t = _green_text(t)
                self._tpl_cache[key_t] = t
            if src.shape[0] < t.shape[0] or src.shape[1] < t.shape[1]:
                continue
            _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(src, t, cv2.TM_CCOEFF_NORMED))
            if best is None or mv > best[2]:
                best = (int((ml[0] + t.shape[1] / 2) / f), int((ml[1] + t.shape[0] / 2) / f), float(mv))
        return best

    # ---------------- 坐标（全部由 layout 从画面锚点计算） ----------------
    def slot_px(self, idx: int) -> Tuple[int, int]:
        return self.layout.slot(idx)

    def chooser_px(self, r: int, c: int) -> Tuple[int, int]:
        """选卡网格卡片中心（需先 detect_screen 判定为 PLANT_SELECT，或 layout.locate_chooser 成功）"""
        return self.layout.chooser(r, c)

    def grid_px(self, r: int, c: int) -> Tuple[int, int]:
        return self.layout.cell(r, c, self.rows, self.cols)

    def px_to_cell(self, px: float, py: float) -> Tuple[int, int, bool]:
        return self.layout.px_to_cell(px, py, self.rows, self.cols)

    def _load_card_library(self):
        """templates/cards/<r>_<c>.png：选卡网格 48 张卡的植物图案（参考尺度、灰度），由选卡页截图生成"""
        lib = {}
        d = os.path.join(BASE_DIR, "templates", "cards")
        if os.path.isdir(d):
            for f in os.listdir(d):
                m = re.match(r"^(\d)_(\d)\.png$", f)
                img = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE) if m else None
                if img is not None:
                    lib[(int(m.group(1)), int(m.group(2)))] = img
        return lib

    def identify_bar_cards(self, bgr: np.ndarray, min_score: float = 0.55) -> List[Optional[Tuple[int, int]]]:
        """把顶部 10 个卡槽的植物图案与卡牌图库（选卡网格 48 张卡）比对，返回每个卡槽对应的网格坐标 (r, c)，空槽为 None。
        选卡页和战斗中都能用：戴夫强制选卡、从"继续游戏"进入战斗时，也能知道每个卡槽是什么植物。
        卡槽冷却/阳光不足时卡片变灰，归一化相关匹配对整体明暗变化不敏感。"""
        if not self.card_lib or not self.layout.locate(bgr):
            return [None] * 10
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        L = self.layout.length
        # 卡槽卡片比选卡网格卡片大约 8%；图库是参考尺度，先把卡槽图案换算到参考尺度
        to_ref = 1.0 / (1.08 * self.layout.s)
        result: List[Optional[Tuple[int, int]]] = []
        for i in range(10):
            sx, sy = self.slot_px(i)
            patch = gray[max(0, sy - L(30)):sy + L(22), max(0, sx - L(28)):sx + L(28)]
            if patch.size == 0 or float(patch.std()) < 12:
                result.append(None)  # 空槽是平坦的棕色底
                continue
            best, best_rc = -1.0, None
            for mul in (0.96, 1.0, 1.04):
                tpl = cv2.resize(patch, (0, 0), fx=to_ref * mul, fy=to_ref * mul, interpolation=cv2.INTER_AREA)
                for rc, cell in self.card_lib.items():
                    if cell.shape[0] <= tpl.shape[0] or cell.shape[1] <= tpl.shape[1]:
                        continue
                    score = float(cv2.matchTemplate(cell, tpl, cv2.TM_CCOEFF_NORMED).max())
                    if score > best:
                        best, best_rc = score, rc
            result.append(best_rc if best >= min_score else None)
        return result

    def read_sun(self, bgr: np.ndarray) -> Optional[int]:
        """阳光数：优先用自学的数字模板（几毫秒）；模板没把握时用 OCR（约 170ms，最多每 0.4s 一次），
        并用 OCR 结果给切出的数字打标签、补充模板库——数字认全后基本不再调用 OCR。"""
        rect = self.layout.rect(SUN_ROI)
        now = time.time()
        v, conf = self.sun_reader.read_with_conf(bgr, rect)
        if v is not None and conf >= 0.85 and len(self.sun_reader.digits_known()) >= 10:
            self._sun_cache = (v, now)
            return v
        if now - self._last_sun_ocr >= 0.4:
            self._last_sun_ocr = now
            x1, y1, x2, y2 = rect
            v2 = read_number(bgr[max(0, y1):y2, max(0, x1):x2])
            if v2 is not None and 0 <= v2 <= 9990:
                if self.sun_reader.learn(bgr, rect, v2):
                    print(f"☀️  自学阳光数字模板：读数 {v2}，已认识数字 {sorted(self.sun_reader.digits_known())}", flush=True)
                self._sun_cache = (v2, now)
                return v2
        if v is not None and conf >= 0.85:
            return v
        cached, ts = self._sun_cache
        return cached if now - ts < 1.0 else None

    def _mark_settled(self, state: GameState):
        """和上一帧比较掉落物位置：基本不动（10 像素内）为已落地；同一列且向下移动为下落中，记下下落速度，
        点击时按"截图到点击经过的时间"预判位置（每帧感知约 0.3 秒，2.5 倍速下阳光每秒落约 200 像素）。"""
        tol = self.layout.length(10)
        prev, prev_t = self._prev_drops
        dt = state.timestamp - prev_t
        for d in state.drops:
            d.settled = False
            d.vy = 0.0
            for x, y in prev:
                if abs(d.px - x) > tol:
                    continue
                dy = d.py - y
                if abs(dy) <= tol:
                    d.settled = True
                    break
                if 0 < dy <= self.layout.length(400) and dt > 0:
                    d.vy = dy / dt
                    break
        self._prev_drops = ([(d.px, d.py) for d in state.drops], state.timestamp)

    def detect_award(self, bgr: np.ndarray) -> Optional[Tuple[int, int]]:
        """通关后掉落的奖励（钱袋/新植物卡片）上方会出现黄色向下箭头。找到箭头则返回奖励本体的点击位置。"""
        if self.tpl_award is None:
            return None
        s = self.layout.s
        t = cv2.resize(self.tpl_award, (0, 0), fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        _, y0 = self.layout.pt(0, 180)  # 卡槽栏以下
        roi = bgr[max(0, y0):, :]
        if roi.shape[0] <= t.shape[0] or roi.shape[1] <= t.shape[1]:
            return None
        _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED))
        if mv < 0.80:  # 实测：通关画面 0.99，其他画面 <= 0.47
            return None
        ax, ay = ml[0] + t.shape[1] / 2, max(0, y0) + ml[1] + t.shape[0] / 2
        return int(ax + 10 * s), int(ay + 70 * s)  # 奖励本体在箭头正下方约 70（参考像素）

    def detect_rows(self, bgr: np.ndarray) -> int:
        """泳池关卡草坪中部（6 行里的第 3、4 行）是成片水面：检测到就是 6 行，否则 5 行"""
        x1, y1, x2, y2 = self.layout.lawn_rect()
        lh = y2 - y1
        band = bgr[max(0, y1 + lh * 2 // 6):y1 + lh * 4 // 6, max(0, x1):x2]
        if band.size == 0:
            return self.rows
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        blue = float(np.mean(cv2.inRange(hsv, np.array([90, 80, 80]), np.array([130, 255, 255])) > 0))
        return 6 if blue > 0.30 else 5

    def detect_screen(self, bgr: np.ndarray) -> str:
        # 判定界面与点击按钮共用同一次匹配结果（screen_hit），避免两处阈值不一致导致"识别到却点不到"
        self.screen_hit = None
        self._frame_no += 1
        # 先定位卡槽栏锚点（战斗/选卡页/战斗中弹窗都有），按钮缩放随之确定
        bank_ok = self.layout.locate(bgr)
        best_name, best_hit = None, None
        for name, tpl, mode, thresh in self.buttons:
            hit = self.match_button(bgr, tpl, mode)
            if hit and hit[2] >= thresh and (best_hit is None or hit[2] > best_hit[2]):
                best_name, best_hit = name, hit
        if best_name:
            self.screen_hit = best_hit
            return best_name

        # 顶部卡槽栏的阳光图标（bank 锚点）存在 => 选卡页或战斗中
        if not bank_ok:
            return "OTHER_UI"
        # 选卡面板标题栏位置大致是棕色时，才做（较慢的）选卡面板锚点定位，战斗中不会触发
        x1, y1, x2, y2 = self.layout.rect(CHOOSER_HEADER)
        header = bgr[max(0, y1):y2, max(0, x1):x2]
        if header.size:
            hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
            if float(np.mean(cv2.inRange(hsv, np.array([5, 120, 40]), np.array([28, 255, 230])) > 0)) > 0.50:
                return "PLANT_SELECT" if self.layout.locate_chooser(bgr) else "OTHER_UI"
        # 独立保险：每 5 秒用 OCR 读一次屏幕中央的文字，模板匹配因任何原因失效时也能发现弹窗
        dialog = self._ocr_dialog_check(bgr)
        if dialog:
            return dialog
        return "IN_BATTLE"

    def _ocr_dialog_check(self, bgr: np.ndarray) -> Optional[str]:
        now = time.time()
        if now - self._last_ocr_check < 5.0:
            return None
        self._last_ocr_check = now
        h, w = bgr.shape[:2]
        x0, y0 = int(w * 0.2), int(h * 0.25)
        crop = bgr[y0:int(h * 0.8), x0:int(w * 0.8)]
        k = min(1.0, 700.0 / max(1, crop.shape[1]))
        small = cv2.resize(crop, (0, 0), fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else crop
        for text, score, (bx1, by1, bx2, by2) in read_text(small):
            for key, screen in (("再次尝试", "GAME_OVER"), ("返回游戏", "PAUSE_MENU")):
                if key in text and score > 0.6:
                    cx = x0 + int((bx1 + bx2) / 2 / k)
                    cy = y0 + int((by1 + by2) / 2 / k)
                    self.screen_hit = (cx, cy, float(score))
                    print(f"🔎 OCR 发现弹窗「{text}」-> {screen}", flush=True)
                    return screen
        return None

    def parse_slots(self, bgr: np.ndarray) -> List[SlotState]:
        slots = []
        r = self.layout.length(18)
        for i in range(10):
            sx, sy = self.slot_px(i)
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
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        rad = self.layout.length(23)
        grid = []
        for r in range(self.rows):
            row_cells = []
            for c in range(self.cols):
                gx, gy = self.grid_px(r, c)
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
                    # 实测（1440x900 白天）：有植物的格子 >= 0.15，空草地多在 0.10 以下；
                    # 阳光光晕/僵尸也会拉高边缘密度，在 apply_yolo 里按检测框排除
                    occupied = edge_density > 0.14

                row_cells.append(CellState(r, c, terrain, occupied, round(edge_density, 3)))
            grid.append(row_cells)
        return grid

    def detect_threats(self, bgr: np.ndarray) -> List[ZombieThreat]:
        gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return []
        diff = cv2.absdiff(self.prev_gray, gray)
        self.prev_gray = gray
        _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)

        threats = []
        rad = self.layout.length(26)
        for r in range(self.rows):
            score_sum = 0.0
            leftmost = self.cols
            for c in range(1, self.cols):
                gx, gy = self.grid_px(r, c)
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

    def detect_drops(self, bgr: np.ndarray) -> List[DropItem]:
        """使用真实阳光模板多尺度匹配（兼容大阳光 1.0x 与阳光菇小阳光 0.65x）+ 红丝带礼盒检测"""
        h, w = bgr.shape[:2]
        # 搜索范围：草坪向上延伸到卡槽栏下方（阳光从天上落下），右侧放宽半格
        lx1, ly1, lx2, ly2 = self.layout.lawn_rect()
        half = self.layout.length(45)
        _, bank_bottom = self.layout.pt(0, 180)
        x1, y1 = max(0, lx1 + self.layout.length(10)), max(0, bank_bottom)  # 左边不放宽：草坪左侧是除草机
        x2, y2 = min(w, lx2 + half), min(h, ly2)
        roi = bgr[y1:y2, x1:x2]
        k = self.layout.s / TPL_REF_SCALE   # 模板 -> 当前画面的缩放
        s2 = (self.layout.s / 1.17) ** 2      # 面积阈值原按 Retina(缩放约 2.34, scale_x=2) 标定
        drops: List[DropItem] = []

        # 1. 多尺度模板匹配真实阳光（快且零水池/浓雾误检）
        if self.tpl_sun is not None:
            roi_small = cv2.resize(roi, (0, 0), fx=0.5, fy=0.5)
            for sc in (0.5 * k, 0.34 * k):  # 大阳光、阳光菇小阳光（在半分辨率 ROI 上匹配）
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

    def perceive(self, bgr: np.ndarray) -> GameState:
        screen = self.detect_screen(bgr)
        if screen == "IN_BATTLE":
            rows = self.detect_rows(bgr)
            if rows != self.rows:
                print(f"🗺️  草坪行数 {self.rows} -> {rows}", flush=True)
                self.rows = rows
                self.prev_gray = None
        state = GameState(timestamp=time.time(), screen=screen, sun=None, rows=self.rows, cols=self.cols)
        if screen == "IN_BATTLE":
            state.sun = self.read_sun(bgr)
            state.slots = self.parse_slots(bgr)
            state.grid = self.parse_grid(bgr)
            state.threats = self.detect_threats(bgr)
            state.drops = self.detect_drops(bgr)
            state.award = self.detect_award(bgr)
            self._mark_settled(state)
            if self.yolo is not None:
                res = self.yolo.predict(bgr, imgsz=640, conf=0.35, verbose=False)[0]
                dets = [
                    (int(b.cls[0]), float(b.conf[0]), *[float(v) for v in b.xyxy[0]])
                    for b in res.boxes
                ]
                self.apply_yolo(state, dets)
        return state

    def apply_yolo(self, state: GameState, dets):
        """用 YOLO 检测结果 (cls, conf, x1, y1, x2, y2) 增强 state：
        - 阳光/金币补充到 drops
        - 僵尸按行汇总为 threats（有结果时覆盖帧差法）
        - 植物框决定格子占用（覆盖边缘密度法，后者会把僵尸/阳光/子弹误判为植物）
        """
        _, bank_bottom = self.layout.pt(0, 180)
        yolo_threats = {}
        plant_cells = set()
        covered = set()  # 被阳光/僵尸遮住的格子：边缘密度高不代表有植物
        for cls_id, conf, x1, y1, x2, y2 in dets:
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            if cls_id != 2:
                r_c, c_c, inside = self.px_to_cell(cx, cy)
                if inside:
                    covered.add((r_c, c_c))
            if cls_id in (0, 5):  # sun / coin
                kind = "sun" if cls_id == 0 else "coin"
                # 实测：真阳光置信度 0.78~0.97；0.6 以下多是向日葵脸、卡槽栏图标等误检；卡槽栏以上不可能有掉落物
                if conf < 0.6 or cy < bank_bottom:
                    continue
                if all(abs(d.px - cx) > 50 or abs(d.py - cy) > 50 for d in state.drops):
                    state.drops.insert(0, DropItem(kind, cx, cy, round(conf, 3)))
            elif cls_id in (1, 3, 4):  # zombie / balloon_zombie / heavy_zombie
                r_idx, c_idx, _ = self.px_to_cell(cx, cy)
                state.zombies.append((r_idx, c_idx, cls_id == 4))
                weight = 50.0 if cls_id in (3, 4) else 20.0
                prev_c, prev_cnt = yolo_threats.get(r_idx, (self.cols, 0.0))
                yolo_threats[r_idx] = (min(prev_c, c_idx), prev_cnt + weight)
            elif cls_id == 2:  # plant
                r_idx, c_idx, inside = self.px_to_cell(cx, cy)
                if inside:
                    plant_cells.add((r_idx, c_idx))
        # 有 YOLO 时僵尸威胁只信 YOLO（包括"没有僵尸"）：帧差法会把下落的阳光、植物动画当成僵尸，误放炸弹
        state.threats = sorted(
            [ZombieThreat(r, lc, sc) for r, (lc, sc) in yolo_threats.items()],
            key=lambda t: (t.leftmost_col, -t.intensity),
        )
        # 植物占用 = YOLO 植物框（当前模型对植物召回很低，只作补充） 或 边缘密度高且未被阳光/僵尸遮挡
        for row in state.grid:
            for cell in row:
                rc = (cell.row, cell.col)
                if rc in plant_cells:
                    cell.occupied = True
                elif rc in covered:
                    cell.occupied = False

    def render_overlay(self, bgr: np.ndarray, state: GameState) -> np.ndarray:
        out = bgr.copy()
        h, w = out.shape[:2]
        if state.screen == "IN_BATTLE":
            for s in state.slots:
                sx, sy = self.slot_px(s.index)
                r = self.layout.length(18)
                col = (255, 200, 0) if s.is_aquatic else ((0, 255, 0) if s.ready else (120, 120, 120))
                cv2.rectangle(out, (sx - r, sy - r), (sx + r, sy + r), col, 3)
            for row in state.grid:
                for cell in row:
                    gx, gy = self.grid_px(cell.row, cell.col)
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
