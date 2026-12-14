#!/usr/bin/env python3
"""
阳光数识别（SunReader）：裁剪 HUD 左上角阳光计数区域 -> 二值化 -> 连通域切字符 -> 与数字模板做相关匹配。

数字模板放在 templates/digits/，文件名形如 `<数字>_<任意后缀>.png`（同一数字可有多个样本），用 src/calibrate_sun.py 从真实画面标定。
阳光数字区域由 layout.py 根据画面锚点计算后传入（像素矩形 x1, y1, x2, y2）。
没有模板时 enabled() 为 False，read() 恒返回 None，不影响其他流程。
"""
import glob
import os
import time
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

GLYPH_W, GLYPH_H = 16, 24
MATCH_MIN = 0.55  # 单个字符最低相关系数，低于则整次读数作废


def _normalize(glyph: np.ndarray) -> np.ndarray:
    v = cv2.resize(glyph, (GLYPH_W, GLYPH_H), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    v -= v.mean()
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else v


class SunReader:
    def __init__(self, tpl_dir: str):
        self.tpl_dir = tpl_dir
        self.templates: List[Tuple[int, np.ndarray]] = []
        for p in sorted(glob.glob(os.path.join(tpl_dir, "*.png"))):
            m = re.match(r"^(\d)_", os.path.basename(p))
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE) if m else None
            if img is not None:
                self.templates.append((int(m.group(1)), _normalize(img)))

    def enabled(self) -> bool:
        return bool(self.templates)

    @staticmethod
    def crop(bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = rect
        return bgr[max(0, y1):y2, max(0, x1):x2]

    def segment(self, bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> List[np.ndarray]:
        """返回从左到右的字符二值图（前景=255）"""
        roi = self.crop(bgr, rect)
        if roi.size == 0:
            return []
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # 数字笔画占少数像素：前景占比超过一半说明极性反了
        if float(np.mean(binary > 0)) > 0.5:
            binary = cv2.bitwise_not(binary)
        n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        rh, rw = binary.shape[:2]
        boxes = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            # 过滤噪点、过宽的色块，以及贴着 ROI 左右边缘的连通块（木框边缘，不是数字）
            if bh < rh * 0.3 or area < 12 or bw > bh * 1.5 or x == 0 or x + bw >= rw:
                continue
            boxes.append((x, y, bw, bh))
        if not boxes:
            return []
        max_h = max(b[3] for b in boxes)
        boxes = sorted((b for b in boxes if b[3] >= max_h * 0.6), key=lambda b: b[0])
        return [binary[y:y + bh, x:x + bw] for x, y, bw, bh in boxes]

    def read_with_conf(self, bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> Tuple[Optional[int], float]:
        """返回 (读数, 各字符匹配分的最小值)；无模板/切分失败时为 (None, 0)"""
        if not self.templates:
            return None, 0.0
        glyphs = self.segment(bgr, rect)
        if not glyphs or len(glyphs) > 5:
            return None, 0.0
        digits, worst = [], 1.0
        for g in glyphs:
            v = _normalize(g)
            best_d, best_s = -1, -1.0
            for d, t in self.templates:
                sc = float(np.dot(v, t))
                if sc > best_s:
                    best_d, best_s = d, sc
            digits.append(str(best_d))
            worst = min(worst, best_s)
        return int("".join(digits)), worst

    def read(self, bgr: np.ndarray, rect: Tuple[int, int, int, int]) -> Optional[int]:
        v, worst = self.read_with_conf(bgr, rect)
        return v if v is not None and worst >= MATCH_MIN else None

    def digits_known(self) -> set:
        return {d for d, _ in self.templates}

    def learn(self, bgr: np.ndarray, rect: Tuple[int, int, int, int], value: int, max_per_digit: int = 4) -> int:
        """自学习：用已知读数（来自 OCR）给切出的字符打标签，补充到模板库（每个数字最多 max_per_digit 个样本）。
        返回新增模板数。"""
        label = str(value)
        glyphs = self.segment(bgr, rect)
        if len(glyphs) != len(label):
            return 0
        counts = {}
        for d, _ in self.templates:
            counts[d] = counts.get(d, 0) + 1
        added = 0
        os.makedirs(self.tpl_dir, exist_ok=True)
        for i, (ch, g) in enumerate(zip(label, glyphs)):
            d = int(ch)
            if counts.get(d, 0) >= max_per_digit:
                continue
            cv2.imwrite(os.path.join(self.tpl_dir, f"{d}_auto{int(time.time() * 1000)}_{i}.png"), g)
            self.templates.append((d, _normalize(g)))
            counts[d] = counts.get(d, 0) + 1
            added += 1
        return added
