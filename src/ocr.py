#!/usr/bin/env python3
"""
本地文字识别（RapidOCR：PaddleOCR 的 ONNX 小模型，非大语言模型，离线运行，中英文均可）。

用途：
  - 读取战斗画面右下角的关卡号「关卡 X-Y」
  - 读取对话框/按钮文字（如"继续游戏？""再次尝试"），作为界面识别的补充
"""
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

_ocr = None


def _engine():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def read_text(bgr: np.ndarray) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
    """返回 [(文字, 置信度, 外接框 x1, y1, x2, y2)]，坐标为输入图像内坐标"""
    if bgr is None or bgr.size == 0:
        return []
    res, _ = _engine()(bgr)
    out = []
    for box, text, score in res or []:
        pts = np.array(box, dtype=np.float32)
        out.append((str(text), float(score),
                    (int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max()))))
    return out


LEVEL_RE = re.compile(r"([1-6])\s*[-–—~]\s*(10|[1-9])")


def parse_level(text: str) -> Optional[Tuple[int, int]]:
    m = LEVEL_RE.search(text.replace(" ", ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _yellow_text(bgr: np.ndarray, k: float) -> np.ndarray:
    big = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([10, 60, 150]), np.array([40, 255, 255]))
    return cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2BGR)  # 白底黑字


def read_level(bgr: np.ndarray) -> Optional[Tuple[int, int]]:
    """读取战斗画面右下角「关卡 X-Y」。关卡号是带描边的黄色花体字，字距很紧（1-1 会被认成 H 或丢字），
    所以分两步：先在右下角找到"关卡"字样的位置，再只裁出它附近放大 4 倍识别。返回 (场景, 关) 或 None。"""
    h, w = bgr.shape[:2]
    x0, y0 = int(w * 0.55), int(h * 0.88)
    roi = bgr[y0:, x0:]
    if roi.size == 0:
        return None
    k1 = 2.0 * 900.0 / h
    for text, _, (bx1, by1, bx2, by2) in read_text(_yellow_text(roi, k1)):
        if "关" not in text and "卡" not in text:
            continue
        hit = parse_level(text)
        if hit:
            return hit
        # 第二步：按"关卡"文字框裁出原图小块（向右多留出两位数字的宽度），放大 4 倍再识别
        bh = (by2 - by1) / k1
        cx1 = max(0, int(bx1 / k1 - bh * 0.3))
        cx2 = min(roi.shape[1], int(bx2 / k1 + bh * 1.5))
        cy1 = max(0, int(by1 / k1 - bh * 0.4))
        cy2 = min(roi.shape[0], int(by2 / k1 + bh * 0.4))
        k2 = 4.0 * 900.0 / h
        small = _yellow_text(roi[cy1:cy2, cx1:cx2], k2)
        small = cv2.copyMakeBorder(small, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        texts = read_text(small)
        joined = "".join(t for t, _, _ in sorted(texts, key=lambda x: x[2][0]))
        hit = parse_level(joined)
        if hit:
            return hit
        # 第三步：花体"1"常和"卡"粘连被吞掉（"关卡-4"）。跳过"关卡"两个字，只裁数字部分，
        # 换几个起点和放大倍数识别，多数一致才采信（读错关卡比读不出更糟）
        votes: dict = {}
        for off in (1.6, 1.7, 1.8):
            dx1 = int(bx1 / k1 + bh * off)
            dx2 = min(roi.shape[1], int(bx2 / k1 + bh * 0.8))
            if dx2 - dx1 < bh:
                continue
            for k in (3.0, 4.0):
                digits = _yellow_text(roi[cy1:cy2, dx1:dx2], k * 900.0 / h)
                digits = cv2.copyMakeBorder(digits, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                for t, _, _ in read_text(digits):
                    m = re.fullmatch(r"([1-6])[-–—~](10|[1-9])", t.replace(" ", ""))
                    if m:
                        key = (int(m.group(1)), int(m.group(2)))
                        votes[key] = votes.get(key, 0) + 1
        if votes:
            best, n = max(votes.items(), key=lambda kv: kv[1])
            if n >= 2 and n > sum(votes.values()) - n:
                return best
    return None


SPEED_RE = re.compile(r"([0-9])\s*[.,:]\s*([0-9])\s*[xX×]")


def read_speed(bgr: np.ndarray) -> Optional[Tuple[float, Tuple[int, int]]]:
    """读取战斗画面右下角的游戏速度（1.0x / 1.5x / 2.0x / 2.5x），返回 (倍速, 速度按钮中心像素坐标)。
    OCR 文字框的左边界有时吞进按钮图标、高度也随字色变化（白字 37、红字 25），只有右边界稳定（1408~1411）：
    按钮中心 = 右边界 - 89 像素（1440x900 实测，按画面高度缩放；1.0x 与 2.5x 两档都验证过）。"""
    h, w = bgr.shape[:2]
    x0, y0 = int(w * 0.75), int(h * 0.82)
    roi = bgr[y0:, x0:]
    if roi.size == 0:
        return None
    k = 2.0 * 900.0 / h
    big = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    boxes = read_text(big)
    # "1.0x" 有时被拆成 "1.0" 和 "X" 两个框：把紧挨在右边、同一行的 "x" 框并进来
    merged = []
    for text, sc, (bx1, by1, bx2, by2) in boxes:
        t = text.replace(" ", "")
        if re.fullmatch(r"[0-9][.,:][0-9]", t):
            for t2, _, (cx1, cy1, cx2, cy2) in boxes:
                bh = by2 - by1
                if t2.strip() in ("x", "X", "×") and -bh * 0.5 <= cx1 - bx2 < bh * 1.5 and abs((cy1 + cy2) - (by1 + by2)) < bh:
                    t, bx2 = t + "x", cx2
                    break
        merged.append((t, sc, (bx1, by1, bx2, by2)))
    for text, _, (bx1, by1, bx2, by2) in merged:
        m = SPEED_RE.search(text.replace(" ", ""))
        if not m:
            continue
        whole = m.group(1)
        if whole == "7":
            # 花体字的 "1" 和红色的 "2" 都常被认成 "7"：按字色区分——只有 2.5x 是红字，其余档位是白字
            tx1, ty1, tx2, ty2 = [int(v / k) for v in (bx1, by1, bx2, by2)]
            patch = roi[max(0, ty1):ty2, max(0, tx1):tx2]
            red = 0.0
            if patch.size:
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                red = float(np.mean(((hsv[:, :, 0] < 10) | (hsv[:, :, 0] > 170)) & (hsv[:, :, 1] > 120)
                                    & (hsv[:, :, 2] > 120)))
            whole = "2" if red > 0.05 else "1"
        speed = float(f"{whole}.{m.group(2)}")
        if speed not in (1.0, 1.5, 2.0, 2.5):
            continue
        tx2 = bx2 / k
        cy = (by1 + by2) / 2 / k
        bx = x0 + tx2 - 89.0 * h / 900.0
        return speed, (int(bx), int(y0 + cy))
    return None


def read_number(bgr: np.ndarray, height: int = 64) -> Optional[int]:
    """读取一小块区域里的整数（如阳光数）。先放大到约 height 像素高并加边框，提升小字识别率。"""
    if bgr is None or bgr.size == 0:
        return None
    k = height / bgr.shape[0]
    img = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    for text, score, _ in read_text(img):
        digits = re.sub(r"[^0-9]", "", text.replace("O", "0").replace("o", "0"))
        if digits and score > 0.6:
            return int(digits)
    return None


# 非战斗界面上可以安全点击推进的按钮文字（按优先级）。"返回"用于关掉误开的模仿者选种弹窗
BUTTON_WORDS = ["再次尝试", "下一关", "继续", "点击开始", "开始冒险", "冒险", "确定", "返回"]  # 主菜单石碑上"开始/冒险"分两行


def find_button(bgr: np.ndarray) -> Optional[Tuple[str, Tuple[int, int]]]:
    """OCR 全屏找推进按钮，返回 (按钮文字, 中心像素坐标)。缩到 900 高识别，坐标换回原图"""
    h = bgr.shape[0]
    k = min(1.0, 900.0 / h)
    small = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else bgr
    texts = [(t.replace(" ", ""), s, b) for t, s, b in read_text(small) if s >= 0.7]
    for word in BUTTON_WORDS:
        for t, _, (x1, y1, x2, y2) in texts:
            # 按钮文字很短；长句里带这些字（如说明文字）不算
            if word in t and len(t) <= len(word) + 2:
                return word, (int((x1 + x2) / 2 / k), int((y1 + y2) / 2 / k))
    return None
