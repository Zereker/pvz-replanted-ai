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
    return None


SPEED_RE = re.compile(r"([0-9])\s*[.,:]\s*([0-9])\s*[xX×]")


def read_speed(bgr: np.ndarray) -> Optional[Tuple[float, Tuple[int, int]]]:
    """读取战斗画面右下角的游戏速度（1.0x / 1.5x / 2.0x / 2.5x），返回 (倍速, 速度按钮中心像素坐标)。
    OCR 文字框的左边界会吞进按钮图标的一部分，右边界可靠：按钮中心 ≈ 右边界 - 2.4 × 文字框高度
    （1440x900 实测：文字框 x 1339~1411、高 37，按钮中心 x 1322）。"""
    h, w = bgr.shape[:2]
    x0, y0 = int(w * 0.75), int(h * 0.82)
    roi = bgr[y0:, x0:]
    if roi.size == 0:
        return None
    k = 2.0 * 900.0 / h
    big = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    for text, _, (bx1, by1, bx2, by2) in read_text(big):
        m = SPEED_RE.search(text.replace(" ", ""))
        if not m:
            continue
        whole = "2" if m.group(1) == "7" else m.group(1)  # 2.5x 是红色字，"2" 常被认成 "7"
        speed = float(f"{whole}.{m.group(2)}")
        if speed not in (1.0, 1.5, 2.0, 2.5):
            continue
        tx2, th = bx2 / k, (by2 - by1) / k
        cy = (by1 + by2) / 2 / k
        bx = x0 + tx2 - 2.4 * th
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
