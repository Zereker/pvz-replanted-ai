#!/usr/bin/env python3
"""
阳光数识别标定工具（只截图，不点击）。在战斗界面、阳光数清晰可见时运行：

1) 预览：
     python src/calibrate_sun.py
   阳光数字区域由画面锚点自动计算（layout.py）。输出 src/logs/sun_calib/full.png（红框为该区域）、
   roi.png、glyph_<i>.png（切出的字符），并打印当前读数
2) 切出的字符个数和画面上的阳光数位数一致后，告诉脚本画面上的数值，保存为模板：
     python src/calibrate_sun.py --label 150
   在不同阳光数下重复几次，直到 0~9 每个数字都至少有一个样本。

也可以用 --image 指定一张已保存的原始截图（例如 src/logs/raw/ 下的文件）代替实时截图。
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from layout import SUN_ROI, Layout  # noqa: E402
from sun_reader import SunReader  # noqa: E402

DIGIT_DIR = os.path.join(BASE_DIR, "templates", "digits")
OUT_DIR = os.path.join(SRC_DIR, "logs", "sun_calib")


def grab_window() -> np.ndarray:
    import mss
    from detect_window import find_pvz_window

    win = find_pvz_window()
    if not win:
        sys.exit("⚠️  未找到 PvZ 窗口，请先进入战斗界面，或用 --image 指定截图")
    factory = getattr(mss, "MSS", None) or mss.mss
    with factory() as sct:
        mon = {"left": win["x"], "top": win["y"], "width": win["w"], "height": win["h"]}
        return cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)


def main():
    ap = argparse.ArgumentParser(description="阳光数识别标定")
    ap.add_argument("--image", help="用已保存的截图代替实时截图")
    ap.add_argument("--label", help="当前画面上的阳光数，切出的字符按此保存为模板")
    args = ap.parse_args()

    os.makedirs(DIGIT_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            sys.exit(f"⚠️  无法读取图片: {args.image}")
    else:
        bgr = grab_window()

    layout = Layout()
    if not layout.locate(bgr):
        sys.exit(f"⚠️  画面中找不到顶部卡槽栏（锚点匹配度 {layout.score:.2f}），请在选卡页或战斗中运行")
    rect = layout.rect(SUN_ROI)
    reader = SunReader(DIGIT_DIR)
    full = bgr.copy()
    cv2.rectangle(full, rect[:2], rect[2:], (0, 0, 255), 3)
    cv2.imwrite(os.path.join(OUT_DIR, "full.png"), full)
    cv2.imwrite(os.path.join(OUT_DIR, "roi.png"), reader.crop(bgr, rect))
    for old in os.listdir(OUT_DIR):
        if old.startswith("glyph_"):
            os.remove(os.path.join(OUT_DIR, old))
    glyphs = reader.segment(bgr, rect)
    for i, g in enumerate(glyphs):
        cv2.imwrite(os.path.join(OUT_DIR, f"glyph_{i}.png"), g)
    print(f"📐 锚点缩放 {layout.s:.3f}，阳光区域 {rect}，切出 {len(glyphs)} 个字符，调试图在 {OUT_DIR}")

    if args.label is not None:
        label = args.label.strip()
        if not label.isdigit():
            sys.exit("⚠️  --label 只能是数字")
        if len(label) != len(glyphs):
            sys.exit(f"⚠️  数值 {label} 有 {len(label)} 位，但切出了 {len(glyphs)} 个字符，请检查 {OUT_DIR}/full.png")
        stamp = int(time.time() * 1000)
        for i, (d, g) in enumerate(zip(label, glyphs)):
            cv2.imwrite(os.path.join(DIGIT_DIR, f"{d}_{stamp}_{i}.png"), g)
        have = sorted({int(f[0]) for f in os.listdir(DIGIT_DIR) if f[0].isdigit() and f.endswith(".png")})
        missing = [d for d in range(10) if d not in have]
        print(f"✅ 已保存 {len(label)} 个模板。已有数字: {have}" + (f"，还缺: {missing}" if missing else "，0~9 已齐全"))
        reader = SunReader(DIGIT_DIR)

    if reader.enabled():
        print(f"☀️  当前读数: {reader.read(bgr, rect)}")


if __name__ == "__main__":
    main()
