#!/usr/bin/env python3
"""
第 0 步：纯只读窗口检测工具（不移动/不点击鼠标）
使用 macOS Quartz API 实时获取 PvZ Replanted 窗口的 (x, y, w, h) 逻辑坐标。
"""
import Quartz


def _is_pvz(owner: str, name: str) -> bool:
    # 未授予屏幕录制权限或窗口刚创建时 kCGWindowName 为空，所以也按进程名匹配
    return "PvZ" in owner or "PvZ" in name or "Plants vs. Zombies" in owner


def find_pvz_window():
    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
    best = None
    for win in windows:
        owner = str(win.get("kCGWindowOwnerName", ""))
        name = str(win.get("kCGWindowName", "") or "")
        bounds = win.get("kCGWindowBounds", {})
        w = int(bounds.get("Width", 0))
        h = int(bounds.get("Height", 0))
        # layer 0 才是普通应用窗口（菜单栏图标等在更高 layer）
        if _is_pvz(owner, name) and int(win.get("kCGWindowLayer", 0)) == 0 and w >= 400 and h >= 300:
            if best is None or w * h > best["w"] * best["h"]:
                best = {
                    "owner": owner,
                    "name": name,
                    "x": int(bounds.get("X", 0)),
                    "y": int(bounds.get("Y", 0)),
                    "w": w,
                    "h": h,
                    "window_id": int(win.get("kCGWindowNumber", 0)),
                }
    return best


def is_frontmost(window_id: int) -> bool:
    """游戏窗口是否是最前面的普通窗口（未被其他应用遮挡）。
    CGWindowList 按从前到后排序，第一个 layer 0 的窗口就是最前面的应用窗口。"""
    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    for win in Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID):
        if int(win.get("kCGWindowLayer", 0)) == 0:
            b = win.get("kCGWindowBounds", {})
            if int(b.get("Width", 0)) < 50 or int(b.get("Height", 0)) < 50:
                continue  # 跳过极小的辅助窗口
            return int(win.get("kCGWindowNumber", 0)) == window_id
    return False


if __name__ == "__main__":
    info = find_pvz_window()
    if info:
        print("✅ 找到游戏窗口:", info)
    else:
        print("⚠️  当前屏幕上未检测到可见的 PvZ Replanted 窗口（可能未启动或在其他全屏空间）。")


def capture_window(window_id: int):
    """按窗口 ID 直接抓取游戏窗口画面（BGR），即使被其他窗口遮挡也能拿到；失败返回 None。
    用 NominalResolution 得到逻辑像素尺寸（与窗口坐标 1:1）。"""
    import numpy as np
    img = Quartz.CGWindowListCreateImage(
        Quartz.CGRectNull, Quartz.kCGWindowListOptionIncludingWindow, window_id,
        Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageNominalResolution)
    if img is None:
        return None
    w, h = Quartz.CGImageGetWidth(img), Quartz.CGImageGetHeight(img)
    bpr = Quartz.CGImageGetBytesPerRow(img)
    data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(img))
    arr = np.frombuffer(data, dtype=np.uint8).reshape(h, bpr // 4, 4)[:, :w, :3]
    return np.ascontiguousarray(arr)
