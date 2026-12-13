#!/usr/bin/env python3
"""
第 0 步：纯只读窗口检测工具（不移动/不点击鼠标）
使用 macOS Quartz API 实时获取 PvZ Replanted 窗口的 (x, y, w, h) 逻辑坐标。
"""
import Quartz


def find_pvz_window():
    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
    for win in windows:
        owner = str(win.get("kCGWindowOwnerName", ""))
        name = str(win.get("kCGWindowName", ""))
        bounds = win.get("kCGWindowBounds", {})
        w = int(bounds.get("Width", 0))
        h = int(bounds.get("Height", 0))
        if ("PvZ" in owner or "PvZ" in name) and w >= 400 and h >= 300:
            return {
                "owner": owner,
                "name": name,
                "x": int(bounds.get("X", 0)),
                "y": int(bounds.get("Y", 0)),
                "w": w,
                "h": h,
                "window_id": int(win.get("kCGWindowNumber", 0)),
            }
    return None


if __name__ == "__main__":
    info = find_pvz_window()
    if info:
        print("✅ 找到游戏窗口:", info)
    else:
        print("⚠️  当前屏幕上未检测到可见的 PvZ Replanted 窗口（可能未启动或在其他全屏空间）。")
