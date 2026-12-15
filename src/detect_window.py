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
                    "pid": int(win.get("kCGWindowOwnerPID", 0)),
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


def fit_window_onscreen(win: dict, sw: int, sh: int, top: int = 25) -> bool:
    """窗口超出屏幕时，用辅助功能接口把它整体挪回屏幕内（只移动、不改大小：改大小会触发游戏的分辨率确认框）。
    窗口本身比屏幕大时挪不全，尽量让左上角对齐（卡槽栏、草坪大部分在左侧）。成功返回 True。
    需要"辅助功能"权限（与鼠标控制同一个权限）。"""
    try:
        import ApplicationServices as AX
    except ImportError:
        return False
    nx = min(max(0, win["x"]), max(0, sw - win["w"]))
    ny = min(max(top, win["y"]), max(top, sh - win["h"]))
    if (nx, ny) == (win["x"], win["y"]):
        return False
    app = AX.AXUIElementCreateApplication(win["pid"])
    err, wins = AX.AXUIElementCopyAttributeValue(app, AX.kAXWindowsAttribute, None)
    if err or not wins:
        return False
    for w in wins:
        _, pos = AX.AXUIElementCopyAttributeValue(w, AX.kAXPositionAttribute, None)
        _, size = AX.AXUIElementCopyAttributeValue(w, AX.kAXSizeAttribute, None)
        if size is None:
            continue
        ok, sz = AX.AXValueGetValue(size, AX.kAXValueCGSizeType, None)
        if ok and abs(sz.width - win["w"]) <= 2 and abs(sz.height - win["h"]) <= 30:
            pt = AX.AXValueCreate(AX.kAXValueCGPointType, Quartz.CGPointMake(nx, ny))
            return AX.AXUIElementSetAttributeValue(w, AX.kAXPositionAttribute, pt) == 0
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
