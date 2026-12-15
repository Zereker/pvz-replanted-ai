#!/usr/bin/env python3
"""
PvZ Replanted V3 无人值守主运行器（Perception -> Strategy -> Action -> Telemetry）
急停：鼠标甩到屏幕左上角，或按 Ctrl + C
"""
import json
import os
import sys
import subprocess
import time
import cv2
import mss
import numpy as np
import pyautogui

V3_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V3_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, V3_DIR)

from detect_window import capture_window, find_pvz_window, fit_window_onscreen, is_frontmost
from layout import BANK_STRIP, CONFIRM_YES, LETS_ROCK
from levels import level_info
from ocr import find_button, read_level, read_speed
from perception import PerceptionEngine
from strategy import CHOOSER_ROLES, StrategyEngine, deck_for
from telemetry import TelemetryLogger
from ai_brain import AIBrain

TARGET_SPEED = float(os.environ.get("PVZ_SPEED", "2.5"))  # 游戏内倍速档位：1.0 / 1.5 / 2.0 / 2.5

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01
DEBUG_FRAMES = open(os.environ["PVZ_DEBUG_FRAMES"], "a") if os.environ.get("PVZ_DEBUG_FRAMES") else None
_dbg_last = [time.time()]
from concurrent.futures import ThreadPoolExecutor
ocr_pool = ThreadPoolExecutor(max_workers=1)
USE_SPACE = os.environ.get("PVZ_SPACE_SUN", "1") == "1"
space_state = {"t": 0.0}  # 上次按空格的时间
SUN_HOVER = float(os.environ.get("PVZ_SUN_HOVER", "0.06"))
sun_probe = []  # 本帧点过的已落地阳光位置，下一帧检查是否还在（统计点击命中率）

TMP_SHOT = os.path.join(V3_DIR, "_v3_shot.png")

def on_screen(x: int, y: int) -> bool:
    sw, sh = pyautogui.size()
    return 0 < x < sw - 1 and 0 < y < sh - 1  # 也避开四角：鼠标到角落会触发急停


def real_click(x: int, y: int, hold: float = 0.05, hover: float = 0.08) -> bool:
    """游戏对"鼠标刚移过来就按下"常不响应（只当作悬停），所以先移过去停一下再按。
    目标在屏幕外（窗口部分超出屏幕）时不点，返回 False"""
    if not on_screen(x, y):
        print(f"🚫 点击目标 ({x},{y}) 在屏幕外，跳过", flush=True)
        return False
    pyautogui.moveTo(x, y)
    if hover > 0:
        time.sleep(hover)
    pyautogui.mouseDown()
    time.sleep(hold)
    pyautogui.mouseUp()
    return True


def acquire_single_instance_lock():
    """同一时间只允许一个 runner 控制鼠标：两个 bot 同时操作游戏会互相干扰，结果也不可信"""
    import fcntl
    os.makedirs(os.path.join(V3_DIR, "logs"), exist_ok=True)
    f = open(os.path.join(V3_DIR, "logs", "runner.lock"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("⚠️  已有另一个 runner 在运行，本进程退出（先停止旧进程）", flush=True)
        sys.exit(1)
    f.write(str(os.getpid()))
    f.flush()
    return f  # 保持文件打开，进程退出时自动释放锁


_RUNNER_LOCK = None


def main():
    global _RUNNER_LOCK
    _RUNNER_LOCK = acquire_single_instance_lock()
    perception = PerceptionEngine(rows=6, cols=9)
    strategy = StrategyEngine()
    telemetry = TelemetryLogger(os.path.join(V3_DIR, "logs"))
    brain = AIBrain(os.path.join(V3_DIR, ".env"))
    last_plant_time = 0.0
    last_ai_time = 0.0
    stuck_select_count = 0
    slots_classified = False
    was_in_battle = False
    round_reviewed = False   # 本局是否已复盘过（每局只复盘一次，防止重复调用 Gemini）
    non_battle_ticks = 0     # 连续非战斗帧数，用于过滤战斗中单帧误判
    slot_future = None       # 后台认卡请求
    last_identify = 0.0      # 上次用卡牌图库识别卡槽的时间
    round_stats = None       # 本局统计：开始时间、种植/收集次数；None 表示当前不在一局中
    round_recorded = False   # 本局胜负是否已记录
    battle_setup_done = False  # 本局是否已完成开局设置（关卡号、倍速）
    last_setup_try = 0.0
    setup_job = None  # 后台 OCR 任务（关卡号 + 倍速）
    last_offscreen_warn = 0.0
    last_sun = None
    t_capture = time.time()

    slot_votes = {}  # 卡槽 -> {选卡网格坐标: 票数}

    def vote_slots(bar, weight: int = 1):
        """卡槽识别投票：每次识别给对应格子投票，取得票最多的结果。选卡动画中、战斗中卡片变暗时偶尔认错，
        多次识别后会被纠正（旧做法"认出就不再覆盖"会把早期的错误锁死）"""
        for i, rc in enumerate(bar):
            if rc is not None:
                slot_votes.setdefault(i, {})
                slot_votes[i][rc] = slot_votes[i].get(rc, 0) + weight
        cards = {i: max(v, key=v.get) for i, v in slot_votes.items()}
        roles = {i: CHOOSER_ROLES.get(rc, "attacker") for i, rc in cards.items()}
        changed = roles != strategy.slot_roles or cards != strategy.slot_cards
        strategy.set_slot_roles(roles)
        strategy.slot_cards = cards
        return changed, roles

    def end_round(result: str):
        nonlocal round_stats, round_recorded
        if round_recorded or round_stats is None:
            return
        dur = round(time.time() - round_stats["start"], 1)
        telemetry.log_round(result, level=round_stats["level"], speed=strategy.speed, duration_s=dur,
                            plants=round_stats["plants"], collects=round_stats["collects"],
                            sun_gained=round_stats["sun_gained"], sun_probe=round_stats.get("probe"),
                            sun_probe_miss=round_stats.get("probe_miss"))
        print(f"{'🏆 本局胜利' if result == 'win' else '💀 本局失败'}（{round_stats['level'] or '关卡未知'}）：用时 {dur}s，"
              f"种植 {round_stats['plants']} 次，点击阳光 {round_stats['collects']} 次，实际收到约 {round_stats['sun_gained']} 个", flush=True)
        round_recorded = True
        round_stats = None
    last_activate = 0.0

    print("=" * 62)
    print("  🧠 PvZ Replanted V4（本地小脑 + Gemini Flash AI 大脑）已启动！")
    print("  🤖 AI 大脑状态:", "已启用" if brain.enabled() else "未配置")
    print("  📁 日志与快照目录:", os.path.join(V3_DIR, "logs"))
    print("  🛑 急停：鼠标甩到屏幕左上角，或按 Ctrl + C")
    print("=" * 62, flush=True)

    sct = mss.MSS()

    try:
        while True:
            win = find_pvz_window()
            if not win:
                print("🚀 未检测到游戏窗口，自动启动 PvZ Replanted...", flush=True)
                subprocess.run(["open", "-a", "PvZ Replanted"], check=False)
                time.sleep(5.0)
                continue
            sw, sh = pyautogui.size()
            if (win["x"] < 0 or win["y"] < 0 or win["x"] + win["w"] > sw or win["y"] + win["h"] > sh) \
                    and time.time() - last_offscreen_warn > 5:
                # 窗口（部分）超出屏幕：先尝试整体挪回屏幕内（只移动不改大小，改大小游戏会弹分辨率确认框）。
                # 挪不了也照常运行：所有位置都从当前窗口和画面算出，只是屏幕外的点击目标会被跳过
                last_offscreen_warn = time.time()
                if fit_window_onscreen(win, sw, sh):
                    print(f"🪟 游戏窗口 {win['w']}x{win['h']}@({win['x']},{win['y']}) 超出屏幕，已挪回屏幕内", flush=True)
                    time.sleep(0.5)
                    continue
                print(f"⚠️  游戏窗口 {win['w']}x{win['h']}@({win['x']},{win['y']}) 超出屏幕 {sw}x{sh} 且无法挪动，"
                      f"屏幕外的按钮/格子点不到（建议全屏）", flush=True)

            # 按窗口 ID 抓图：即使游戏被其他窗口挡住也能看到画面（感知永不中断，游戏结束/胜利都能察觉）
            t_capture = time.time()
            bgr = capture_window(win["window_id"])
            if bgr is None:
                try:
                    mon = {"left": win["x"], "top": win["y"], "width": win["w"], "height": win["h"]}
                    bgr = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
                except Exception:
                    time.sleep(0.3)
                    continue

            # 点击必须作用在游戏上：游戏不在最前面时先切回，本轮只感知、记录，不点击
            front = is_frontmost(win["window_id"])
            if not front and time.time() - last_activate > 1.5:
                print("🪟 游戏窗口不在最前面，切回游戏（本轮只感知不点击）", flush=True)
                subprocess.run(["osascript", "-e", 'tell application "PvZ Replanted" to activate'], check=False)
                last_activate = time.time()

            h, w = bgr.shape[:2]
            scale_x, scale_y = w / win["w"], h / win["h"]

            def to_logic(px: int, py: int):
                return win["x"] + int(px / scale_x), win["y"] + int(py / scale_y)

            state = perception.perceive(bgr)

            # 刚进入战斗时，调 1 次 Gemini Flash 识别顶部 10 张卡的角色标签
            if state.screen == "IN_BATTLE":
                was_in_battle = True
                round_reviewed = False
                non_battle_ticks = 0
                if round_stats is None:
                    round_stats = {"start": time.time(), "plants": 0, "collects": 0, "sun_gained": 0, "level": None,
                                   "speed_clicks": 0, "level_tries": 0,
                                   "probe": 0, "probe_miss": 0}
                    last_sun = None
                    round_recorded = False
                    battle_setup_done = False
                    setup_job = None  # 上一局没跑完的 OCR 结果作废
                    strategy.reset_round()
                # 开局设置（每局一次，失败则下一帧重试）：读关卡号、把游戏调到目标倍速
                # 设置完成后仍每 10 秒复查一次倍速：失焦暂停/恢复后游戏会把倍速重置为 1.0x
                # OCR（关卡号约 0.3~1.5 秒、倍速约 0.2 秒）放到后台线程，主循环不等它：
                # 2.5 倍速下主循环每慢 1 秒，游戏里就过去 2.5 秒
                if setup_job is None and time.time() - last_setup_try > (10.0 if battle_setup_done else 2.0):
                    last_setup_try = time.time()
                    want_level = round_stats["level"] is None and round_stats["level_tries"] < 10
                    frame = bgr.copy()
                    setup_job = ocr_pool.submit(lambda f=frame, wl=want_level: (read_level(f) if wl else None, read_speed(f), wl))
                if setup_job is not None and setup_job.done():
                    lv, sp, tried_level = setup_job.result()
                    setup_job = None
                    if tried_level and round_stats["level"] is None:
                        round_stats["level_tries"] += 1
                        if lv is None and round_stats["level_tries"] >= 10 and strategy.level is not None:
                            # 连续 10 次读不出：沿用上一局通关后推断的下一关
                            lv = (strategy.level.area, strategy.level.sub)
                            print("🗺️  关卡号读不出，按上一局通关顺序推断", flush=True)
                        if lv:
                            round_stats["level"] = f"{lv[0]}-{lv[1]}"
                            strategy.level = level_info(*lv)
                            li = strategy.level
                            print(f"🗺️  关卡 {li.name}：{li.scene}{'（夜）' if li.night else ''} {li.rows} 行"
                                  f"{'，特殊关 ' + li.special if li.special else ''}", flush=True)
                    if sp:
                        strategy.speed = sp[0]  # 策略的时间换算始终用实际读到的倍速
                    speed_ok = sp is not None and abs(sp[0] - TARGET_SPEED) <= 0.01
                    if sp and not speed_ok and front and round_stats["speed_clicks"] < 8:
                        # 游戏对"鼠标刚移过来的第一次点击"不响应（只算悬停）：先移过去停 0.2 秒再点，每次升一档
                        lx, ly = to_logic(*sp[1])
                        real_click(lx, ly, 0.05, hover=0.2)
                        round_stats["speed_clicks"] += 1
                        print(f"⏩ 游戏倍速 {sp[0]}x -> 目标 {TARGET_SPEED}x（第 {round_stats['speed_clicks']} 次）", flush=True)
                        last_setup_try = time.time() - 1.4  # 尽快复读
                    # 调到目标档（或已尝试 8 次），且关卡号已读到或已放弃：本局设置完成
                    level_done = round_stats["level"] is not None or round_stats["level_tries"] >= 10
                    battle_setup_done = level_done and sp is not None \
                        and (speed_ok or round_stats["speed_clicks"] >= 8)
                # 用卡牌图库补认还没认出的卡槽（开局 + 每 5 秒一次）。已认出的不覆盖：
                # 选卡页上的卡片是亮的、最准；战斗中冷却变灰的卡偶尔会被认错
                if not slots_classified or time.time() - last_identify > 5.0:
                    last_identify = time.time()
                    bar = perception.identify_bar_cards(bgr)
                    changed, roles = vote_slots(bar, 1)
                    if changed:
                        print(f"🃏 卡槽识别(战斗中投票): {bar} -> 角色 {roles}", flush=True)
                    if not slots_classified:
                        slots_classified = True
                        stuck_select_count = 0
                        if not roles and brain.enabled():
                            # 图库认不出时才退回 Gemini：后台认卡，结果返回前策略层暂停种植
                            print("🧠 图库未能识别卡槽，后台呼叫 Gemini AI 识别...", flush=True)
                            slot_future = brain.submit(brain.classify_slots, bgr.copy(), perception.layout.rect(BANK_STRIP))
                            strategy.roles_pending = True
            else:
                non_battle_ticks += 1
            if slot_future is not None and slot_future.done():
                roles = slot_future.result()  # classify_slots 内部已吞掉异常，失败时返回 {}
                strategy.set_slot_roles(roles)
                strategy.roles_pending = False
                slot_future = None
                print("🧠 AI 认卡完成:" if roles else "⚠️  AI 认卡失败，按默认角色种植", roles, flush=True)
            if state.screen in ("PLANT_SELECT", "LEVEL_SELECT", "MAIN_MENU", "OTHER_UI"):
                # 连续 3 帧以上不在战斗才算对局结束，避免 HUD 被遮挡的单帧误判触发复盘
                if (was_in_battle and state.screen == "OTHER_UI" and non_battle_ticks >= 3
                        and not round_reviewed and brain.enabled() and float(bgr.mean()) > 18.0):
                    print("📝 检测到对局结束，后台呼叫 Gemini AI 自动复盘本局经验...", flush=True)
                    brain.submit(brain.learn_from_round, bgr.copy(), "刚从战斗界面退出，可能是过关或失败")
                    round_reviewed = True
                    was_in_battle = False
                if state.screen in ("PLANT_SELECT", "LEVEL_SELECT", "MAIN_MENU"):
                    slots_classified = False
                    was_in_battle = False
                    slot_future = None
                    strategy.roles_pending = False
                    if state.screen != "PLANT_SELECT":
                        strategy.set_slot_roles({})  # 下一局可能换了卡组，旧角色作废（选卡页会重新设定）
                        strategy.slot_cards = {}
                        slot_votes.clear()

            if not front:
                if state.screen == "GAME_OVER":
                    end_round("lose")
                time.sleep(0.3)
                continue

            # 先把场上的阳光一次点完（每次点击几十毫秒），再做种植决策：捡阳光不和种植抢同一帧
            if state.screen == "IN_BATTLE" and round_stats is not None and sun_probe:
                # 上一轮点过的已落地阳光，这一帧还在原地 = 点击没生效
                tol = perception.layout.length(15)
                for x, y in sun_probe:
                    round_stats["probe"] += 1
                    if any(abs(d.px - x) <= tol and abs(d.py - y) <= tol for d in state.drops):
                        round_stats["probe_miss"] += 1
                sun_probe.clear()
                if round_stats["probe"] // 10 != round_stats.get("_lp", 0):
                    round_stats["_lp"] = round_stats["probe"] // 10
                    print(f"☀️  已落地阳光点击 {round_stats['probe']} 次，未生效 {round_stats['probe_miss']} 次", flush=True)
            # 空格键一次收走场上全部阳光（Replanted 快捷键，含下落中的）。不依赖阳光检测（黄色检测会把向日葵等误判成阳光），
            # 战斗中每 0.4 秒按一次；关掉（PVZ_SPACE_SUN=0）时退回鼠标逐个点击
            fallback = [] if USE_SPACE else list(state.drops)
            if USE_SPACE and state.screen == "IN_BATTLE" and time.time() - space_state["t"] >= 0.4:
                pyautogui.keyDown("space")   # 和点击一样，按下后停一下：瞬时按放游戏可能收不到
                time.sleep(0.03)
                pyautogui.keyUp("space")
                space_state["t"] = time.time()
            if state.screen == "IN_BATTLE" and fallback:
                clicked = 0
                for d in sorted(fallback, key=lambda d: not d.settled):
                    if strategy._is_recent(d.px, d.py, state.timestamp):
                        continue
                    lead = 0 if d.settled else min(d.vy * (time.time() - t_capture + 0.03), 200.0 * scale_y)
                    lx, ly = to_logic(d.px, int(d.py + lead))
                    # 游戏对"鼠标刚移过来就按下"常不响应（同调速按钮），先停一下
                    real_click(lx, ly, 0.03, hover=SUN_HOVER)
                    if d.settled and round_stats is not None:
                        sun_probe.append((d.px, d.py))
                    strategy.recent_clicks.append((state.timestamp, d.px, d.py))
                    clicked += 1
                    if clicked >= 6:
                        break
                if round_stats is not None:
                    round_stats["collects"] += clicked
            # 收集率统计：阳光数上涨（按 25 一个折算）
            if state.screen == "IN_BATTLE" and state.sun is not None and round_stats is not None:
                if last_sun is not None and state.sun > last_sun:
                    round_stats["sun_gained"] += (state.sun - last_sun) // 25
                last_sun = state.sun

            action = strategy.decide(state)
            if DEBUG_FRAMES and state.screen == "IN_BATTLE":
                _now = time.time()
                DEBUG_FRAMES.write(json.dumps({
                    "t": round(_now, 2), "dt": round(_now - _dbg_last[0], 3), "sun": state.sun,
                    "drops": [(d.px, d.py, int(d.settled)) for d in state.drops],
                    "zombies": state.zombies, "act": action.kind, "why": action.reason,
                    "speed": strategy.speed}, ensure_ascii=False) + "\n")
                DEBUG_FRAMES.flush()
                _dbg_last[0] = _now

            if action.kind != "NOOP":
                telemetry.log_event(state, action.kind, action.reason)
                overlay = perception.render_overlay(bgr, state)
                telemetry.maybe_save_snapshot(state, overlay, raw=bgr)

            if action.kind == "CLICK_MAIN_START":
                hit = perception.screen_hit
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    print(f"🏠 {action.reason}", flush=True)
                    real_click(lx, ly)
                    time.sleep(1.5)

            elif action.kind == "CLICK_LEVEL_START":
                hit = perception.screen_hit
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    print(f"🗺️  {action.reason}", flush=True)
                    real_click(lx, ly, 0.06)
                    time.sleep(1.5)

            elif action.kind == "CLICK_TRY_AGAIN":
                print(f"💀 {action.reason}", flush=True)
                end_round("lose")
                if brain.enabled() and not round_reviewed:
                    brain.submit(brain.learn_from_round, bgr.copy(), "本局游戏结束失败，请总结选卡或布阵教训")
                round_reviewed = True
                hit = perception.screen_hit
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    real_click(lx, ly, 0.08)
                slots_classified = False
                was_in_battle = False
                time.sleep(2.0)

            elif action.kind == "CLICK_CONTINUE_GAME":
                hit = perception.screen_hit
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    print(f"▶️  {action.reason}", flush=True)
                    real_click(lx, ly)
                    time.sleep(1.5)

            elif action.kind == "CLICK_RESUME":
                hit = perception.screen_hit
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    print(f"⏸️  {action.reason}", flush=True)
                    real_click(lx, ly)
                    if round_stats is not None:
                        battle_setup_done = False          # 恢复后倍速回到 1.0x，马上重新调速
                        round_stats["speed_clicks"] = 0
                    time.sleep(0.8)

            elif action.kind == "AUTO_SELECT_CARDS":
                stuck_select_count += 1
                if stuck_select_count >= 2 and brain.enabled() and (time.time() - last_ai_time > 8.0):
                    print("🧠 选卡页连续卡住，呼叫 Gemini AI 大脑看图脱困...", flush=True)
                    last_ai_time = time.time()
                    ai_res = brain.analyze_and_unstuck(bgr, "选卡页连续卡住，可能有警告弹窗或未选满卡")
                    print("🧠 AI 决策:", ai_res, flush=True)
                    if ai_res.get("action") == "CLICK":
                        lx, ly = to_logic(int(w * float(ai_res["rx"])), int(h * float(ai_res["ry"])))
                        real_click(lx, ly, 0.08)
                        time.sleep(1.2)
                        continue
                print(f"🃏 {action.reason}", flush=True)
                # 先确保游戏窗口处于前台激活状态，防止点击被吞
                subprocess.run(["osascript", "-e", 'tell application "PvZ Replanted" to activate'], check=False)
                time.sleep(0.25)
                # 先清空顶部卡槽栏（点第 1 格，后面的卡会依次左移），保证"选卡顺序 = 卡槽顺序"
                sx0, sy0 = perception.slot_px(0)
                lx, ly = to_logic(sx0, sy0)
                for _ in range(10):
                    real_click(lx, ly, 0.04)
                    time.sleep(0.15)
                time.sleep(0.4)
                # 优先由 Gemini AI 看右侧僵尸阵容与地形动态选卡，失败则回退默认阵容
                ai_picks = brain.choose_cards(bgr) if brain.enabled() else []
                picks = ai_picks if ai_picks else deck_for(strategy.level)
                for pr, pc in picks:
                    lx, ly = to_logic(*perception.chooser_px(pr, pc))
                    real_click(lx, ly, 0.06)
                    time.sleep(0.18)
                time.sleep(0.8)
                # 选完后重新截图，把顶部卡槽与选卡网格做图像匹配，认出每个卡槽是什么植物
                # （戴夫强制选卡的关卡里，卡槽顺序和点击顺序不一致，不能按点击顺序推断）
                # 等卡片飞入卡槽的动画结束，再识别两次（选卡页上卡片是亮的，每票权重 2）
                slot_votes.clear()
                for _ in range(2):
                    time.sleep(0.8)
                    after = capture_window(win["window_id"])
                    bar = perception.identify_bar_cards(after if after is not None else bgr)
                    _, roles = vote_slots(bar, 2)
                print(f"🃏 卡槽识别: {bar} -> 角色 {roles}", flush=True)
                # 点击底部【躁起来吧！】按钮
                for bx, by in LETS_ROCK:
                    lx, ly = to_logic(*perception.layout.chooser_pt(bx, by))
                    real_click(lx, ly, 0.08)
                    time.sleep(0.3)
                # 兜底：若弹出“不使用水生植物/向日葵”警告框，自动点左侧【是】
                time.sleep(0.4)
                lx, ly = to_logic(*perception.layout.chooser_pt(*CONFIRM_YES))
                real_click(lx, ly, 0.06)
                time.sleep(1.5)

            elif action.kind == "CLICK_CONTINUE":
                # 纯黑加载屏不调 AI，直接等待
                if float(bgr.mean()) < 18.0:
                    time.sleep(1.0)
                    continue
                if brain.enabled() and (time.time() - last_ai_time > 10.0):
                    print("🧠 遇到未知/过渡界面，呼叫 Gemini AI 大脑看图决策...", flush=True)
                    last_ai_time = time.time()
                    ai_res = brain.analyze_and_unstuck(bgr, "处于非战斗未知界面/结算/重试/弹窗")
                    print("🧠 AI 决策:", ai_res, flush=True)
                    if ai_res.get("action") == "CLICK":
                        lx, ly = to_logic(int(w * float(ai_res["rx"])), int(h * float(ai_res["ry"])))
                        real_click(lx, ly, 0.08)
                        time.sleep(1.2)
                        continue
                btn = find_button(bgr)
                if btn:
                    if btn[0] == "再次尝试":
                        end_round("lose")  # 游戏结束弹窗没被识别成 GAME_OVER 时，也要记一局失败
                    lx, ly = to_logic(*btn[1])
                    print(f"🏆 {action.reason}：点击「{btn[0]}」", flush=True)
                    real_click(lx, ly, 0.06, hover=0.2)  # 先悬停：游戏对鼠标刚移过来的第一次点击不响应
                    time.sleep(1.0)
                    continue
                if perception.layout.locate(bgr):
                    # 卡槽栏在画面上（选卡页滑入中/战斗过渡）：不盲点，中线上有模仿者卡等会误触
                    time.sleep(0.5)
                    continue
                print(f"🏆 {action.reason}", flush=True)
                for ry in (0.88, 0.78, 0.55):
                    lx, ly = to_logic(int(w * 0.5), int(h * ry))
                    real_click(lx, ly, 0.06)
                    time.sleep(0.25)
                time.sleep(1.0)

            elif action.kind == "COLLECT_AWARD":
                lx, ly = to_logic(action.px, action.py)
                print(f"🎁 {action.reason} @ ({lx}, {ly})", flush=True)
                real_click(lx, ly, 0.08)
                if strategy.level is not None and strategy.level.level < 50:
                    nxt = strategy.level.level + 1
                    strategy.level = level_info((nxt - 1) // 10 + 1, (nxt - 1) % 10 + 1)  # 下一局选卡时用
                end_round("win")
                if brain.enabled() and not round_reviewed:
                    brain.submit(brain.learn_from_round, bgr.copy(), "本局获胜通关，请总结做得好的选卡或布阵经验")
                    round_reviewed = True
                time.sleep(2.0)

            elif action.kind == "COLLECT_DROP":
                lx, ly = to_logic(action.px, action.py)
                print(f"✨ {action.reason} @ ({lx}, {ly})", flush=True)
                real_click(lx, ly, 0.05)
                if round_stats is not None:
                    round_stats["collects"] += 1

            elif action.kind == "PLANT":
                if time.time() - last_plant_time >= 1.0 / strategy.speed:
                    sx, sy = perception.slot_px(action.slot_idx)
                    gx, gy = perception.grid_px(action.row, action.col)
                    slx, sly = to_logic(sx, sy)
                    glx, gly = to_logic(gx, gy)
                    real_click(slx, sly, 0.05)
                    time.sleep(0.06)
                    real_click(glx, gly, 0.05)
                    time.sleep(0.04)
                    # 右键释放，防止未种成功时手里一直粘着植物导致无法捡阳光
                    pyautogui.rightClick(glx, gly)
                    last_plant_time = time.time()
                    if round_stats is not None:
                        round_stats["plants"] += 1
                    print(f"🌱 {action.reason}: 卡槽 {action.slot_idx + 1} -> ({action.row + 1}, {action.col + 1})", flush=True)

            time.sleep(0.08)
    except pyautogui.FailSafeException:
        print("\n🛑 鼠标移至左上角，V3 机器人已安全停止。")
    except KeyboardInterrupt:
        print("\n🛑 已手动停止 V3 机器人。")


if __name__ == "__main__":
    main()
