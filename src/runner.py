#!/usr/bin/env python3
"""
PvZ Replanted V3 无人值守主运行器（Perception -> Strategy -> Action -> Telemetry）
急停：鼠标甩到屏幕左上角，或按 Ctrl + C
"""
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

from detect_window import find_pvz_window
from perception import PerceptionEngine
from strategy import StrategyEngine
from telemetry import TelemetryLogger
from ai_brain import AIBrain

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

TMP_SHOT = os.path.join(V3_DIR, "_v3_shot.png")


def real_click(x: int, y: int, hold: float = 0.05):
    pyautogui.moveTo(x, y)
    pyautogui.mouseDown()
    time.sleep(hold)
    pyautogui.mouseUp()


def main():
    perception = PerceptionEngine(rows=6, cols=9)
    strategy = StrategyEngine()
    telemetry = TelemetryLogger(os.path.join(V3_DIR, "logs"))
    brain = AIBrain(os.path.join(V3_DIR, ".env"))
    last_plant_time = 0.0
    last_ai_time = 0.0
    stuck_select_count = 0
    slots_classified = False
    was_in_battle = False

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

            try:
                mon = {"left": win["x"], "top": win["y"], "width": win["w"], "height": win["h"]}
                raw_bgra = np.array(sct.grab(mon))
                bgr = cv2.cvtColor(raw_bgra, cv2.COLOR_BGRA2BGR)
            except Exception:
                time.sleep(0.3)
                continue

            h, w = bgr.shape[:2]
            scale_x, scale_y = w / win["w"], h / win["h"]

            def to_logic(px: int, py: int):
                return win["x"] + int(px / scale_x), win["y"] + int(py / scale_y)

            state = perception.perceive(bgr, scale_x=scale_x)

            # 刚进入战斗时，调 1 次 Gemini Flash 识别顶部 10 张卡的角色标签
            if state.screen == "IN_BATTLE":
                was_in_battle = True
                if not slots_classified and brain.enabled():
                    print("🧠 刚进入战斗，呼叫 Gemini AI 识别顶部 10 张卡槽角色...", flush=True)
                    roles = brain.classify_slots(bgr)
                    if roles:
                        strategy.set_slot_roles(roles)
                        print("🧠 AI 认卡完成:", roles, flush=True)
                    slots_classified = True
                    stuck_select_count = 0
            elif state.screen in ("PLANT_SELECT", "LEVEL_SELECT", "MAIN_MENU", "OTHER_UI"):
                if was_in_battle and state.screen == "OTHER_UI" and brain.enabled() and float(bgr.mean()) > 18.0:
                    print("📝 检测到对局结束，呼叫 Gemini AI 自动复盘本局经验...", flush=True)
                    brain.learn_from_round(bgr, "刚从战斗界面退出，可能是过关或失败")
                    was_in_battle = False
                if state.screen in ("PLANT_SELECT", "LEVEL_SELECT", "MAIN_MENU"):
                    slots_classified = False
                    was_in_battle = False

            action = strategy.decide(state)

            if action.kind != "NOOP":
                telemetry.log_event(state, action.kind, action.reason)
                overlay = perception.render_overlay(bgr, state)
                telemetry.maybe_save_snapshot(state, overlay)

            if action.kind == "CLICK_MAIN_START":
                hit = perception.find_template(bgr, perception.tpl_start, 0.78)
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    print(f"🏠 {action.reason}", flush=True)
                    real_click(lx, ly)
                    time.sleep(1.5)

            elif action.kind == "CLICK_LEVEL_START":
                hit = perception.find_template(bgr, perception.tpl_level_start, 0.75)
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    print(f"🗺️  {action.reason}", flush=True)
                    real_click(lx, ly, 0.06)
                    time.sleep(1.5)

            elif action.kind == "CLICK_TRY_AGAIN":
                print(f"💀 {action.reason}", flush=True)
                if brain.enabled():
                    brain.learn_from_round(bgr, "本局游戏结束失败，请总结选卡或布阵教训")
                hit = perception.find_template(bgr, perception.tpl_try_again, 0.78)
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    real_click(lx, ly, 0.08)
                slots_classified = False
                was_in_battle = False
                time.sleep(2.0)

            elif action.kind == "CLICK_RESUME":
                hit = perception.find_template(bgr, perception.tpl_resume, 0.78)
                if hit:
                    lx, ly = to_logic(hit[0], hit[1])
                    print(f"⏸️  {action.reason}", flush=True)
                    real_click(lx, ly)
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
                # 优先由 Gemini AI 看右侧僵尸阵容与地形动态选卡，失败则回退默认全能 10 卡
                ai_picks = brain.choose_cards(bgr) if brain.enabled() else []
                picks = ai_picks if ai_picks else [(1, 1), (0, 1), (1, 0), (2, 0), (3, 1), (0, 5), (0, 7), (2, 2), (0, 3), (0, 2)]
                for pr, pc in picks:
                    rx = 0.056 + (0.420 - 0.056) * pc / 7
                    ry = 0.305 + (0.875 - 0.305) * pr / 5
                    lx, ly = to_logic(int(w * rx), int(h * ry))
                    real_click(lx, ly, 0.06)
                    time.sleep(0.18)
                time.sleep(0.5)
                # 点击底部【躁起来吧！】按钮
                for rx_btn, ry_btn in ((0.232, 0.950), (0.256, 0.955)):
                    lx, ly = to_logic(int(w * rx_btn), int(h * ry_btn))
                    real_click(lx, ly, 0.08)
                    time.sleep(0.3)
                # 兜底：若弹出“不使用水生植物/向日葵”警告框，自动点左侧【是】
                time.sleep(0.4)
                lx, ly = to_logic(int(w * 0.422), int(h * 0.648))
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
                print(f"🏆 {action.reason}", flush=True)
                for ry in (0.88, 0.78, 0.55):
                    lx, ly = to_logic(int(w * 0.5), int(h * ry))
                    real_click(lx, ly, 0.06)
                    time.sleep(0.25)
                time.sleep(1.0)

            elif action.kind == "COLLECT_DROP":
                lx, ly = to_logic(action.px, action.py)
                print(f"✨ {action.reason} @ ({lx}, {ly})", flush=True)
                real_click(lx, ly, 0.05)

            elif action.kind == "PLANT":
                if time.time() - last_plant_time >= 1.0:
                    sx, sy = perception.slot_px(w, h, action.slot_idx)
                    gx, gy = perception.grid_px(w, h, action.row, action.col)
                    slx, sly = to_logic(sx, sy)
                    glx, gly = to_logic(gx, gy)
                    real_click(slx, sly, 0.05)
                    time.sleep(0.06)
                    real_click(glx, gly, 0.05)
                    time.sleep(0.04)
                    # 右键释放，防止未种成功时手里一直粘着植物导致无法捡阳光
                    pyautogui.rightClick(glx, gly)
                    last_plant_time = time.time()
                    print(f"🌱 {action.reason}: 卡槽 {action.slot_idx + 1} -> ({action.row + 1}, {action.col + 1})", flush=True)

            time.sleep(0.22)
    except pyautogui.FailSafeException:
        print("\n🛑 鼠标移至左上角，V3 机器人已安全停止。")
    except KeyboardInterrupt:
        print("\n🛑 已手动停止 V3 机器人。")


if __name__ == "__main__":
    main()
