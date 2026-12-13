#!/usr/bin/env python3
"""
V3 遥测与快照记录器（TelemetryLogger）：
把每帧决策摘要写入 logs/events.jsonl，并在关键节点（界面切换、异常/失败）自动保存带标注框的截图，
为后续持续迭代提供真实数据依据。
"""
import json
import os
import time
import cv2
import numpy as np
from state import GameState


class TelemetryLogger:
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, "events.jsonl")
        self.last_screen = ""
        self.last_snap_time = 0.0

    def log_event(self, state: GameState, action_kind: str, reason: str):
        rec = {
            "ts": round(state.timestamp, 2),
            "summary": state.to_summary(),
            "action": action_kind,
            "reason": reason,
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def maybe_save_snapshot(self, state: GameState, overlay: np.ndarray, force: bool = False):
        now = time.time()
        screen_changed = state.screen != self.last_screen
        if force or screen_changed or (now - self.last_snap_time >= 30.0):
            self.last_screen = state.screen
            self.last_snap_time = now
            fname = f"snap_{time.strftime('%H%M%S')}_{state.screen}.png"
            cv2.imwrite(os.path.join(self.log_dir, fname), overlay)
