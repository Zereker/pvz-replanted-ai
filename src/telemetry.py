#!/usr/bin/env python3
"""
V3 遥测与快照记录器（TelemetryLogger）：
把每帧决策摘要写入 logs/events.jsonl，并在关键节点（界面切换、异常/失败）自动保存带标注框的截图，
为后续持续迭代提供真实数据依据。
"""
import json
import os
import time
from typing import Optional
import cv2
import numpy as np
from state import GameState


class TelemetryLogger:
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.raw_dir = os.path.join(self.log_dir, "raw")
        os.makedirs(self.raw_dir, exist_ok=True)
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

    def log_round(self, result: str, **stats):
        """每局结束写一行到 logs/rounds.jsonl：result 为 win / lose，附带用时、种植与收集次数等统计"""
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "result": result, **stats}
        with open(os.path.join(self.log_dir, "rounds.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def maybe_save_snapshot(self, state: GameState, overlay: np.ndarray, raw: Optional[np.ndarray] = None, force: bool = False):
        """overlay 是带标注的调试图（给人看）；raw 是未经任何绘制的原始帧（给 YOLO 标注训练用）"""
        now = time.time()
        screen_changed = state.screen != self.last_screen
        if force or screen_changed or (now - self.last_snap_time >= 30.0):
            self.last_screen = state.screen
            self.last_snap_time = now
            stamp = time.strftime('%Y%m%d_%H%M%S')
            cv2.imwrite(os.path.join(self.log_dir, f"snap_{stamp}_{state.screen}.png"), overlay)
            if raw is not None and state.screen == "IN_BATTLE":
                cv2.imwrite(os.path.join(self.raw_dir, f"raw_{stamp}_{state.screen}.png"), raw)
