#!/usr/bin/env python3
"""
V4 多模态 AI 大脑（Gemini Flash Vision）：
按需介入（卡死脱困 / 未知弹窗识别 / 战局判断），输入当前游戏窗口截图，
直接输出结构化 JSON 点击指令（相对窗口坐标 rx, ry）。
零额外依赖，仅使用 Python 标准库 urllib + base64。
"""
import base64
import json
import os
import urllib.request
import cv2
import numpy as np


def _load_env(env_path: str) -> dict:
    cfg = {}
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    cfg[k.strip()] = v.strip()
    return cfg


class AIBrain:
    def __init__(self, env_path: str):
        cfg = _load_env(env_path)
        self.api_key = cfg.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
        self.model = cfg.get("GEMINI_MODEL", "gemini-flash-latest")
        self.endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        )

    def enabled(self) -> bool:
        return bool(self.api_key)

    def analyze_and_unstuck(self, bgr: np.ndarray, context: str = "") -> dict:
        """
        将当前游戏截图发给 Gemini Flash，让 AI 看懂画面并给出下一步点击坐标 (rx, ry)。
        返回: {"screen_desc": str, "action": "CLICK"|"NONE", "rx": float, "ry": float, "reason": str}
        """
        if not self.enabled():
            return {"action": "NONE", "reason": "未配置 GEMINI_API_KEY"}

        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (640, int(640 * h / w)))
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return {"action": "NONE", "reason": "图片编码失败"}
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        prompt = (
            "你正在操控《植物大战僵尸：重植版》(PvZ Replanted) 窗口画面。\n"
            f"当前程序状态提示：{context}\n"
            "请看图判断当前是什么界面，如果存在弹窗、警告框、选关卡按钮、继续按钮、重试按钮、"
            "或者需要点击某个具体位置才能继续游戏，请给出最应该点击的【相对坐标】。\n"
            "坐标约定：rx 为横坐标占整图宽度的比例 (0.0~1.0)，ry 为纵坐标占整图高度的比例 (0.0~1.0)。\n"
            "只返回严格 JSON，格式如下：\n"
            '{"screen_desc": "简短中文描述", "action": "CLICK" 或 "NONE", "rx": 0.5, "ry": 0.5, "reason": "点击原因"}'
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except Exception as e:
            return {"action": "NONE", "reason": f"AI 调用失败: {e}"}

    def classify_slots(self, bgr: np.ndarray) -> dict:
        """
        开局裁剪顶部 10 张卡槽栏发给 Gemini Flash，一次性识别每张卡的角色：
          sunflower | attacker | defender | aquatic | emergency | utility
        返回: {"0": "sunflower", "1": "defender", ...}
        """
        if not self.enabled():
            return {}

        h, w = bgr.shape[:2]
        # 只裁剪顶部卡槽栏区域，图片极小、传输极快
        strip = bgr[int(h * 0.04):int(h * 0.19), int(w * 0.09):int(w * 0.65)]
        small = cv2.resize(strip, (720, int(720 * strip.shape[0] / max(1, strip.shape[1]))))
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return {}
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        prompt = (
            "这是《植物大战僵尸：重植版》顶部从左到右共 10 个植物卡槽（索引 0 到 9）。\n"
            "请识别每个卡槽里的植物，并将其归类为以下 6 种角色之一：\n"
            "- sunflower: 产阳光植物（向日葵、阳光菇、双子向日葵）\n"
            "- aquatic: 水生植物（睡莲、海蘑菇、缠绕海草、猫尾草）\n"
            "- defender: 防御/前排/辅助增伤（坚果、高坚果、南瓜头、火炬树桩、大蒜）\n"
            "- emergency: 一次性救急爆发（樱桃炸弹、火爆辣椒、窝瓜、毁灭菇、寒冰菇、土豆雷）\n"
            "- utility: 功能/特殊（路灯花、三叶草、墓碑吞噬者、魅惑菇、咖啡豆、吸金磁等）\n"
            "- attacker: 其余所有常规攻击输出植物（豌豆、双发、机枪、寒冰、三线、小喷菇、大喷菇、西瓜、玉米、卷心菜、杨桃等）\n"
            "只返回严格 JSON，键为字符串 '0'..'9'，值为上述 6 种角色之一，例如：\n"
            '{"0": "sunflower", "1": "attacker", "2": "defender", "3": "aquatic", "4": "emergency", "5": "attacker", "6": "attacker", "7": "utility", "8": "attacker", "9": "attacker"}'
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            return {int(k): str(v) for k, v in parsed.items() if str(k).isdigit()}
        except Exception as e:
            print(f"⚠️  AI 认卡失败: {e}", flush=True)
            return {}

    def choose_cards(self, bgr: np.ndarray) -> list:
        """
        在选卡界面让 Gemini Flash 看右侧僵尸阵容与地图类型（白天/黑夜/泳池/浓雾/屋顶），
        返回最适合本关的 10 张植物网格坐标 [[row, col], ...] (row 0..5, col 0..7)。
        """
        if not self.enabled():
            return []

        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (720, int(720 * h / w)))
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            return []
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        prompt = (
            "这是《植物大战僵尸：重植版》的选卡界面。左侧是 6 行 8 列的植物选择网格（行 0~5，列 0~7），"
            "右侧展示了本关的僵尸阵容和地形（白天/黑夜/泳池/浓雾/屋顶）。\n"
            "请根据右侧僵尸和地形，挑选最多 10 张最克制本关的植物（注意：夜晚/浓雾必选阳光菇(1,1)和路灯花(3,1)，"
            "泳池必选睡莲(2,0)，有气球僵尸可选三叶草(3,3)或仙人掌(3,2)，还要搭配主力输出如寒冰(0,5)/双发(0,7)/三线(2,2)、"
            "防御坚果(0,3)和救急樱桃炸弹(0,2)）。跳过顶部已经被选中的植物。\n"
            f"{self._load_lessons_text()}"
            '只返回严格 JSON：{"picks": [[1,1], [0,1], [2,0], ...], "reason": "简短选卡思路"}'
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            picks = parsed.get("picks", [])
            print(f"🧠 AI 选卡思路: {parsed.get('reason', '')} -> {picks}", flush=True)
            return [(int(p[0]), int(p[1])) for p in picks if len(p) == 2 and 0 <= int(p[0]) <= 5 and 0 <= int(p[1]) <= 7]
        except Exception as e:
            print(f"⚠️  AI 选卡失败，回退默认阵容: {e}", flush=True)
            return []

    def _lessons_path(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "lessons.json")

    def _load_lessons_text(self) -> str:
        p = self._lessons_path()
        if not os.path.exists(p):
            return ""
        try:
            items = json.load(open(p, "r", encoding="utf-8"))
            if not items:
                return ""
            joined = "\n".join(f"- {x}" for x in items[-8:])
            return f"【历史对局复盘经验，请务必参考】：\n{joined}\n"
        except Exception:
            return ""

    def learn_from_round(self, bgr: np.ndarray, outcome_hint: str = "") -> str:
        """每局结束自动复盘：让 Gemini 看终局画面总结 1 条具体教训，写入 logs/lessons.json 供下局进化"""
        if not self.enabled():
            return ""
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (640, int(640 * h / w)))
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return ""
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        prompt = (
            "这是一局《植物大战僵尸：重植版》刚结束时的画面。"
            f"提示：{outcome_hint}\n"
            "请用 1 句非常简短具体的中文，总结本局最值得下一局改进的选卡或布阵教训（30字以内）。\n"
            '只返回严格 JSON：{"lesson": "..."}'
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": b64}}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2, "thinkingConfig": {"thinkingBudget": 0}},
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-goog-api-key": self.api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            lesson = json.loads(data["candidates"][0]["content"]["parts"][0]["text"]).get("lesson", "").strip()
            if lesson:
                p = self._lessons_path()
                os.makedirs(os.path.dirname(p), exist_ok=True)
                items = json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else []
                items.append(lesson)
                json.dump(items[-10:], open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
                print(f"📚 本局复盘已沉淀进长期记忆: {lesson}", flush=True)
            return lesson
        except Exception as e:
            print(f"⚠️  AI 复盘失败: {e}", flush=True)
            return ""
