#!/usr/bin/env python3
"""
步骤 1：使用 Gemini Flash 自动给本地战斗截图打 YOLO 标注框（AI 蒸馏标注）
类别：0 sun / 1 zombie / 2 plant / 3 balloon_zombie / 4 heavy_zombie / 5 coin

数据来源：src/logs/raw/raw_*IN_BATTLE*.png —— runner 保存的未经标注绘制的原始帧。
不要用 src/logs/snap_*.png：那是叠加了圆圈/方框并缩放过的调试图，与运行时 YOLO 看到的画面不一致。
自动切分为 dataset/images/{train,val} 和 dataset/labels/{train,val}，并生成 dataset.yaml。
"""
import base64
import glob
import json
import os
import shutil
import time
import urllib.request
import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V3_ENV = os.path.join(BASE_DIR, "src", ".env")
SRC_GLOB = os.path.join(BASE_DIR, "src", "logs", "raw", "raw_*IN_BATTLE*.png")
DS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")

CLASS_MAP = {
    "sun": 0,
    "zombie": 1,
    "plant": 2,
    "balloon_zombie": 3,
    "heavy_zombie": 4,
    "coin": 5,
}


def load_key():
    if os.path.exists(V3_ENV):
        for line in open(V3_ENV, "r", encoding="utf-8"):
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.strip().split("=", 1)[1].strip()
    return os.environ.get("GEMINI_API_KEY", "")


def label_one(img_path: str, api_key: str) -> list:
    img = cv2.imread(img_path)
    if img is None:
        return []
    h, w = img.shape[:2]
    small = cv2.resize(img, (640, int(640 * h / w)))
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return []
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    prompt = (
        "请检测这张《植物大战僵尸：重植版》战斗截图中的所有目标并分类：\n"
        "- sun: 掉落的阳光\n"
        "- coin: 掉落的金币、银币、钻石或礼物盒\n"
        "- balloon_zombie: 气球僵尸（飘在空中的气球僵尸）\n"
        "- heavy_zombie: 重装高血量僵尸（铁桶、橄榄球、巨人、冰车等）\n"
        "- zombie: 其他普通/路障/读报/鸭子等常规僵尸\n"
        "- plant: 已种在草坪或水池上的植物（不含顶部卡槽）\n"
        '返回严格 JSON：{"objects": [{"label": "上述类别之一", "box_2d": [ymin, xmin, ymax, xmax]}]}\n'
        "其中 box_2d 坐标归一化到 0~1000 整数。"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": b64}}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1, "thinkingConfig": {"thinkingBudget": 0}},
    }
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        objs = json.loads(text).get("objects", [])
        lines = []
        for o in objs:
            lbl = o.get("label", "")
            box = o.get("box_2d", [])
            if lbl in CLASS_MAP and len(box) == 4:
                ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box]
                bw, bh = xmax - xmin, ymax - ymin
                if bw > 0.01 and bh > 0.01:
                    cx, cy = xmin + bw / 2, ymin + bh / 2
                    lines.append(f"{CLASS_MAP[lbl]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return lines
    except Exception as e:
        print(f"  ⚠️ 标注失败 {os.path.basename(img_path)}: {e}", flush=True)
        return []


def main():
    api_key = load_key()
    assert api_key, "未找到 GEMINI_API_KEY"
    imgs = sorted(glob.glob(SRC_GLOB))
    assert imgs, f"未找到原始战斗帧 {SRC_GLOB}，请先运行 src/runner.py 打几局收集数据"
    stale = glob.glob(os.path.join(DS_DIR, "images", "*", "snap_*"))
    assert not stale, (
        f"dataset 里还有 {len(stale)} 张旧的带标注调试图(snap_*)，会污染训练集。"
        f"请先删除 {DS_DIR} 后重新运行"
    )
    print(f"📸 找到 {len(imgs)} 张战斗截图，开始 Gemini 自动标注...", flush=True)

    for split in ("train", "val"):
        os.makedirs(os.path.join(DS_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DS_DIR, "labels", split), exist_ok=True)

    total_boxes = 0
    for idx, p in enumerate(imgs):
        split = "val" if idx % 5 == 0 else "train"
        stem = os.path.splitext(os.path.basename(p))[0]
        lbl_out = os.path.join(DS_DIR, "labels", split, f"{stem}.txt")
        img_out = os.path.join(DS_DIR, "images", split, f"{stem}.png")
        if os.path.exists(lbl_out):
            print(f"[{idx+1}/{len(imgs)}] 已存在跳过: {stem}", flush=True)
            continue
        lines = label_one(p, api_key)
        shutil.copy2(p, img_out)
        with open(lbl_out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        total_boxes += len(lines)
        print(f"[{idx+1}/{len(imgs)}] {stem} -> {len(lines)} 个标注框 ({split})", flush=True)
        time.sleep(0.5)

    yaml_path = os.path.join(DS_DIR, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(
            f"path: {DS_DIR}\ntrain: images/train\nval: images/val\nnames:\n"
            "  0: sun\n  1: zombie\n  2: plant\n  3: balloon_zombie\n  4: heavy_zombie\n  5: coin\n"
        )
    print(f"\n✅ 自动标注完成！共生成 {total_boxes} 个标注框，配置文件: {yaml_path}", flush=True)


if __name__ == "__main__":
    main()
