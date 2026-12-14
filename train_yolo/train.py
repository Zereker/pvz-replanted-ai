#!/usr/bin/env python3
"""
步骤 2：一键训练专属 PvZ Replanted YOLOv8n 模型（支持 Apple Silicon MPS 加速）
训完自动把最优权重复制到 models/pvz_yolov8n.pt，供 src/perception.py 自动加载。
"""
import os
import shutil
import torch
from ultralytics import YOLO

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(TRAIN_DIR)
YAML_PATH = os.path.join(TRAIN_DIR, "dataset", "dataset.yaml")
OUT_MODEL = os.path.join(BASE_DIR, "models", "pvz_yolov8n.pt")


def main():
    assert os.path.exists(YAML_PATH), "请先运行 auto_label.py 生成数据集！"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"🚀 开始训练 YOLOv8n (device={device})...", flush=True)

    # 优先使用已下载的 PvZ 预训练底模做迁移学习微调，收敛更快
    ref_pt = os.path.join(TRAIN_DIR, "ref_repo", "best.pt")
    base_model = ref_pt if os.path.exists(ref_pt) else "yolov8n.pt"
    print(f"📦 使用底模: {base_model}", flush=True)
    model = YOLO(base_model)
    results = model.train(
        data=YAML_PATH,
        epochs=50,
        imgsz=640,
        batch=8,
        device=device,
        project=os.path.join(TRAIN_DIR, "runs"),
        name="pvz_replanted",
        exist_ok=True,
    )
    best_pt = os.path.join(TRAIN_DIR, "runs", "pvz_replanted", "weights", "best.pt")
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    shutil.copy2(best_pt, OUT_MODEL)
    print(f"\n🎉 训练完成！专属权重已保存到: {OUT_MODEL}", flush=True)


if __name__ == "__main__":
    main()
