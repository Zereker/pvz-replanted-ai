# PvZ Replanted AI (Sim-to-Real 三引擎全自动机器人)

面向 macOS 版《植物大战僵尸：重植版》（PvZ Replanted）的 **Sim-to-Real 视觉 + 强化学习 + 多模态大模型** 全自动游戏机器人。

## 核心架构

1. **眼睛（视觉感知层 `src/perception.py`）**
   - `mss` 内存直截 + macOS Quartz 窗口相对坐标自适应（兼容任意窗口尺寸与 Dock 位置）
   - 专属迁移学习 **YOLOv10n** 模型（`models/pvz_yolov8n.pt`，Precision 98.5%、mAP50 96.8%）实时识别 `sun`、`zombie`、`plant`
   - 多尺度真实贴图模板匹配（自适应窗口缩放）+ 双保险阳光检测
2. **战术大脑（强化学习 RL `sim/` + `models/pvz_ppo.zip`）**
   - 高速无头 Gymnasium 仿真环境 `sim/pvz_env.py`（5 维战略宏动作空间）
   - 基于 `stable-baselines3` PPO 训练 30 万步，20 局盲测胜率 **100%**
3. **战略大脑（多模态 VLM `src/ai_brain.py`）**
   - 接入 Gemini Flash：选卡页看右侧僵尸动态选卡、开局 5 秒自动识别 10 卡槽角色、未知弹窗自动看图脱困、每局结束自动复盘沉淀 `lessons.json`

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 配置 Gemini API Key（可选，不配也可纯本地 YOLO + PPO 运行）
cp .env.example src/.env
# 编辑 src/.env 填入 GEMINI_API_KEY

# 启动全自动机器人（急停：将鼠标迅速甩到屏幕最左上角）
python -u src/runner.py
```

## 训练脚本

- **重新训练 PPO 强化学习大脑**：`python -u sim/train_ppo.py`
- **增量标注并重训 YOLO 视觉模型**：`python -u train_yolo/auto_label.py && python -u train_yolo/train.py`
