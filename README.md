# PvZ Replanted AI

面向 macOS 版《植物大战僵尸：重植版》（PvZ Replanted）的全自动冒险模式机器人：
截图 + 本地视觉识别 → 模拟器里训练的分层策略 → 模拟鼠标点击。运行时不依赖大语言模型。

## 核心架构

1. **感知（`src/perception.py`、`src/layout.py`、`src/ocr.py`）**
   - 所有界面坐标从画面锚点计算（卡槽栏阳光图标、选卡面板标题），窗口大小/全屏/Retina 均适用
   - 按钮模板匹配识别界面；卡牌图库识别每个卡槽是什么植物；YOLOv8n 识别僵尸/阳光
   - 本地 OCR（RapidOCR）读关卡号、游戏倍速、阳光数（并自学阳光数字模板）
2. **决策（`src/executors.py`、`src/hrl_policy.py`、`src/strategy.py`）**
   - 参考 EA SEED 论文 [arXiv 2406.07980](https://arxiv.org/abs/2406.07980) 的分层方案：
     高层在「等待/产阳光/进攻/防御/铺垫/急救」中选一个，执行器决定种哪张卡、种在哪
   - 高层策略在模拟器里用 MaskablePPO 训练（`models/hrl_<场景>.zip`）；没有模型时退回手写规则
3. **模拟器（`sim/`，见 `sim/README.md`）**
   - 基于 PvZ-Emulator（原版战斗逻辑 C++ 复刻）+ 冒险模式补丁，约 3900 倍速
   - 刷怪/时间参数取自开源逆向工程项目 re-plants-vs-zombies；关卡表见 `src/levels.py`
4. **流程（`src/runner.py`）**：主菜单 → 选关 → 选卡 → 战斗（自动调到 2.5x 速度）→ 领奖/重试，每局胜负写入 `src/logs/rounds.jsonl`

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 启动全自动机器人（急停：将鼠标迅速甩到屏幕最左上角）
python -u src/runner.py
```

## 阳光数识别标定（首次使用需要）

阳光数用 HUD 区域的数字模板匹配识别，模板需要从你自己的游戏画面标定（只截图，不点击）：

```bash
python src/calibrate_sun.py                 # 截图，查看 src/logs/sun_calib/full.png 里的红框是否框住阳光数
python src/calibrate_sun.py --roi X1 Y1 X2 Y2   # 框不准时调整（窗口宽高比例），写入 templates/digits/roi.json
python src/calibrate_sun.py --label 150     # 填画面上的阳光数，保存数字模板；换不同数值重复直到 0~9 齐全
```

未标定时阳光数为 None，其他功能照常运行。

## 训练脚本

- **在模拟器里训练分层策略**（需先按 `sim/README.md` 安装模拟器）：
  `cd sim && ../.venv/bin/python train_hrl.py --levels 1 2 3 4 6 7 8 9 --steps 2000000 --name day`
  训练完自动与手写优先级在相同随机种子上对比胜率；运行时设 `PVZ_STRATEGY=rules` 可强制用手写规则。
- 旧的玩具仿真 PPO（`sim/pvz_env.py`、`sim/train_ppo.py`）已不再使用，保留供参考。
- **增量标注并重训 YOLO 视觉模型**：`python -u train_yolo/auto_label.py && python -u train_yolo/train.py`
  - 数据来自 `src/logs/raw/` 下 runner 自动保存的原始战斗帧（不带标注框）。旧版用带标注的 `snap_*.png` 生成的 `train_yolo/dataset/` 需先删除再重新标注。
