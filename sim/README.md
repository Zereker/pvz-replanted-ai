# 冒险模式模拟器（基于 PvZ-Emulator）

用 [dnartz/PvZ-Emulator](https://github.com/dnartz/PvZ-Emulator)（原版 PvZ 战斗逻辑的 C++ 复刻）在本地高速模拟冒险模式关卡，
约为真实游戏速度的 3900 倍（一关约 0.1 秒），用于评估和训练策略，不必每次都在真实游戏里试。

## 安装

```bash
git clone https://github.com/dnartz/PvZ-Emulator.git /path/to/PvZ-Emulator
cd /path/to/PvZ-Emulator
git checkout bb6347233fbbf9964fa6dd4a15f721262eda15ce
git apply /path/to/pvz-replanted-ai/sim/pvzemu_adventure.patch

cd /path/to/pvz-replanted-ai
.venv/bin/pip install pybind11 wheel
ARCHFLAGS="-arch arm64" CFLAGS="-I/path/to/PvZ-Emulator/lib" \
  .venv/bin/pip install --no-build-isolation /path/to/PvZ-Emulator
```

## 补丁 `pvzemu_adventure.patch` 做了什么

模拟器原本只模拟生存无尽模式（开局 9990 阳光、每波 50 只、6 秒出第一波）。补丁：

1. 修复上游 `pybind.cpp` 缺分号导致的编译错误。
2. `World.set_sun(n)`：设定阳光（冒险模式开局 50）。
3. `World.set_spawn_list(waves)`：设定每波刷哪些僵尸；空位不刷（原代码会把空类型也当僵尸创建）。
4. `World.set_next_wave_countdown(n)`：设定下一波倒计时（冒险模式第一波 1800 帧 = 18 秒）。
5. `Scene.adventure`：开启后不刷生存模式特有的潜伏小队、夜间墓碑僵尸。
6. 第一波刷出前不启用"场上僵尸血量低就提前出下一波"（原版开局阈值为 -1，模拟器是无符号 0，会误触发）。

刷怪表和时间参数取自开源逆向工程项目 [Patoke/re-plants-vs-zombies](https://github.com/Patoke/re-plants-vs-zombies)
（`Board::PickZombieWaves`、`Board::InitZombieWaves`、`GameConstants.h`、`Lawn/Zombie.cpp`）。

## 使用

```bash
cd sim
../.venv/bin/python adventure_env.py 1 2 3     # 用 src/strategy.py 的规则策略打 1-1~1-3，各 20 局，输出胜率
../.venv/bin/python build_order.py 1 2 3       # 固定"标准开局"打法的胜率（难度校准用）
```

## 已知与真实游戏的差异

- 阳光自动收集（真实游戏要点击）；植物摆放没有操作延迟。
- 刷怪表按原版规则随机生成，未使用原版每关的 gZombieAllowedLevels 精确允许表（用"最早出现关卡"近似）。
- 没有特殊关（传送带、坚果保龄球等）的模拟。
