#!/usr/bin/env python3
"""
训练分层强化学习策略（MaskablePPO，参考 EA SEED 论文 arXiv 2406.07980）。

用法：
  ../.venv/bin/python train_hrl.py --levels 1 2 3 --steps 500000 --name day_1_3
  ../.venv/bin/python train_hrl.py --eval-only --name day_1_3 --levels 1 2 3

训练完在固定的 50 个随机种子上评估，与手写优先级（HAI）在同样的种子上对比胜率。
模型保存到 models/hrl_<name>.zip。
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from sb3_contrib import MaskablePPO  # noqa: E402
from sb3_contrib.common.wrappers import ActionMasker  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from hrl_env import PvZHRLEnv, run_heuristic  # noqa: E402

EVAL_SEEDS = range(10_000, 10_050)


DECIDE = (100, 300)  # 决策间隔（帧，100 帧 = 游戏内 1 秒），由 --decide 覆盖


def make_env(levels, rank):
    def _f():
        env = PvZHRLEnv(levels, seed=rank * 7919, decide_frames=DECIDE)
        return ActionMasker(env, lambda e: e.action_masks())
    return _f


def evaluate(model, level: int) -> int:
    wins = 0
    for s in EVAL_SEEDS:
        env = PvZHRLEnv([level], seed=s, decide_frames=DECIDE)
        obs, _ = env.reset(seed=s)
        while True:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, term, trunc, info = env.step(int(a))
            if term or trunc:
                wins += info["result"] == "win"
                break
    return wins


def main():
    global DECIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--name", required=True)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--decide", type=int, nargs=2, default=list(DECIDE), help="决策间隔区间（帧）")
    ap.add_argument("--init", help="从已有模型继续训练（models/hrl_<init>.zip）")
    args = ap.parse_args()
    DECIDE = tuple(args.decide)

    path = os.path.join(ROOT, "models", f"hrl_{args.name}.zip")
    if args.eval_only:
        model = MaskablePPO.load(path, device="cpu")
    else:
        # fork：子进程直接复制已导入的模块（spawn 方式下子进程重新导入 numpy 偶发失败）
        venv = SubprocVecEnv([make_env(args.levels, i) for i in range(args.envs)], start_method="fork")
        if args.init:
            model = MaskablePPO.load(os.path.join(ROOT, "models", f"hrl_{args.init}.zip"), env=venv, device="cpu")
        else:
            model = MaskablePPO(
                "MlpPolicy", venv, device="cpu", verbose=0, seed=0,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
                learning_rate=3e-4, n_steps=1024, batch_size=1024, gamma=0.995, gae_lambda=0.95,
                ent_coef=0.01, clip_range=0.2,
            )
        t0 = time.time()
        chunk = max(args.steps // 10, 1)
        done = 0
        while done < args.steps:
            model.learn(total_timesteps=chunk, reset_num_timesteps=False)
            done += chunk
            # 训练进度：最近若干局的胜率（由 Monitor 风格统计不可用，这里用快速评估代替）
            quick = sum(evaluate_one(model, lv, s) for lv in args.levels for s in range(20_000, 20_005))
            print(f"[{done}/{args.steps}] 用时 {time.time() - t0:.0f}s  快速评估胜 {quick}/{5 * len(args.levels)}",
                  flush=True)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model.save(path)
        venv.close()
        print(f"模型已保存: {path}", flush=True)

    print("评估（每关 50 局，固定随机种子）：", flush=True)
    for lv in args.levels:
        hrl = evaluate(model, lv)
        hai = sum(run_heuristic(lv, s, DECIDE) == "win" for s in EVAL_SEEDS)
        print(f"  1-{lv}: HRL {hrl}/50   手写优先级(HAI) {hai}/50", flush=True)


def evaluate_one(model, level: int, seed: int) -> int:
    env = PvZHRLEnv([level], seed=seed, decide_frames=DECIDE)
    obs, _ = env.reset(seed=seed)
    while True:
        a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, _, term, trunc, info = env.step(int(a))
        if term or trunc:
            return int(info["result"] == "win")


if __name__ == "__main__":
    main()
