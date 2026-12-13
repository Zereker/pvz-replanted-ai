#!/usr/bin/env python3
"""
使用 Stable-Baselines3 PPO 算法在高速无头仿真环境 PvZSimEnv 中训练策略大脑。
训完自动评估 20 局胜率，并保存到 models/pvz_ppo.zip 供 V3 真实游戏直接加载。
"""
import os
import time
from stable_baselines3 import PPO
from pvz_env import PvZSimEnv

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SIM_DIR)
OUT_MODEL = os.path.join(BASE_DIR, "models", "pvz_ppo.zip")


def evaluate(model, episodes: int = 20):
    env = PvZSimEnv()
    wins = 0
    total_kills = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(int(action))
            done = term or trunc
        if info.get("won"):
            wins += 1
        total_kills += info.get("kills", 0)
    return wins, episodes, total_kills / episodes


def main():
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    env = PvZSimEnv()
    t0 = time.time()
    print("🚀 开始在 PvZSimEnv 中训练 PPO 强化学习策略大脑 (300,000 步, ent_coef=0.02)...", flush=True)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        ent_coef=0.02,
        gamma=0.99,
        device="cpu",
    )
    model.learn(total_timesteps=300_000)
    model.save(OUT_MODEL)
    dt = time.time() - t0

    wins, eps, avg_kills = evaluate(model, 20)
    print(f"🎉 PPO 训练完成！耗时 {dt:.1f}s，模型已保存: {OUT_MODEL}", flush=True)
    print(f"📊 20 局盲测结果: 胜率 {wins}/{eps} ({wins/eps*100:.0f}%), 平均击杀 {avg_kills:.1f} 只僵尸", flush=True)


if __name__ == "__main__":
    main()
