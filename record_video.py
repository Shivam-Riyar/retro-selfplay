"""Phase 4 demo artifact: record the newest generation fighting generation 0.

Why this file exists
--------------------
Numbers say the agent improved; the video shows what "improved" looks like —
spacing, anti-airs, whatever it actually learned. Also the fastest sanity
check for reward hacking: if the win-rate matrix looks great but the video
shows two fighters twitching in a corner, believe the video.

Writes results/videos/<p1>-vs-<p2>-episode-N.mp4 via Gymnasium's RecordVideo
(full-resolution RGB at real-time speed, one recorded frame per agent step).
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from env_utils import make_env, wrap_vec
from opponent import SnapshotPolicy, SnapshotPool


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--game", default="MortalKombatII-Genesis-v0")
    parser.add_argument("--state", default=None)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--p1", default=None, help="P1 zip (default: newest gen)")
    parser.add_argument("--p2", default=None, help="P2 zip (default: gen_000)")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--out", default="results/videos")
    parser.add_argument("--render", action="store_true",
                        help="watch live in a window (real-time) instead of "
                             "recording mp4s")
    args = parser.parse_args()

    pool = SnapshotPool.from_dir(args.models_dir)
    p1_path = args.p1 or pool.paths[-1]
    p2_path = args.p2 or pool.paths[0]
    matchup = f"{Path(p1_path).stem}-vs-{Path(p2_path).stem}"
    video_dir = None if args.render else os.path.join(args.out, matchup)
    print(f"P1 {Path(p1_path).stem} vs P2 {Path(p2_path).stem}, "
          f"{args.episodes} episodes -> "
          + ("live window" if args.render else f"{video_dir}/"))

    p1 = PPO.load(p1_path, device="cpu")
    opponent = SnapshotPolicy(PPO.load(p2_path, device="cpu"))
    venv = wrap_vec(DummyVecEnv([make_env(
        args.game, state=args.state, players=2, opponent=opponent,
        seed=0, video_dir=video_dir, render=args.render)]))

    obs = venv.reset()  # reset once; the vec env auto-resets between episodes
    for episode in range(args.episodes):
        done, total = False, 0.0
        while not done:
            action, _ = p1.predict(obs, deterministic=False)
            obs, reward, dones, _ = venv.step(np.atleast_1d(action))
            total += float(reward[0])
            done = bool(dones[0])
            if args.render:
                time.sleep(4 / 60)  # 4 emulator frames per step = real time
        result = "P1 wins" if total > 0 else "draw" if total == 0 else "P2 wins"
        print(f"episode {episode}: {result} (health differential {total:+.0f})")
    try:
        venv.close()
    except AttributeError:
        pass  # pyglet Cocoa window-close bug, same as smoke_test.py

    if video_dir is not None:
        # RecordVideo also captures stub clips for the env-construction reset
        # and the auto-reset after the final episode; drop the near-empty files.
        for clip in Path(video_dir).glob("*.mp4"):
            if clip.stat().st_size < 50_000:
                clip.unlink()
        print(f"videos in {video_dir}/")


if __name__ == "__main__":
    main()
