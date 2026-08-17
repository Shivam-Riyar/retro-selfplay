"""Phase 3: self-play — the opponent is now past versions of the agent itself.

Why this file exists
--------------------
Phase 2's agent went 20/20 against a random opponent — by finding one recipe
randomness can never punish. To force real skill the opposition has to
improve too. Generational self-play does that without ever training two
networks at once: train, freeze a copy into the pool, train against the
pool, freeze again, repeat. The learner only ever faces frozen policies
(they're just part of the environment), yet the environment gets harder
every generation, because the frozen policies are its own past selves.

The two ideas worth internalizing here:

1. Why sample opponents from the whole POOL, not just the newest snapshot —
   see SnapshotPool's docstring in opponent.py: catastrophic forgetting and
   cycling. One line: facing your whole history forces improvements to be
   cumulative instead of circular.

2. Why the reward curve is close to useless from here on. The opponent
   distribution shifts under the learner every generation. A flat
   ep_rew_mean can mean "not learning" or "improving exactly as fast as its
   opponents" — indistinguishable. A rising one can just mean the sampled
   opponents happened to be old and weak. Only an external yardstick can
   answer "is it better?", which is exactly what Phase 4's round-robin
   tournament and Elo ratings are for. Until then, treat the curves as a
   liveness check, not a progress bar.

Practical macOS notes baked in below: a fresh SubprocVecEnv per generation
(the boring way to hand workers the grown pool), snapshots loaded from disk
inside the workers (spawn/forkserver — live models can't cross), and a
checkpoint after every generation so killing the run keeps everything.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from env_utils import make_env, wrap_vec
from opponent import RandomPolicy, SnapshotOpponentPicker, SnapshotPool


def build_venv(args, pool):
    """Fresh vec env whose opponents come from the current pool.

    Rebuilt from scratch every generation: workers snapshot the pool's path
    list at construction, and a couple of seconds of process startup per
    generation is far simpler than pushing pool updates into live workers.
    Generation 0 has an empty pool and trains against RandomPolicy instead.
    """
    fns = []
    for rank in range(args.n_envs):
        if len(pool) == 0:
            opp = {"opponent": RandomPolicy(seed=1000 + rank)}
        else:
            opp = {"opponent_picker": SnapshotOpponentPicker(pool, seed=1000 + rank)}
        fns.append(make_env(args.game, state=args.state, players=2,
                            seed=rank, **opp))
    return wrap_vec(SubprocVecEnv(fns))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--game", default="MortalKombatII-Genesis-v0")
    parser.add_argument("--state", default=None)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--steps-per-gen", type=int, default=400_000)
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--videos", default=True,
                        action=argparse.BooleanOptionalAction,
                        help="after each generation, record one round vs the "
                             "newest frozen opponent to results/videos/progress/ "
                             "(--no-videos to skip)")
    parser.add_argument("--challenger", action="store_true",
                        help="train a FRESH agent against the existing gen_* "
                             "pool, which stays frozen — an 'exploiter' run. "
                             "Tests whether the lineage's plateau was a real "
                             "strategy ceiling or just a stale lineage: the "
                             "newborn starts at full exploration entropy.")
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    pool = SnapshotPool.from_dir(args.models_dir)
    prefix = "challenger" if args.challenger else "gen"
    model = None
    if args.challenger:
        # Opponents: the finished gen pool, frozen. The challenger's own
        # snapshots are named challenger_* and never join the pool — it is a
        # pure exploiter, not a new self-play lineage. Because the opponent
        # distribution is FIXED, ep_rew_mean is trustworthy again in this
        # mode: rising reward genuinely means the challenger is improving.
        assert len(pool) > 0, "challenger mode needs existing gen_*.zip"
        own = [str(p) for p in
               sorted(Path(args.models_dir).glob("challenger_*.zip"))]
        start_gen = len(own)
        if start_gen > 0:
            print(f"resuming challenger from {own[-1]}")
            model = PPO.load(own[-1], device=args.device)
    else:
        start_gen = len(pool)
        if start_gen > 0:
            # Resume: gen_*.zip already on disk (a killed run keeps its
            # checkpoints). Continue training the newest snapshot.
            print(f"resuming: found {start_gen} snapshot(s), "
                  f"continuing from {pool.paths[-1]}")
            model = PPO.load(pool.paths[-1], device=args.device)

    for gen in range(start_gen, args.generations):
        venv = build_venv(args, pool)
        opponents = "RandomPolicy" if len(pool) == 0 else f"pool of {len(pool)}"
        print(f"\n=== generation {gen}: {args.steps_per_gen:,} steps "
              f"vs {opponents} ===")

        if model is None:
            # Same untuned hyperparameters as the baseline (project brief).
            model = PPO(
                "CnnPolicy", venv,
                n_steps=512, batch_size=256, n_epochs=4, learning_rate=2.5e-4,
                clip_range=0.2, ent_coef=0.01, gamma=0.99, gae_lambda=0.95,
                device=args.device, verbose=1, tensorboard_log="runs",
            )
        else:
            model.set_env(venv)

        start = time.perf_counter()
        # reset_num_timesteps=False: one continuous x-axis across generations
        # in TensorBoard instead of eight overlapping curves.
        model.learn(total_timesteps=args.steps_per_gen,
                    reset_num_timesteps=False, tb_log_name=prefix)
        minutes = (time.perf_counter() - start) / 60
        fps = args.steps_per_gen / (minutes * 60)

        path = os.path.join(args.models_dir, f"{prefix}_{gen:03d}.zip")
        video_opponent = pool.paths[-1] if len(pool) else None
        model.save(path)
        if not args.challenger:
            pool.add(path)  # challengers never join their own opponent pool
        venv.close()
        print(f"{prefix} {gen} done in {minutes:.1f} min ({fps:,.0f} fps), "
              f"saved {path}")

        if args.videos and video_opponent:
            # One recorded round per generation: this snapshot vs the newest
            # frozen opponent (the champion in challenger mode, the previous
            # generation otherwise). Subprocess so a video hiccup can never
            # kill a training run; skipped for generation 0 vs RandomPolicy.
            cmd = [sys.executable, "record_video.py", "--p1", path,
                   "--p2", video_opponent, "--episodes", "1",
                   "--out", "results/videos/progress", "--game", args.game]
            if args.state:
                cmd += ["--state", args.state]
            subprocess.run(cmd, check=False)

    print(f"\n{prefix} run complete. tournament.py picks up gen_* and "
          f"challenger_* snapshots automatically for win rates and Elo.")


if __name__ == "__main__":
    main()
