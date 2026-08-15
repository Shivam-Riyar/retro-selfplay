"""Phase 0 benchmark: how fast is this machine, really?

Why this file exists
--------------------
Every training budget in this project (1M baseline steps in Phase 2, 8x400k
self-play steps in Phase 3) is derived from a measured steps/sec number, not a
guess. If the machine is 3x slower than hoped, we shrink scope now instead of
discovering it mid-Phase-3.

Three separate measurements, because three different things cost time:
1. Raw emulator throughput: one env, random actions, no neural network.
2. The same under SubprocVecEnv for n_envs in {1, 2, 4, 6, 8} — how well the
   emulator parallelises across worker processes on this CPU.
3. PPO's neural-network cost on cpu vs mps, split into its two phases:
   rollout forward passes (batch of n_envs, thousands of small calls) and the
   gradient update (a few large batched calls). These favour different
   devices, which is exactly why we measure instead of assuming.

The PPO timing runs on a synthetic env whose step() returns a cached frame,
so the emulator's cost can't pollute the network numbers. Every timed window
is the median of 3 runs: single sub-second timings on a busy macOS vary by a
few percent, enough to flip conclusions like "6 workers beat 8". At the end
everything is combined into an estimated minutes-per-1M-agent-steps per
device. It is an estimate; Phase 2 training reports the true rate.

Usage:
    python benchmark.py                       # full run, ~4-6 minutes
    python benchmark.py --game Airstriker-Genesis-v0 --devices cpu
"""

import argparse
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

# Phase 2 will use frame skip 4 (act once per 4 emulator frames), so
# 1 agent step = 4 emulator steps. Used only to convert units in the report.
FRAME_SKIP = 4
# Phase 2 PPO settings that determine how often an update happens.
N_STEPS, N_ENVS = 512, 6
STEPS_PER_UPDATE = N_STEPS * N_ENVS  # 3072 agent steps between updates


def median_of_3(timed_fn):
    """Run a timing function 3 times, return the median result."""
    return sorted(timed_fn() for _ in range(3))[1]


def make_retro_env_fn(game):
    """Return a picklable zero-arg env factory for SubprocVecEnv workers.

    SB3's SubprocVecEnv on macOS uses the forkserver start method (spawn as
    fallback), never fork: this factory is cloudpickled across a process
    boundary and workers do not inherit our live objects. That is why every
    entry point needs an `if __name__ == "__main__"` guard, and why Phase 3
    must load opponents from disk inside the worker. Torch does end up
    imported in every worker (the forkserver preloads this module), but
    workers fork copy-on-write from that preload, so its ~250MB is shared
    rather than paid per worker.
    """
    def _init():
        import stable_retro as retro
        return retro.make(game=game, render_mode="rgb_array")
    return _init


def bench_single_env(game, n_steps):
    """Raw emulator steps/sec, one env, random actions."""
    import stable_retro as retro
    env = retro.make(game=game, render_mode="rgb_array")
    env.reset(seed=0)
    for _ in range(50):  # warmup
        env.step(env.action_space.sample())

    def timed_window():
        start = time.perf_counter()
        for _ in range(n_steps):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()
        return n_steps / (time.perf_counter() - start)

    fps = median_of_3(timed_window)
    env.close()
    return fps


def bench_vec_env(game, n_envs, n_steps_per_env):
    """Total emulator steps/sec across n_envs SubprocVecEnv workers.

    Fresh random actions every step, same as the single-env benchmark —
    replaying one fixed action array would be a different workload (a held
    START button can park the game in a menu, which emulates at a different
    speed than live play).
    """
    venv = SubprocVecEnv([make_retro_env_fn(game) for _ in range(n_envs)])
    venv.reset()

    def random_actions():
        return np.stack([venv.action_space.sample() for _ in range(n_envs)])

    for _ in range(20):  # warmup
        venv.step(random_actions())  # VecEnv auto-resets finished episodes

    def timed_window():
        start = time.perf_counter()
        for _ in range(n_steps_per_env):
            venv.step(random_actions())
        return n_envs * n_steps_per_env / (time.perf_counter() - start)

    fps = median_of_3(timed_window)
    venv.close()
    return fps


class RandomImageEnv(gym.Env):
    """Synthetic stand-in for a preprocessed retro env.

    Same interface Phase 2 training will see (84x84, 4 stacked grayscale
    frames, channel-first, Discrete actions), but step() returns one cached
    random frame, so stepping costs ~nothing and timing PPO on it isolates
    the network cost. Sampling a fresh observation every step would cost
    ~0.26ms a call — 40-60% of the very rollout time we want to attribute
    to the network.
    """
    def __init__(self):
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
        self.action_space = gym.spaces.Discrete(12)
        self._obs = self.observation_space.sample()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._obs, {}

    def step(self, action):
        return self._obs, 0.0, False, False, {}


def bench_ppo(device):
    """Time one PPO rollout and one gradient update on the given device.

    Uses two internal SB3 methods (collect_rollouts / train) so the two phases
    can be timed separately; the public learn() lumps them together. Each phase
    runs once untimed as warmup (first MPS calls compile compute graphs).
    """
    venv = DummyVecEnv([RandomImageEnv for _ in range(N_ENVS)])
    model = PPO("CnnPolicy", venv, n_steps=N_STEPS, batch_size=256, n_epochs=4,
                device=device, verbose=0)
    _, callback = model._setup_learn(total_timesteps=10**9)
    callback.on_training_start(locals(), globals())

    def rollout():
        model.collect_rollouts(model.env, callback, model.rollout_buffer,
                               n_rollout_steps=N_STEPS)

    def timed(fn):
        start = time.perf_counter()
        fn()
        # MPS ops are asynchronous; without a sync the clock stops before the
        # GPU finishes and the numbers flatter mps.
        if device == "mps":
            torch.mps.synchronize()
        return time.perf_counter() - start

    timed(rollout); timed(model.train)  # warmup, untimed
    rollout_sec = median_of_3(lambda: timed(rollout))
    update_sec = median_of_3(lambda: timed(model.train))
    venv.close()
    return rollout_sec, update_sec


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--game", default="Airstriker-Genesis-v0")
    parser.add_argument("--single-steps", type=int, default=2000)
    parser.add_argument("--vec-steps", type=int, default=500,
                        help="timed steps per env in the SubprocVecEnv sweep")
    parser.add_argument("--devices", default="cpu,mps")
    args = parser.parse_args()

    # Validate devices now, not after a multi-minute emulator sweep.
    devices = []
    for device in [d.strip() for d in args.devices.split(",") if d.strip()]:
        if device not in ("cpu", "mps"):
            parser.error(f"unknown device {device!r} (choose from: cpu, mps)")
        if device == "mps" and not torch.backends.mps.is_available():
            print("skipping mps: not available on this machine")
            continue
        devices.append(device)
    if not devices:
        parser.error("no usable device to benchmark")

    print(f"single raw env ({args.game}):")
    fps = bench_single_env(args.game, args.single_steps)
    print(f"  {fps:,.0f} emulator steps/sec\n")

    print("SubprocVecEnv sweep (total emulator steps/sec, median of 3):")
    vec_fps = {}
    for n in (1, 2, 4, 6, 8):
        vec_fps[n] = bench_vec_env(args.game, n, args.vec_steps)
        print(f"  n_envs={n}: {vec_fps[n]:,.0f}")

    print("\nPPO network cost (synthetic env, n_steps=512, 6 envs, batch 256):")
    ppo_times = {}
    for device in devices:
        ppo_times[device] = bench_ppo(device)
        r, u = ppo_times[device]
        print(f"  {device}: rollout {r:.1f}s + update {u:.1f}s "
              f"per {STEPS_PER_UPDATE} agent steps")

    # Combine into the number that sizes the whole project. Per 1M agent steps:
    # emulator time (4 raw frames per agent step at the n_envs=6 rate) plus
    # PPO's rollout-forward and update time, ~326 updates per million steps.
    # The emulator term is a conservative ceiling: this sweep pays one
    # inter-process round trip per raw frame, while Phase 2 runs frame skip
    # inside the workers and pays one round trip per 4 frames.
    emu_sec = 1e6 * FRAME_SKIP / vec_fps[N_ENVS]
    updates_per_m = 1e6 / STEPS_PER_UPDATE
    print(f"\nestimated minutes per 1M agent steps (frame skip {FRAME_SKIP}, "
          f"{N_ENVS} envs):")
    for device, (r, u) in ppo_times.items():
        total_min = (emu_sec + updates_per_m * (r + u)) / 60
        agent_sps = 1e6 / (total_min * 60)
        print(f"  {device}: ~{total_min:.0f} min  (~{agent_sps:,.0f} agent steps/sec)")
    print("\n(estimate, biased slow: emulator and network are timed separately "
          "so their overlap is lost, and the emulator term overpays IPC 4x "
          "vs in-worker frame skip; Phase 2 reports the real rate)")


if __name__ == "__main__":
    main()
