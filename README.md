# retro-selfplay

Two agents learn a 2-player Sega Genesis fighting game by playing against each
other, with a tournament + Elo pipeline to measure whether they actually got
better. Built to learn RL, not to win a benchmark: everything is optimized for
readability, ~600 lines total, flat file layout.

Stack: [stable-retro](https://stable-retro.farama.org/) (Farama fork of
gym-retro) + [stable-baselines3](https://stable-baselines3.readthedocs.io/) PPO.
Target machine: MacBook Pro, Apple M3, 16 GB (arm64, no CUDA).

## Setup

```bash
python3 -m venv .venv            # Python 3.14 works; 3.10+ required
.venv/bin/pip install -r requirements.txt
.venv/bin/python smoke_test.py   # should print spaces, info dict, reward info
```

No source build needed: stable-retro 1.0.1 ships an arm64 wheel for
Python 3.14 and the plain pip install works on Apple Silicon.

### ROMs

Only public-domain Airstriker is bundled. For Mortal Kombat II, supply your own
dump and import it:

```bash
.venv/bin/python -m stable_retro.import /path/to/your/roms
```

The integration is named `MortalKombatII-Genesis-v0` (note: not `MortalKombat2`;
that name is the Arcade version).

## Layout

```
smoke_test.py         # phase 0-1: interrogate an env before building on it
benchmark.py          # phase 0: measure this machine, size all training budgets
env_utils.py          # phase 2: discretizer, preprocessing, env factory
opponent.py           # phase 2-3: OpponentWrapper, RandomPolicy, SnapshotPool
train_baseline.py     # phase 2: PPO vs random opponent
train_selfplay.py     # phase 3: generational self-play
tournament.py         # phase 4: round-robin + Elo
record_video.py       # phase 4: demo video
models/               # saved policies
results/              # tournament plots
```

## Phase 0 findings (facts verified at runtime, 2026-08-15)

The project brief's API guesses, checked against the installed package:

- Import name is `stable_retro`. `import retro` still works but is deprecated
  (the brief was right that `stable_retro` is the one to use).
- Game IDs carry a `-v0` suffix: `Airstriker-Genesis-v0`,
  `MortalKombatII-Genesis-v0`. Confirmed.
- **Not in the brief:** `make()` defaults to `render_mode="human"`, which opens
  a Cocoa window and crashes pyglet on `close()` on macOS. Every env in this
  project passes `render_mode="rgb_array"`.
- `step()` uses the gymnasium 5-tuple: `(obs, reward, terminated, truncated,
  info)`. Reward is a plain float for 1 player.
- Genesis obs is `Box(0, 255, (224, 320, 3), uint8)`; actions are
  `MultiBinary(12)` (12 pad buttons).
- MPS is available on this machine; whether it beats CPU is measured, not
  assumed (see benchmark).

Benchmark results (M3 MacBook Pro, this repo's `benchmark.py`):

All timing points are medians of 3 windows (single sub-second timings on
macOS drift a few percent run to run):

- Single raw env: ~3,700 emulator steps/sec.
- SubprocVecEnv sweep, total emulator steps/sec: 1 env → 2,191; 2 → 3,243;
  4 → 4,365; **6 → 4,982 (peak)**; 8 → 4,520. Adding workers 7–8 buys nothing
  (some runs 6 and 8 measure as tied) — they oversubscribe the 8 cores, so 6
  stays the default. Note n_envs=1 under SubprocVecEnv (2,191) is well below
  the in-process env (3,700): that gap is inter-process round-trip overhead.
- PPO network cost per 3072-step update cycle (synthetic cached-frame env):
  cpu rollout 0.4s + update 5.7s; mps rollout 1.0s + update 1.2s. MPS loses
  ~2.5x on rollout (thousands of tiny batch-of-6 forward passes, per-call
  transfer overhead) but wins ~4.7x on the batched update — a net win, so
  **mps is the default training device**, with `--device` as a flag.
- **End to end: ~25 min per 1M agent steps on mps (~650 agent steps/sec);
  ~46 min on cpu.** Somewhat below the hoped 800–2,000 steps/sec range. The
  emulator is not the problem (alone it supports ~1,250 agent steps/sec at 6
  envs, inside the expected band); the NatureCNN forward+backward is what
  drags it down. The estimate is also biased slow — it bills one IPC round
  trip per emulator frame, while Phase 2's in-worker frame skip pays one per
  4 frames — so the real rate should land at or above ~650.
  Consequence: Phase 2's 1M-step baseline is ~25 min of wall clock, and
  Phase 3's 3.2M steps lands around 1.5–2h once opponent inference is added.

## Concepts (growing notes, one section per phase)

### Phase 0 — measure before you size

- **The environment is half the system.** `smoke_test.py` exists because most
  "RL bugs" are environment bugs: wrong reward wiring, wrong done condition,
  an info dict that doesn't expose what you think. The integration's
  `data.json` (RAM address -> named variable) and `scenario.json` (reward/done
  defined over those variables) are the ground truth for what the agent is
  actually being paid to do — read them before training.
- **Budgets come from measurement, not vibes.** Every later training budget is
  derived from `benchmark.py`'s steps/sec. The benchmark separates three costs
  that scale differently: raw emulator speed, how it parallelises across
  worker processes, and the neural network's rollout-vs-update cost on cpu vs
  mps. Small frequent forward passes (rollout) and large batched backprop
  (update) favour different devices — that's why cpu vs mps is an empirical
  question, especially with MPS's per-call transfer overhead.
- **macOS worker processes don't inherit your live objects.** SB3's
  `SubprocVecEnv` uses the forkserver start method on macOS (spawn as
  fallback — never plain fork): a server process preloads `__main__` once and
  workers fork copy-on-write from it, with env factories cloudpickled across
  the boundary. Verified against the installed SB3 2.9.0 source and a live
  probe. Consequences: every entry point needs an `if __name__ == "__main__":`
  guard, and (Phase 3) opponents must be loaded from disk inside the worker,
  never passed as live objects. Torch's ~250MB does get imported into workers
  (the preload includes it) but is COW-shared, not paid per worker. Workers
  that *run* torch must call `torch.set_num_threads(1)` or six workers all
  fight for all eight cores.
