# retro-selfplay

Two agents learn a 2-player Sega Genesis fighting game by playing against each
other, with a tournament + Elo pipeline to measure whether they actually got
better. Built to learn RL, not to win a benchmark: everything is optimized for
readability — small flat file layout, docstrings that teach, no infrastructure.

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

## Phase 1 findings (2-player plumbing, verified on the real game)

- `players=2` works via `retro.make(..., players=2)`. Action space becomes the
  concatenation of both pads: `MultiBinary(24)` (P1 = indices 0–11, P2 =
  12–23). Observation stays one shared screen image. All as the brief hoped.
- `metadata.json` has a `default_player_state` list indexed by player count —
  `players=2` auto-loads `Level1.LiuKangVsJax.2P`. No manual state wrangling.
- **Reward with 2 players is a scalar by default** (P1's reward only) — a
  deliberate stable-retro choice for SB3 compatibility. Setting
  `env.multi_rewards = True` returns the per-player list the brief described.
- **The shipped scenario is NOT symmetric — P2's reward is always 0.0.**
  Per-player rewards require a `"rewards"` array in scenario.json (see
  Pong-Atari2600-v0 for the pattern); MK II ships only the singular `"reward"`
  (P1's spec). This is the failure mode the brief predicted, in its most
  extreme form.
- **Why this doesn't hurt us:** P1's reward is a pure zero-sum health
  differential (+d when the enemy loses d health, −d when P1 does; verified
  over thousands of random steps). So P2's true reward is exactly `-r1` —
  no custom scenario, no RAM math. And training only ever needs P1's scalar:
  the learner always sits in the P1 seat of `OpponentWrapper`, and the frozen
  opponent doesn't receive rewards at all.
- Episode = one round: done fires when either health reaches 0 (~2,200 raw
  frames under random play, ~35s of game time). Health runs 120 → 0; `info`
  also exposes `rounds_won`, `wins`, and both fighters' x/y positions —
  enough to compute win/loss for Phase 4 tournaments.

## Tournament results (8 generations × 400k steps, 20 episodes/pairing, 2026-08-15)

Elo: rand 761 · g0 937 · g1 999 · g4 992 · g5 1030 · g7 1056 · g6 1057 ·
g3 1084 · g2 1085. Later generation beat earlier in 61% of matchups.
Read of the matrix (`results/winrate.png`):

- **Self-play worked in absolute terms.** Every generation beats the random
  anchor by a wide margin (0.65–1.00), and the anchor sits 175+ Elo below the
  weakest generation. The steep climb is g0 → g2: +148 Elo in two generations.
- **Then it plateaus.** g2–g7 form a ~1030–1085 cluster whose internal gaps
  (≈30 Elo ≈ 54% expected win rate) are within noise at 20 episodes/pairing.
  After generation 2, more self-play stopped buying measurable strength —
  "which of g2–g7 is best" is not answerable from this data, and possibly not
  well-posed at all.
- **Mild non-transitivity, one weak generation.** No dramatic A>B>C>A cycles;
  the 61% figure is driven by mid-training g2/g3 punching above their era
  (g2's row never drops below 0.50 — unbeaten on average) and by g4 landing
  weak (loses 0.28 to g2, 0.33 to g7, yet handles g0/random fine).
- ~~**Later generations overfit the pool** (g1 0.85 vs random, g5/g7 only
  0.65)~~ — **REFUTED at n=100; the trend actually runs the other way**
  (see the verification in the extension section). Kept, struck through, as
  the project's best lesson: 20-episode win rates lie confidently.

## Extension: the challenger experiment (2026-08-16)

A fresh agent ("exploiter") trained from scratch against the frozen gen pool,
4 × 400k steps. Question: was the lineage's plateau a strategy ceiling or a
stale lineage? Results (second full tournament, 13 contestants):

- **The ceiling reproduced.** The challenger climbed into the same
  1030–1075 band (c1 1072, c3 1060) and never broke above the lineage
  (g7 topped this run at 1110). Two independent lineages plateauing in the
  same band is much stronger evidence of a genuine ceiling — under these
  hyperparameters — than one lineage's plateau was.
- **The pool is a powerful curriculum.** At equal training steps, challenger
  generations rate far above their lineage counterparts: c0 991 vs g0 807
  (+184 Elo after 400k), c1 1072 vs g1 955 (+117 after 800k). Training
  against graded, ready-made opposition is much faster than bootstrapping
  from random — the lineage spent its early millions of steps building the
  curriculum the challenger got for free.
- **Noise lesson learned.** Between the two tournaments (both 20
  episodes/pairing), g7-vs-random moved 0.65 → 0.90 and the g-cluster
  reordered (g2 1085 → 1032; g7 1056 → 1110). A cell's error bar at n=20 is
  roughly ±0.11, and Elo differences under ~40 points are not stable. Cluster
  *membership* is a robust finding; ordering inside the cluster is not.
- **Verification run (n=100 per agent vs random):** g1 0.59, g5 0.66,
  g7 0.85, c3 0.83. The "later gens overfit vs random" story from the first
  tournament is not just noise-weakened — it's *inverted*: robustness against
  random improves with generations. Both n=20 readings (g1 at 0.85, g7 at
  0.65) were flukes pointing in opposite directions. One 20-minute rerun
  killed a finding that was one paste away from a blog post.
- **The 0.50 wall, resolved:** 40 games between strong pairs produced
  40 KOs and zero draws. Those exact-0.50 cells are genuine coin-flip
  matchups between peers, not timer stalemates. No turtling epidemic.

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
### Phase 4 — measuring what reward curves can't

- **A fixed anchor makes ratings meaningful.** Every snapshot plays every
  other, plus `RandomPolicy` — the one opponent no training run can move. If
  Elo drifts up against the anchor, that's absolute progress, not two agents
  redefining the scale between themselves.
- **Triangular vs rock-paper-scissors.** If the win-rate matrix is roughly
  triangular (later generations beat earlier ones nearly everywhere),
  learning was monotone. If early generations upset late ones, the game has
  non-transitive structure and "which agent is best" is not a well-posed
  question. Both are legitimate findings — the tournament prints which one
  you got, and the second is *common in real fighting games*.
- **Seats aren't symmetric, so swap them.** The learner always trained in the
  P1 seat (Liu Kang in the default state); snapshots only ever played P2
  (Jax) as frozen opponents. Every pairing therefore runs half its episodes
  in each orientation, and a contestant's score aggregates across seats.
- **Believe the video over the matrix.** `record_video.py` is the fastest
  check against reward hacking: great numbers + a video of two fighters
  twitching in a corner = the numbers are measuring the wrong thing.

### Phase 3 — self-play against your own past

- **Self-play without ever training two networks.** Train, freeze a copy into
  the pool, rebuild envs against the pool, repeat. The learner only ever sees
  frozen opponents (part of the environment, no gradients, no rewards), yet
  the curriculum hardens every generation because the opponents are its own
  past selves.
- **Why a pool, not the newest self:** two classic failures. *Catastrophic
  forgetting* — train only against the current self and the moves that beat
  older selves decay, because nothing exercises them. *Cycling* — A beats B,
  B' beats A', A'' beats B''… both "improving" against each other while
  getting no absolutely stronger. Sampling the whole history (80% uniform,
  20% newest) forces improvements to be cumulative.
- **The reward curve is now nearly meaningless.** The opponent distribution
  shifts every generation: flat `ep_rew_mean` can mean "not learning" *or*
  "improving in lockstep with the pool"; rising can just mean weak sampled
  opponents. From here the curves are a liveness check, not a progress bar —
  Phase 4's tournament is the honest yardstick.
- **macOS mechanics:** fresh `SubprocVecEnv` per generation (workers snapshot
  the pool's path list at construction — simpler than live updates); workers
  load opponent zips from disk themselves (live models can't cross a
  spawn/forkserver boundary) through a per-process LRU cache of 3; opponent
  inference on CPU under `torch.inference_mode()`. Measured cost: ~20% fps
  (~730 → ~600), far below the worst case the brief feared.
- **Checkpoint = the snapshot itself.** Killing the run keeps every finished
  generation; rerunning auto-resumes from the newest `gen_*.zip`. Flip side:
  a *fresh* self-play run requires deleting (or moving) `models/gen_*.zip`.

### Phase 2 — one learner, one frozen opponent

- **Player 2 is just part of the environment.** `OpponentWrapper` is the whole
  trick behind self-play: it holds a frozen policy for the P2 pad, so from
  P1's seat the 2-player game is an ordinary single-agent env and unmodified
  PPO trains on it. Frozen means frozen — the opponent never gets gradients
  or rewards; making it stronger later means swapping the snapshot (Phase 3),
  not training it.
- **Shrink the action space before shrinking anything else.**
  `MultiBinary(12)` is 4096 mostly-meaningless actions; the `Discretizer`'s 14
  hand-picked combos encode "these are the moves that exist" so PPO doesn't
  spend a sample budget discovering it. Both players draw from the same combo
  table — a mirror match must be fair, and "beats random" should mean
  outplaying a legal opponent.
- **Frame skip ≠ frame stack.** Skip (act every 4th frame, wrapper in
  `env_utils.py`) buys cheaper decisions and a shorter credit-assignment
  horizon. Stack (`VecFrameStack(4)` in the trainer) buys back the motion
  information a single frame lacks. One is about cost, the other about
  observability; you generally want both.
- **The reward curve is trustworthy here — enjoy it while it lasts.** Against
  a *fixed* opponent, rising `ep_rew_mean` genuinely means improvement. Phase
  3 destroys this property: the opponent moves underneath you, and the curve
  stops meaning anything (that's why Phase 4 exists).

### Phase 1 — know your two-player contract

- **A "2-player env" is just a wider action vector and a question about
  reward.** The screen is shared, the action space concatenates, and the only
  genuinely new design question is *who gets paid what*. Always check reward
  symmetry empirically before self-play: a scenario that pays both players the
  same (or pays one of them nothing, as here) silently breaks the "my gain is
  your loss" assumption self-play rests on.
- **Zero-sum rewards are self-play's foundation.** Because P1's reward here is
  a health differential, negating it gives P2's exact reward. If the reward
  had non-zero-sum terms (score bonuses, time bonuses), `-r1` would be wrong
  and we'd have to build both players' rewards from `info` RAM values instead.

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
