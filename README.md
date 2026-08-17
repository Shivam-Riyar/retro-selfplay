# retro-selfplay

Two agents teach themselves a 2-player Sega Genesis fighting game by facing
off against each other; a tournament + Elo pipeline then checks whether that
self-play actually made them stronger. The goal here is learning RL, not
chasing a leaderboard, so everything favors readability: a small flat file
layout, docstrings meant to teach, and no extra infrastructure.

Built on [stable-retro](https://stable-retro.farama.org/) (the Farama fork of
gym-retro) and PPO from [stable-baselines3](https://stable-baselines3.readthedocs.io/).
Developed and benchmarked on a MacBook Pro with an Apple M3 chip and 16 GB
RAM (arm64, no CUDA).

## Setup

```bash
python3 -m venv .venv            # Python 3.14 works; 3.10+ required
.venv/bin/pip install -r requirements.txt
.venv/bin/python smoke_test.py   # should print spaces, info dict, reward info
```

No compiling from source is needed — stable-retro 1.0.1 ships an arm64 wheel
for Python 3.14, so a plain pip install just works on Apple Silicon.

### ROMs

The repo bundles only the public-domain Airstriker ROM. To use Mortal Kombat
II, provide your own dump and import it:

```bash
.venv/bin/python -m stable_retro.import /path/to/your/roms
```

Note the integration's name: `MortalKombatII-Genesis-v0`, not
`MortalKombat2` — that name belongs to the Arcade version.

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

Here's how the project brief's assumptions about the API held up against the
installed package:

- The import name is `stable_retro`; `import retro` still works but is
  deprecated — the brief correctly called `stable_retro` as the one to use.
- Confirmed: game IDs carry a `-v0` suffix, e.g. `Airstriker-Genesis-v0` and
  `MortalKombatII-Genesis-v0`.
- **Missing from the brief:** `make()` defaults to `render_mode="human"`,
  which pops open a Cocoa window and crashes pyglet on `close()` under
  macOS. Every env in this project explicitly passes
  `render_mode="rgb_array"` to avoid it.
- `step()` returns the gymnasium 5-tuple `(obs, reward, terminated,
  truncated, info)`; for a single player, reward is a plain float.
- The Genesis observation space is `Box(0, 255, (224, 320, 3), uint8)`, and
  actions are `MultiBinary(12)` — one bit per pad button.
- MPS is available on this machine, but whether it actually beats CPU is
  something the benchmark measures rather than assumes.

Benchmark results, from this repo's `benchmark.py` on an M3 MacBook Pro:

Every timing point below is a median of 3 windows — single sub-second
timings on macOS drift by a few percent between runs:

- A single raw env manages roughly 3,700 emulator steps/sec.
- Sweeping `SubprocVecEnv` worker counts, total emulator steps/sec: 1 env →
  2,191; 2 → 3,243; 4 → 4,365; **6 → 4,982 (peak)**; 8 → 4,520. Workers 7 and
  8 add nothing (some runs even tie 6 and 8) since they oversubscribe the 8
  available cores, so 6 remains the default. Worth noting: n_envs=1 under
  `SubprocVecEnv` (2,191) sits well below the in-process env (3,700) — that
  gap is pure inter-process round-trip overhead.
- PPO's network cost per 3072-step update cycle, measured on a synthetic
  cached-frame env: CPU spends 0.4s on rollout + 5.7s on update; MPS spends
  1.0s on rollout + 1.2s on update. MPS is ~2.5x slower on rollout (thousands
  of tiny batch-of-6 forward passes, each paying per-call transfer overhead)
  but ~4.7x faster on the batched update — net, MPS wins, which is why
  **mps is the default training device**, overridable via the `--device`
  flag.
- **End to end: roughly 25 minutes per 1M agent steps on MPS (~650 agent
  steps/sec), versus ~46 minutes on CPU.** That's somewhat below the
  hoped-for 800–2,000 steps/sec range, but the emulator isn't the
  bottleneck — alone, it supports ~1,250 agent steps/sec at 6 envs, well
  inside the expected band. The NatureCNN's forward and backward passes are
  what drag the rate down. This estimate also skews pessimistic: it bills
  one IPC round trip per emulator frame, while Phase 2's in-worker frame
  skip only pays for one every 4 frames, so the real throughput should sit
  at or above ~650. Practically, this means Phase 2's 1M-step baseline costs
  about 25 minutes of wall clock, and Phase 3's 3.2M steps should land
  around 1.5–2 hours once opponent inference is folded in.

## Phase 1 findings (2-player plumbing, verified on the real game)

- Passing `players=2` to `retro.make(...)` works as expected: the action
  space becomes the concatenation of both pads, `MultiBinary(24)` (P1
  occupies indices 0–11, P2 occupies 12–23), while the observation stays a
  single shared screen image — exactly what the brief hoped for.
- `metadata.json` includes a `default_player_state` list indexed by player
  count, so `players=2` auto-loads `Level1.LiuKangVsJax.2P` with no manual
  state wrangling needed.
- **By default, 2-player reward is a single scalar** — P1's reward only — a
  deliberate stable-retro decision made for SB3 compatibility. Setting
  `env.multi_rewards = True` switches it to the per-player list the brief
  described.
- **The shipped scenario is asymmetric: P2's reward is always 0.0.**
  Per-player rewards need a `"rewards"` array in scenario.json (see
  `Pong-Atari2600-v0` for that pattern), but MK II ships only the singular
  `"reward"` spec, written for P1. This is the exact failure mode the brief
  warned about, in its most extreme form.
- **Why it doesn't matter here:** P1's reward is a pure zero-sum health
  differential — +d when the opponent loses d health, −d when P1 does,
  verified over thousands of random steps. That makes P2's true reward
  exactly `-r1`, with no custom scenario or RAM math required. And training
  only ever needs P1's scalar anyway, since the learner always occupies the
  P1 seat inside `OpponentWrapper` while the frozen opponent receives no
  reward at all.
- An episode is one round: `done` fires the moment either fighter's health
  hits 0 (about 2,200 raw frames, or ~35s of game time, under random play).
  Health counts down from 120 to 0, and `info` also exposes `rounds_won`,
  `wins`, and both fighters' x/y positions — enough to compute win/loss for
  the Phase 4 tournaments.

## Tournament results (8 generations × 400k steps, 20 episodes/pairing, 2026-08-15)

Final Elo ratings: rand 761 · g0 937 · g1 999 · g4 992 · g5 1030 · g7 1056 ·
g6 1057 · g3 1084 · g2 1085 — later generations beat earlier ones in 61% of
matchups. Reading the matrix (`results/winrate.png`):

- **Self-play delivered real, absolute gains.** Every generation beats the
  random anchor by a wide margin (0.65–1.00), and the anchor sits 175+ Elo
  below even the weakest generation. The steepest climb happens early:
  g0 → g2 gains +148 Elo across just two generations.
- **Then progress plateaus.** g2–g7 cluster together in a ~1030–1085 band,
  and the gaps within that cluster (≈30 Elo, ≈54% expected win rate) are
  within the noise floor at 20 episodes/pairing. Past generation 2,
  additional self-play stopped buying measurable strength — this data can't
  say which of g2–g7 is actually best, and the question may not even be
  well-posed.
- **A little non-transitivity, plus one weak generation.** There are no
  dramatic A-beats-B-beats-C-beats-A cycles; the 61% figure mostly reflects
  mid-training g2 and g3 punching above their era (g2's row never drops
  below 0.50 — unbeaten on average across the board) and g4 landing weak
  (it loses 0.28 to g2 and 0.33 to g7, yet still handles g0 and random
  fine).
- ~~**Later generations overfit the pool** (g1 0.85 vs random, g5/g7 only
  0.65)~~ — **refuted at n=100; the real trend runs the opposite direction**
  (see the verification in the extension section below). Left in, struck
  through, because it's the project's best lesson: win rates from
  20-episode samples lie with total confidence.

## Extension: the challenger experiment (2026-08-16)

A fresh agent, the "exploiter," was trained from scratch against the frozen
generation pool for 4 × 400k steps, to answer one question: is the
lineage's plateau a real strategy ceiling, or just a stale lineage? Results
from the second full tournament (13 contestants):

- **The ceiling reproduced.** The challenger climbed into the exact same
  1030–1075 band (c1 1072, c3 1060) and never surpassed the original
  lineage (g7 topped out this run at 1110). Two independent lineages
  hitting the same band is much stronger evidence of a genuine ceiling
  under these hyperparameters than a single lineage's plateau ever was.
- **The opponent pool is itself a strong curriculum.** At matched training
  steps, challenger generations rate far above their lineage counterparts:
  c0 991 vs g0 807 (+184 Elo after 400k), c1 1072 vs g1 955 (+117 after
  800k). Training against graded, ready-made opposition is much faster than
  bootstrapping from random play — the lineage spent its first few million
  steps building exactly the curriculum the challenger got for free.
- **A hard lesson about noise.** Across the two tournaments (both run at 20
  episodes/pairing), g7-vs-random shifted from 0.65 to 0.90, and the
  g-cluster's internal order reshuffled (g2 went 1085 → 1032; g7 went
  1056 → 1110). At n=20, a cell's error bar is roughly ±0.11, so Elo gaps
  under ~40 points just aren't stable. Cluster *membership* holds up as a
  finding; the ordering within a cluster does not.
- **A verification run at n=100 per agent vs. random** gave g1 0.59,
  g5 0.66, g7 0.85, c3 0.83. The first tournament's "later generations
  overfit against random" story doesn't just weaken under more samples —
  it *flips*: robustness against random actually improves with
  generations. Both of the original n=20 readings (g1 at 0.85, g7 at 0.65)
  turned out to be flukes pointing in opposite directions. A single
  20-minute rerun killed a finding that was one paste away from becoming a
  blog post.
- **The 0.50 wall, explained:** 40 games between closely matched pairs
  produced 40 KOs and zero draws. The cells sitting at exactly 0.50 are
  genuine coin-flip matchups between peers, not timer stalemates — there's
  no turtling epidemic here.

## Concepts (growing notes, one section per phase)

### Phase 0 — measure before you size

- **The environment is half the system.** `smoke_test.py` exists because
  most so-called "RL bugs" are actually environment bugs — reward wired
  wrong, a done condition that fires at the wrong time, an info dict that
  doesn't expose what you assume it does. The integration's `data.json`
  (RAM address → named variable) and `scenario.json` (reward/done defined
  over those variables) are the ground truth for what the agent is actually
  being paid to do, so read them before training, not after debugging.
- **Training budgets come from measurement, not intuition.** Every training
  budget used later derives from `benchmark.py`'s steps/sec numbers. The
  benchmark separates three costs that scale in different ways: raw
  emulator speed, how that speed parallelizes across worker processes, and
  the network's rollout-vs-update cost on CPU versus MPS. Small, frequent
  forward passes (rollout) and large batched backprop (update) favor
  different devices, which is exactly why CPU vs MPS has to be settled
  empirically rather than assumed — especially given MPS's per-call
  transfer overhead.
### Phase 4 — measuring what reward curves can't

- **A fixed anchor is what makes the ratings meaningful.** Every snapshot
  plays every other snapshot, plus `RandomPolicy` — the one opponent that
  no amount of training can move. If Elo climbs against that anchor, that's
  genuine absolute progress, not two agents just redefining the scale
  relative to each other.
- **Triangular vs. rock-paper-scissors.** A roughly triangular win-rate
  matrix — later generations beating earlier ones nearly everywhere — means
  learning was monotone. If early generations instead upset late ones, the
  game has non-transitive structure, and "which agent is best" stops being
  a well-posed question. Both outcomes are legitimate findings; the
  tournament simply tells you which one you got, and the non-transitive
  case is *common in real fighting games*.
- **The seats aren't symmetric, so every pairing swaps them.** The learner
  always trained in the P1 seat (Liu Kang, in the default state), while
  snapshots only ever played P2 (Jax) as frozen opponents. Every tournament
  pairing therefore runs half its episodes in each seat orientation, and a
  contestant's final score aggregates across both.
- **Trust the video over the matrix.** `record_video.py` is the fastest
  sanity check against reward hacking — great numbers paired with a video
  of two fighters twitching uselessly in a corner means the numbers are
  measuring the wrong thing.

### Phase 3 — self-play against your own past

- **Self-play here never trains two networks at once.** The loop is: train,
  freeze a copy into the pool, rebuild the envs against that pool, repeat.
  The learner only ever sees frozen opponents — treated as part of the
  environment, receiving no gradients and no rewards — yet the curriculum
  still gets harder every generation, because those opponents are the
  learner's own past selves.
- **Why sample a pool instead of just the newest self:** two classic
  failure modes. *Catastrophic forgetting* — train only against your
  current self, and the moves that used to beat older selves atrophy,
  since nothing ever exercises them again. *Cycling* — A beats B, B' beats
  A', A'' beats B''… both sides "improving" against each other while
  gaining no absolute strength. Sampling across the whole history (80%
  uniform, 20% newest) forces improvement to actually accumulate.
- **The reward curve stops meaning much here.** Since the opponent
  distribution shifts every generation, a flat `ep_rew_mean` could mean
  "not learning" *or* "improving in lockstep with the pool," and a rising
  one could just mean the sampled opponents happen to be weak. From this
  phase on, the curve is only a liveness check, not a progress bar — the
  Phase 4 tournament is the honest measure.
- **macOS-specific mechanics:** a fresh `SubprocVecEnv` is built for every
  generation (workers snapshot the pool's path list at construction time,
  which is simpler than pushing live updates); each worker loads opponent
  zips from disk on its own, since live model objects can't cross a
  spawn/forkserver boundary, through a per-process LRU cache holding 3;
  opponent inference runs on CPU under `torch.inference_mode()`. Measured
  cost: about a 20% fps hit (~730 → ~600), well below the worst case the
  brief was worried about.
- **The checkpoint is the snapshot itself.** Killing the run mid-way still
  keeps every generation that finished, and rerunning auto-resumes from the
  newest `gen_*.zip`. The flip side: starting a genuinely *fresh* self-play
  run means deleting (or moving out) `models/gen_*.zip` first.

### Phase 2 — one learner, one frozen opponent

- **Player 2 is treated as just another part of the environment.**
  `OpponentWrapper` is the entire trick behind self-play: it holds a frozen
  policy for the P2 pad, so from P1's seat the 2-player game looks like an
  ordinary single-agent env, and unmodified PPO can train on it directly.
  Frozen really means frozen — the opponent gets no gradients and no
  rewards, ever; making it stronger later means swapping in a new snapshot
  (Phase 3), never training it in place.
- **Shrink the action space before touching anything else.**
  `MultiBinary(12)` technically allows 4096 combinations, most of them
  meaningless; the `Discretizer`'s 14 hand-picked combos instead encode
  "these are the moves that actually exist," so PPO doesn't burn its sample
  budget discovering that on its own. Both players draw from the same combo
  table, since a mirror match has to be fair, and "beats random" should
  mean outplaying a legal opponent, not exploiting an illegal one.
- **Frame skip and frame stack solve different problems.** Skip — acting
  only every 4th frame, via the wrapper in `env_utils.py` — buys cheaper
  decisions and a shorter credit-assignment horizon. Stack —
  `VecFrameStack(4)` in the trainer — buys back the motion information a
  single frame can't provide on its own. One is about cost, the other
  about observability, and you generally want both at once.
- **The reward curve is actually trustworthy here — enjoy it while it
  lasts.** Against a *fixed* opponent, a rising `ep_rew_mean` genuinely
  reflects improvement. Phase 3 breaks this: the opponent itself keeps
  moving, so the curve stops meaning anything on its own, which is exactly
  why Phase 4's tournament exists.

### Phase 1 — know your two-player contract

- **A "2-player env" is mostly just a wider action vector, plus one new
  question about reward.** The screen stays shared, the action space
  simply concatenates, and the only genuinely new design decision is *who
  gets paid what*. Always verify reward symmetry empirically before relying
  on self-play: a scenario that pays both players identically, or pays one
  of them nothing at all (as here), silently breaks the "my gain is your
  loss" assumption self-play depends on.
- **Zero-sum rewards are what self-play is built on.** Because P1's reward
  here is purely a health differential, simply negating it gives P2's exact
  reward for free. If the reward instead included non-zero-sum terms —
  score bonuses, time bonuses — `-r1` would be wrong, and both players'
  rewards would need to be built from `info`'s RAM values directly instead.

- **macOS worker processes don't inherit your live objects.** SB3's
  `SubprocVecEnv` uses the forkserver start method on macOS (falling back
  to spawn, but never plain fork): a server process preloads `__main__`
  once, workers then fork copy-on-write from that server, and env
  factories get cloudpickled across the process boundary. Verified
  directly against the installed SB3 2.9.0 source plus a live probe. The
  consequences: every entry point needs an `if __name__ == "__main__":`
  guard, and (in Phase 3) opponents must be loaded from disk inside each
  worker rather than passed in as live objects. Torch's ~250MB does get
  imported into every worker, since the preload includes it, but it's
  copy-on-write shared rather than paid per worker. Any worker that
  actually *runs* torch needs to call `torch.set_num_threads(1)`, or six
  workers all end up fighting over the same eight cores.
