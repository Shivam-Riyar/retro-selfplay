# Teaching Mortal Kombat to Fight Itself

I trained two AI agents to play Mortal Kombat II on a Sega Genesis emulator — by making them fight each other. No gameplay rules, no move lists, no human demonstrations: just pixels in, button presses out, and a health bar as the only teacher. The whole thing runs on a MacBook. Along the way it invented the fireball, an entire "finding" of mine died under fact-checking, and I ended up learning as much about statistics as about reinforcement learning.

This post walks through the build: the one wrapper class that makes self-play possible, the bugs that taught me more than the successes, and a tournament system that answers the question training curves can't — *did it actually get better?*

## The setup

- **Game:** Mortal Kombat II (Genesis), via [stable-retro](https://stable-retro.farama.org/) — a maintained fork of OpenAI's gym-retro that turns retro games into RL environments.
- **Algorithm:** PPO from [stable-baselines3](https://stable-baselines3.readthedocs.io/), a small CNN reading the screen.
- **Hardware:** MacBook Pro, Apple M3, 16 GB. No CUDA — this matters.

The first thing I built wasn't a training loop. It was a benchmark. On a laptop, every training budget is a wall-clock decision, so I measured before sizing anything: the emulator does ~5,000 frames/sec across 6 worker processes (8 workers is *slower* — oversubscribed cores), and Apple's MPS GPU beats CPU for PPO's gradient updates but *loses* on the rollout's small forward passes. Net: ~730 agent decisions per second, about 25 minutes per million steps. Every experiment after that was sized from this number.

One macOS gotcha worth recording: `stable-retro` defaults to `render_mode="human"`, which opens a Cocoa window and crashes pyglet on close. Everything runs headless with `render_mode="rgb_array"` except when I explicitly want to watch.

## The whole trick is one wrapper

Self-play sounds exotic. It reduces to a single idea:

> **From player 1's point of view, player 2 is just part of the environment.**

A two-player Genesis fight is one environment with a 24-button action space (12 per pad) and a shared screen. My `OpponentWrapper` holds a *frozen* policy for the P2 pad. Every step, it asks that policy for player 2's buttons, concatenates them with player 1's, and steps the real game — then hands back only player 1's experience. Standard single-agent PPO trains on top, never knowing an opponent exists.

The opponent's parameters never update. To make the opposition stronger, you don't train it — you swap in a newer frozen snapshot.

Two discoveries made this cleaner than expected:

1. **The shipped reward config only pays player 1.** I verified P2's reward is literally always zero — the scenario file defines rewards for one seat. That would break self-play, except: P1's reward is a pure health differential (+damage dealt, −damage taken), which makes the game *zero-sum*. P2's true reward is exactly `-r1`. Nobody needs to compute it, because frozen opponents don't learn.
2. **A 12-button pad is 4,096 possible actions,** nearly all meaningless. I replaced it with 14 hand-picked combos (walk, jump arcs, crouch, five attacks, block). Injecting "these are the moves that exist" into the action space is the cheapest speedup in RL. Special moves weren't in the list — and the agent *discovered the fireball anyway*, as a learned sequence of primitives. Nobody taught it fireballs.

## Baseline first, self-play second

Rule I'm glad I followed: get one agent learning against a *fixed* random opponent before making the opponent move. Self-play stacked on a broken training loop is undebuggable — you can't distinguish "my agent isn't learning" from "my opponent pool is bad."

The baseline hit a 100% win rate against a random opponent after 1M steps (~25 minutes). It also surfaced my favorite bug of the project: my evaluation initially reported **0% wins while the training curve said the agent was winning**. Both were correct. PPO optimizes a *stochastic* policy, and I was evaluating with `deterministic=True` — the argmax collapses early training into a degenerate action loop. The same model evaluated stochastically won 60% of fights. Lesson: evaluate the policy you actually trained.

## Eight generations of fighting your past selves

The self-play loop:

1. **Generation 0** trains against the random opponent, then freezes a snapshot.
2. **Every generation after** trains against opponents sampled from the *pool of all previous snapshots* — a fresh opponent drawn at the start of every episode — then adds itself to the pool.
3. Repeat for 8 generations × 400k steps ≈ 90 minutes.

Why a pool instead of always fighting the newest self? Two classic failure modes. *Catastrophic forgetting:* train only against the current self and the moves that beat older selves decay — nothing exercises them anymore. *Cycling:* strategy A beats B, then B' beats A', then A'' beats B''… two agents chasing each other in a circle, improving against each other while getting no stronger absolutely. Sampling the whole history (80% uniform, 20% newest) forces improvements to be cumulative.

The macOS plumbing has one hard constraint: worker processes can't receive live models (spawn/forkserver multiprocessing), so each worker loads opponent snapshots from disk through a small LRU cache and runs them on CPU. Measured cost: ~20% of throughput. Fine.

And a warning to my future self: **the reward curve stops meaning anything here.** The opponent distribution shifts every generation. A flat curve can mean "not learning" or "improving exactly as fast as the opposition" — indistinguishable. Which is why the project doesn't end with training.

## The tournament: an honest scoreboard

Every snapshot fights every other snapshot — plus a random-policy anchor that no amount of training can move — with seats swapped halfway through each pairing for fairness. Wins become a matrix; the matrix becomes Elo ratings.

![Win-rate matrix: each row is an agent, each column an opponent](results/winrate.png)

![Elo rating by generation, with the random anchor as a baseline](results/elo.png)

**Self-play worked in absolute terms.** Every generation beats the random anchor by a wide margin, and the early climb is steep — on the order of +150 Elo in the first two generations.

**Then it plateaued.** The later generations form a cluster whose internal Elo gaps are within statistical noise. More generations of training bought nothing measurable, and later generations beat earlier ones in only ~61% of matchups — a mildly *non-transitive*, rock-paper-scissors structure. "Which agent is best" turns out not to be a well-posed question. Real fighting games are like this too.

## The finding that died under fact-checking

The first tournament's numbers told a beautiful story. Generation 1 beat the random anchor 85% of the time; generations 5 and 7 only 65%. *The later agents overfit to the pool's fighting styles and got worse against off-distribution chaos!* Distribution shift in self-play, reproduced on a laptop! I had the blog paragraph written.

Then I reran the tournament and generation 7's number moved from 0.65 to 0.90.

Those win rates came from 20 episodes per pairing. At n=20, a single cell carries roughly ±0.11 of noise — enough to manufacture a trend out of nothing, twice, in opposite directions. So before publishing I ran the actual test: 100 episodes per agent against random.

| agent | vs random, n=20 (run 1) | vs random, n=100 |
|---|---|---|
| gen 1 | 0.85 | **0.59** |
| gen 5 | 0.65 | **0.66** |
| gen 7 | 0.65 | **0.85** |

The story wasn't just noise — it was *backwards*. Robustness against random improves with generations. Both numbers I'd built the narrative on were flukes. One 20-minute verification run killed a finding that was one paste away from being published, and that's the most useful thing this project taught me: **small-sample win rates lie with total confidence, and the failure mode isn't "no signal" — it's a clean, publishable, wrong signal.**

## Epilogue: the challenger

One more experiment: is the plateau a genuine strategy ceiling, or did my lineage just go stale? I trained a **fresh agent from scratch** against the frozen 8-generation pool — what AlphaStar's league calls an exploiter.

Two answers came back. First, the fresh lineage climbed *much* faster — at equal training steps it rated ~120–180 Elo above the original generations, because it trained against ready-made graded opposition instead of having to invent its own curriculum. Second, it plateaued **in the same Elo band** as the original lineage and never broke above it. Two independent lineages hitting the same ceiling is much stronger evidence that the ceiling is real — under this network size and these hyperparameters — than one lineage's plateau ever was.

## What I took away

- **Measure before you size.** The day-one benchmark turned every later decision from a guess into arithmetic.
- **Most "RL bugs" are environment bugs.** The reward asymmetry, the render-mode crash, the deterministic-eval trap — none of them were in the learning algorithm.
- **Self-play needs an external yardstick.** Training curves can't see a moving opponent; a frozen anchor and a round-robin tournament can.
- **Then distrust the yardstick until n is big enough.** My favorite finding of the project was false, in a way only a 5× larger sample could reveal.
- **A plateau is a result** — especially once an independent lineage reproduces it.

The whole project is ~1,000 lines of Python across eight flat files: an environment interrogator, a benchmark, the wrappers, two trainers, a tournament, and a video recorder. No frameworks, no config systems — every file has a docstring explaining which RL concept it demonstrates, because the codebase doubles as my own study notes.

*Stack: Python 3.14 · stable-retro 1.0.1 · stable-baselines3 2.9.0 · PyTorch (MPS) · matplotlib. Trained entirely on an M3 MacBook Pro.*
