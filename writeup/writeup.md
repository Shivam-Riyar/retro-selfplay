# I Taught an AI to Play Mortal Kombat II (and It Taught Me Statistics)

It started with a YouTube video. Someone teaching an AI to play Super Mario Bros — the little plumber twitching through World 1-1, dying a thousand dumb deaths, then one day just… clearing it. I watched the whole thing grinning. Then a thought wouldn't leave me alone:

**Mario is a solo game. What happens if the AI has to fight *someone*?**

A platformer AI learns to beat a level that never changes. But a fighting game has no level — the difficulty *is the other player*. Which led me somewhere better than "AI plays a game": what if the opponent is another AI? What if it's *an earlier version of itself*? Train, clone, fight the clone, get stronger, clone again. AI evolution in a cage match.

So: **Mortal Kombat II**, on an emulated Sega Genesis, on my MacBook. No rules taught, no move lists, no human gameplay to copy. Pixels in, button presses out, and the only teacher is the health bar.

<video controls src="videos/training_short.mp4"></video>

*30-second trailer of where this ends up. Sound on.*

---

## First: what "teaching an AI a game" actually means

The technique is **reinforcement learning (RL)**, and the ELI5 is genuinely simple:

> **ELI5:** It's how you'd train a puppy that has never seen the world. The puppy does random things. When something good happens, treat. When something bad happens, no treat. The puppy slowly does more treat-things and fewer no-treat-things. Repeat fifty million times.

In my setup:

- The **agent** (the puppy) is a small neural network — under 2 million parameters, tiny by modern standards.
- The **environment** (the world) is the actual Mortal Kombat II game running in an emulator.
- The **observation** (what the puppy sees) is the literal screen — shrunk to 84×84 grayscale, because color doesn't help you block a roundhouse.
- The **actions** (what the puppy can do) are button presses.
- The **reward** (the treat) is the health bar: deal damage, get points; take damage, lose points.

Nobody explains the game. It doesn't know what a "punch" is. It presses buttons, watches pixels, collects treats, and figures the rest out itself.

---

## Chapter 1: measure the machine before you dream

Everyone's first instinct is to start training immediately. The first thing I actually built was a **benchmark**, because RL is *hungry* — agents need millions of attempts — and I'm on a laptop, not a data center.

The numbers that shaped everything after:

- The emulator runs ~5,000 frames/sec spread across 6 worker processes. (Fun find: using 8 workers on 8 CPU cores is *slower* than 6 — everything fights for the same cores. Leaving headroom wins.)
- Apple's GPU (the "mps" device) crushes the CPU at the big batched learning-math, but *loses* at the thousands of tiny decisions during play. Measured both, used each where it wins.

> **ELI5:** the CPU is a chef who's fast at chopping one onion; the GPU is a hundred interns who are unbeatable at chopping a truckload of onions but need the truck loaded first. Playing the game = one onion at a time. Learning from the game = the truck.

Bottom line: **~730 AI decisions per second, so one million training steps ≈ 25 minutes.** Every budget in the project became arithmetic instead of hope.

One bug for the record: the emulator defaults to opening a game window, which crashes on close on macOS. Every "why is my AI broken" of this project — and there were several — turned out to be plumbing like this, never the learning math. Write that down: **most RL bugs are environment bugs.**

## Chapter 2: two fighters, one screen, one weird discovery

Getting a 2-player fight running exposed the project's first real finding. The game integration pays rewards to… only player 1. Player 2's reward is *always zero*. Sounds fatal for self-play.

Except: player 1's reward is pure health *differential* — +20 when the opponent loses 20 health, −20 when you do. That makes the game **zero-sum**: whatever P1 gains, P2 loses, exactly.

> **ELI5:** it's a poker pot. You don't need to track both players' money — count one player's stack and the other's is just the mirror image. P2's score is simply minus P1's score.

That one property is the foundation everything else stands on.

## Chapter 3: teach ONE fighter first

Golden rule I'm glad I obeyed: before making two AIs fight, make **one** AI learn against a dumb opponent — a bot pressing random buttons. If self-play breaks later, you need to know the basic training loop wasn't the broken part.

Three pieces of engineering made learning possible at all:

**The move list.** A Genesis pad has 12 buttons = 4,096 possible combinations per frame, nearly all garbage (pressing START+MODE+four attack buttons is technically a move). I hand-picked 14 real options: walk, jump, crouch, five attacks, block. 

> **ELI5:** instead of handing a toddler a piano and waiting for Mozart, you label 14 keys "these ones make songs."

**Frame skip vs frame stack** — sound similar, solve opposite problems:

- *Frame skip:* the AI decides once every 4 frames and holds the button. Decisions are expensive; frames are cheap.
- *Frame stack:* show it the last 4 frames at once, because a single frozen image can't tell you if that jump is coming toward you or away. 

> **ELI5:** skip = you don't need to re-decide your life every second. Stack = a flipbook page shows motion; a photo doesn't.

**The algorithm: PPO.** The network outputs *probabilities* over the 14 moves; training nudges probabilities toward what preceded treats. PPO's special sauce is a safety leash: **never change behavior too much in one update**. Because the AI learns from *its own* play, one oversized update makes it play garbage → collect garbage experience → learn from garbage → spiral. The leash (change capped ~20% per update) prevents the doom loop.

> **ELI5:** it's how you'd improve a golf swing — small adjustments after each round. Rebuild your whole swing overnight and you'll shoot 120 and learn nothing from it.

**Result:** after 1M steps (~25 min), it beat the random opponent **20 out of 20 rounds.**

But my favorite part was a bug. My first evaluation said the trained agent won **0%** of games… while the training curve insisted it was winning. Both were true. PPO trains a *stochastic* policy — a dice-roller with weighted dice — and I was evaluating its single "favorite move" only (`deterministic=True`). Early in training, the favorite move is some degenerate loop like crouching forever. The dice-rolling version of the same brain won 60%. **Evaluate the thing you actually trained.**

<video controls src="videos/01_random_chaos.mp4"></video>

*What "before" looks like: two untrained agents. Chaos. (1.6× speed)*

## Chapter 4: the fight club of past selves

Now the main event. The self-play loop:

1. Train against the random bot. Freeze a copy — **generation 0**.
2. Train against frozen copies from the pool. Freeze — generation 1.
3. Repeat. 8 generations × 400k steps ≈ 90 minutes total.

The subtle design choice: each training episode picks an opponent from the **whole pool of past selves** (80% any generation, 20% the newest) — never *just* the latest one. Two failure modes lurk if you don't:

- **Catastrophic forgetting:** only fight the current self and the tricks that beat older selves rot away — nothing practices them anymore.
- **Cycling:** strategy A beats B, then B' beats A', then A'' beats B'' — two agents chasing in a circle, "improving" against each other while genuinely getting nowhere.

> **ELI5:** a boxer who only spars this month's rival forgets how to fight everyone else. Spar the whole gym — including your own old tapes — and improvement has to be *cumulative*.

<video controls src="videos/02_generation_zero.mp4"></video>

*Generation 0: technically a trained fighter. Barely. (1.2×)*

One more thing broke here, conceptually: **the training reward chart became meaningless.** When the opponent improves in lockstep with you, your score stays flat *while you're both getting better* — like judging your chess progress by your win rate against a twin who studies the same books. That's why the project needed…

## Chapter 5: the scoreboard — a tournament with a fixed ruler

Every generation fights every other generation, 20 rounds each pairing, seats swapped for fairness. Plus one crucial guest: **the random bot, as an anchor** — the one opponent no amount of training can move. Results become a win-rate matrix, and the matrix becomes **Elo ratings**.

> **ELI5 (Elo):** the chess rating system. Beat someone rated above you, gain lots of points; beat someone below you, gain few. After enough games, the number *is* your strength. The random bot is the ruler taped to the doorframe — if the kids' pencil marks climb relative to it, the kids actually grew.

![Win-rate matrix](images/winrate.png)

![Elo by generation](images/elo.png)

What came out:

- **It worked.** Every generation demolishes the random anchor; the first two generations alone climbed ~150 Elo.
- **It invented the fireball.** Special moves need precise input *sequences* — down, forward, punch. The fireball was never in the 14-move list. It emerged as a learned combo of primitives. Nobody taught it. This remains my favorite thing in the entire project.
- **Then it flatlined.** Generations 2–7 form a cluster where nobody clearly beats anybody — later generations win only ~61% of matchups against earlier ones. Slightly rock-paper-scissors. "Which one is best" stopped being a well-posed question.

<video controls src="videos/03_fireball.mp4"></video>

*Spot the fireballs. Never taught. (1.2×)*

<video controls src="videos/04_champion.mp4"></video>

*Generation 7 vs generation 0, real time. The gap eight generations buys.*

## Chapter 6: the plot twist — my best finding was fake

Here's the part I'll retell at job interviews.

The first tournament showed something *beautiful*: generation 1 beat the random bot 85% of the time, but generations 5 and 7 only 65%. I had a whole narrative: *later agents overfit to the pool's fighting styles and forgot how to handle chaos!* Distribution shift! On a laptop! The blog paragraph was written.

Then I reran the tournament and gen 7's number came back as 0.90 instead of 0.65.

Those cells were computed from **20 rounds each**. Twenty. Flip a fair coin 20 times and getting 13+ heads happens all the time — enough noise to hallucinate a trend, twice, in opposite directions. So I ran the real test: **100 rounds** per agent against random.

| agent | first tournament (n=20) | verification (n=100) |
|---|---|---|
| gen 1 | 0.85 | **0.59** |
| gen 5 | 0.65 | **0.66** |
| gen 7 | 0.65 | **0.85** |

Not only was my finding noise — the truth was **backwards**. Robustness against random *improves* with generations. Both numbers my story stood on were flukes.

> **ELI5:** I judged two dice as "lucky" and "cursed" from 20 rolls each. Rolled them 100 times: the cursed one was the lucky one.

One 20-minute verification run killed a finding that was one paste away from being published under my name. The scary part isn't that small samples give *no* signal — it's that they give clean, confident, **wrong** signal.

## Chapter 7: the challenger

Last experiment. Was the plateau a real skill ceiling, or did my AI's bloodline just go stale? Test: raise a **brand-new AI from scratch**, trained *only* against the frozen 8-generation pool — a fresh challenger with none of the lineage's habits. (The pros call this an "exploiter"; DeepMind's StarCraft league did it at scale.)

Two answers came back:

1. **The pool is a fantastic school.** At equal training steps, the challenger rated 120–180 Elo above the original generations — it skipped the millions of steps the lineage spent inventing its own curriculum from scratch. Ready-made graded opponents are a massive head start.
2. **The ceiling is real.** The challenger rose *into* the same Elo band as the veterans… and stopped. Two independent bloodlines, same plateau. That's no longer "my run got stuck" — that's evidence the ceiling belongs to the setup itself (this network size, these hyperparameters).

<video controls src="videos/05_challenger.mp4"></video>

*The challenger meets the champion.*

And the sanity check that made me proud: all those 50/50 scores between top agents — I suspected they'd learned to turtle and run out the clock. Checked 40 games: **40 knockouts, zero draws.** They're just genuinely evenly matched. Every 0.50 is a real coin-flip between peers.

---

## Everything I learned, in one list

1. **Measure before you size.** The day-one benchmark turned every later decision into arithmetic.
2. **Most "AI bugs" are plumbing bugs.** Reward wiring, render crashes, evaluation mismatches — the learning algorithm itself was never the problem.
3. **Evaluate the policy you trained** — a dice-rolling brain judged by its single favorite move looks broken when it isn't.
4. **Self-play needs an unmoving ruler.** Training curves can't see a moving opponent; anchors and tournaments can.
5. **Then distrust the ruler until n is big.** 20-game win rates lie with total confidence. My best finding died at n=100 — and *that* became the best finding.
6. **Curricula are enormous.** A newborn agent raised on graded opponents leapfrogged months (in AI-years) of self-bootstrapping.
7. **Plateaus reproduce.** Two independent lineages hit the same wall — that's a property of the setup, and the next experiment writes itself (bigger net? more exploration? longer generations?).
8. **Emergence is real and it is spooky.** Nobody taught it the fireball.

## Glossary — every term, no jargon

| term | what it means | analogy |
|---|---|---|
| **Reinforcement learning** | learning by trial, error, and reward instead of instructions | puppy + treats |
| **Agent** | the thing that's learning (here, a small neural network) | the puppy |
| **Environment** | the world it acts in (the emulated game) | the dog park |
| **Observation** | what it perceives each moment (84×84 grayscale screen) | what the puppy sees |
| **Action space** | the set of things it *can* do (14 curated moves) | 14 labeled piano keys |
| **Reward** | the number that says "that was good/bad" (health differential) | the treat |
| **Policy** | the brain: screen in → move probabilities out | the puppy's instincts |
| **PPO** | the training algorithm; improves the policy with a "don't change too much per update" leash | small golf-swing adjustments, never a rebuild |
| **Stochastic vs deterministic** | rolling weighted dice over moves vs always playing the favorite | jazz improviser vs one-song jukebox |
| **Entropy** | how much randomness the policy keeps; we pay a tiny bonus to keep it curious | an experimentation allowance |
| **CNN** | a network shaped for images; finds patterns like edges and fighters | eyes with pattern-matching wired in |
| **Frame skip** | decide once per 4 frames, hold the button | you don't re-decide life every second |
| **Frame stack** | show the last 4 frames so motion is visible | flipbook page vs photo |
| **Zero-sum** | my gain is exactly your loss | a poker pot |
| **Self-play** | training against frozen copies of yourself | boxing your own old tapes |
| **Snapshot / pool** | saved past versions; the gym of sparring partners | the yearbook of past selves |
| **Catastrophic forgetting** | losing old skills that nothing practices anymore | forgetting every rival but this month's |
| **Cycling** | two learners chasing each other in circles without absolute progress | rock-paper-scissors arms race |
| **Elo** | strength rating from game outcomes | chess ratings |
| **Anchor** | a fixed opponent that training can't move; makes ratings absolute | the ruler on the doorframe |
| **Curriculum** | learning from graded opponents, easy to hard | belt system at a dojo |
| **Exploiter / challenger** | fresh agent trained to attack an existing champion's habits | the new kid raised on the champ's tapes |
| **Sample efficiency** | how many attempts an algorithm needs to learn | fast reader vs slow reader |
| **On-policy** | learns only from its *current* self's fresh games (PPO does this) | only this week's sparring counts |
| **Distribution shift** | the world you trained for isn't the world you're tested in | practiced on clay, match is on grass |
| **Emergence** | complex behavior nobody programmed arising from simple pieces | the fireball |

## The numbers box

- **Stack:** Python · stable-retro (Genesis emulator as an RL environment) · stable-baselines3 PPO · PyTorch on Apple M3 (MPS). ~1,000 lines total, eight flat files, no frameworks.
- **Brain:** CNN, <2M parameters. Sees 4 stacked 84×84 grayscale frames, picks one of 14 moves, 15 times a second.
- **Budgets:** baseline 1M steps ≈ 25 min · self-play 8×400k ≈ 90 min · challenger 4×400k ≈ 50 min · tournaments ≈ 45 min each. A weekend, honestly.
- **Headlines:** baseline 20/20 vs random · +150 Elo in two generations · fireball at ~generation 6 · ceiling ~1030–1110 Elo reproduced across two lineages · one false finding caught at n=100.

*Bonus for the patient: the full 3.5-minute generation-by-generation montage.*

<video controls src="videos/training_montage.mp4"></video>
