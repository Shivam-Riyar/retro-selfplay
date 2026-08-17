"""Phase 4: the honest yardstick — round-robin tournament and Elo ratings.

Why this file exists
--------------------
The training reward curve stopped answering "is it getting better?" the
moment the opponent started moving too (see train_selfplay.py). This script
answers it properly: every snapshot fights every other snapshot — plus
RandomPolicy as a fixed anchor no training run can move — and the results
become a win-rate matrix and Elo ratings.

How to read the matrix (also printed with the results):
- Roughly TRIANGULAR (later generations beat earlier ones nearly everywhere):
  learning was monotone — each generation genuinely improved on the last.
- An EARLY generation beating a LATE one: non-transitive, rock-paper-scissors
  structure. Then "which agent is best" has no clean answer — real fighting
  games are like this, and it's a legitimate result, not a bug.

Fairness detail: the policies are seat-specialized (the learner always
trained in the P1 seat — Liu Kang in the default state). So every pairing is
played in BOTH orientations, half the episodes each way, and a contestant's
score aggregates across seats.
"""

import argparse
import itertools
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save PNGs headlessly, no window
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from env_utils import make_env, wrap_vec
from opponent import RandomPolicy, SnapshotPolicy, SnapshotPool


def load_contestants(models_dir):
    """{name: PPO model or None}. None means RandomPolicy, the anchor.
    gen_NNN.zip -> gN; challenger_NNN.zip (if any) -> cN."""
    pool = SnapshotPool.from_dir(models_dir)
    assert len(pool) >= 2, f"need at least 2 snapshots in {models_dir}/"
    challengers = sorted(str(p) for p in Path(models_dir).glob("challenger_*.zip"))
    contestants = {"rand": None}
    for letter, paths in (("g", pool.paths), ("c", challengers)):
        for path in paths:
            idx = int(Path(path).stem.split("_")[1])
            contestants[f"{letter}{idx}"] = PPO.load(path, device="cpu")
    return contestants


def play_series(args, p1_model, p2_model, episodes, seed):
    """p1 in the P1 seat vs p2 in the opponent seat. Returns p1's scores
    per episode: 1 win, 0.5 draw, 0 loss (sign of the zero-sum reward)."""
    opponent = (RandomPolicy(seed=seed) if p2_model is None
                else SnapshotPolicy(p2_model))
    venv = wrap_vec(DummyVecEnv([make_env(
        args.game, state=args.state, players=2, opponent=opponent, seed=seed)]))
    p1 = RandomPolicy(seed=seed + 1) if p1_model is None else p1_model
    scores = []
    for _ in range(episodes):
        obs, done, total = venv.reset(), False, 0.0
        while not done:
            action, _ = p1.predict(obs, deterministic=False)
            obs, reward, dones, _ = venv.step(np.atleast_1d(action))
            total += float(reward[0])
            done = bool(dones[0])
        scores.append(1.0 if total > 0 else 0.5 if total == 0 else 0.0)
    venv.close()
    return scores


def compute_elo(games, names, k=16, passes=10, seed=0):
    """Iterative Elo, no MLE: repeatedly shuffle the game list and apply the
    standard update. games: (name_a, name_b, score_a) per episode."""
    ratings = {n: 1000.0 for n in names}
    rng = np.random.default_rng(seed)
    games = list(games)
    for _ in range(passes):
        rng.shuffle(games)
        for a, b, score in games:
            expected = 1.0 / (1.0 + 10 ** ((ratings[b] - ratings[a]) / 400))
            ratings[a] += k * (score - expected)
            ratings[b] -= k * (score - expected)
    return ratings


def plot_winrate(matrix, names, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    # Diverging palette on purpose: 0.5 (even match) is the meaningful
    # midpoint, red = row loses, blue = row wins. Every cell is annotated so
    # the figure doubles as its own table.
    mesh = ax.pcolormesh(matrix, cmap="RdBu", vmin=0, vmax=1,
                         edgecolors="white", linewidth=2)
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            dark = abs(matrix[i, j] - 0.5) > 0.3
            ax.text(j + 0.5, i + 0.5, f"{matrix[i, j]:.2f}",
                    ha="center", va="center", fontsize=9,
                    color="white" if dark else "#333333")
    ax.set_xticks(np.arange(len(names)) + 0.5, names)
    ax.set_yticks(np.arange(len(names)) + 0.5, names)
    ax.invert_yaxis()
    ax.set_xlabel("opponent")
    ax.set_ylabel("agent")
    ax.set_title("win rate: agent (row) vs opponent (column)")
    fig.colorbar(mesh, ax=ax, label="win rate")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_elo(ratings, names, out_path):
    """One line per lineage, indexed by generation number — equal training
    steps per generation, so the lines are directly comparable."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(ratings["rand"], color="#999999", linestyle="--", linewidth=1)
    ax.annotate(f"random anchor ({ratings['rand']:.0f})",
                (0, ratings["rand"]), textcoords="offset points",
                xytext=(4, 6), fontsize=9, color="#666666")
    lineages = (("g", "#2f6fb1", "self-play lineage"),
                ("c", "#d1622b", "challenger (vs frozen pool)"))
    plotted = []
    for letter, color, label in lineages:
        members = [n for n in names if n != "rand" and n.startswith(letter)]
        if not members:
            continue
        xs = [int(n[1:]) for n in members]
        ys = [ratings[n] for n in members]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=8,
                label=label)
        ax.annotate(f"{ys[-1]:.0f}", (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(6, -4), fontsize=9)
        plotted.append(letter)
    if len(plotted) > 1:
        ax.legend(frameon=False, fontsize=9)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("generation (equal steps each)")
    ax.set_ylabel("Elo")
    ax.set_title("Elo rating by generation")
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--game", default="MortalKombatII-Genesis-v0")
    parser.add_argument("--state", default=None)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--episodes-per-pairing", type=int, default=20,
                        help="total per pairing, split across both seats")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    contestants = load_contestants(args.models_dir)
    names = list(contestants)
    half = max(1, args.episodes_per_pairing // 2)

    games = []  # (name_a, name_b, score_a) per episode, for Elo
    wins = {(a, b): [] for a in names for b in names if a != b}
    pairs = list(itertools.combinations(names, 2))
    for n, (a, b) in enumerate(pairs, 1):
        for p1, p2 in ((a, b), (b, a)):  # both seats
            scores = play_series(args, contestants[p1], contestants[p2],
                                 half, seed=n)
            wins[(p1, p2)].extend(scores)
            wins[(p2, p1)].extend(1.0 - s for s in scores)
            games.extend((p1, p2, s) for s in scores)
        a_rate = np.mean(wins[(a, b)])
        print(f"[{n:2d}/{len(pairs)}] {a} vs {b}: "
              f"{a} wins {a_rate:.0%} of {2 * half}")

    matrix = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a != b:
                matrix[i, j] = np.mean(wins[(a, b)])

    ratings = compute_elo(games, names)
    print("\nwin-rate matrix (row vs column):")
    print("      " + "".join(f"{n:>6}" for n in names))
    for i, a in enumerate(names):
        cells = "".join("     -" if np.isnan(matrix[i, j])
                        else f"{matrix[i, j]:6.2f}" for j in range(len(names)))
        print(f"{a:>6}{cells}")
    print("\nElo (random anchored into the same scale):")
    for name in sorted(names, key=lambda n: -ratings[n]):
        print(f"  {name:>6}: {ratings[name]:7.1f}")

    # Chronology only makes sense within the self-play lineage (g*); the
    # challenger is a separate lineage and stays out of this statistic.
    g_idx = [i for i, n in enumerate(names) if n.startswith("g")]
    later_beats_earlier = [
        matrix[g_idx[a], g_idx[b]] for a in range(1, len(g_idx))
        for b in range(a)]
    if later_beats_earlier:
        frac = np.mean([w > 0.5 for w in later_beats_earlier])
        print(f"\ntransitivity: later generation beats earlier one in "
              f"{frac:.0%} of matchups — "
              + ("roughly triangular, learning looks monotone."
                 if frac >= 0.75 else
                 "plenty of upsets: non-transitive (rock-paper-scissors) "
                 "structure, 'best agent' is not well-posed. Legitimate "
                 "result — see README."))

    plot_winrate(matrix, names, os.path.join(args.results_dir, "winrate.png"))
    plot_elo(ratings, names, os.path.join(args.results_dir, "elo.png"))
    print(f"\nsaved {args.results_dir}/winrate.png and {args.results_dir}/elo.png")


if __name__ == "__main__":
    main()
