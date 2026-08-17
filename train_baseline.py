"""Phase 2: PPO baseline against a random opponent.

Why this file exists
--------------------
Self-play stacked on a broken training loop is impossible to debug — you
can't tell "my agent isn't learning" from "my opponent pool is bad". So
first: one PPO agent, one fixed random opponent, prove the loop learns.
The deliverable is a model that beats random well over half the time.

What SB3 gives for free here: rollout collection across the vec env,
GAE advantages, the clipped PPO update, TensorBoard curves (ep_rew_mean
rising = learning), and an fps printout every update (verbose=1) — watch it
to spot thermal throttling on a long run.
"""

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from env_utils import make_env, wrap_vec
from opponent import RandomPolicy


def env_fns(args, n):
    return [make_env(args.game, state=args.state, players=2,
                     opponent=RandomPolicy(seed=1000 + rank), seed=rank)
            for rank in range(n)]


def evaluate(model, args, episodes):
    """Win rate vs random. Reward is a zero-sum health differential, so the
    sign of the episode total says who won the round.

    deterministic=False on purpose: PPO optimizes a stochastic policy, and
    that's what ep_rew_mean measures. Taking the argmax instead collapses to
    the single most-likely action, which early in training is a degenerate
    loop (measured: a model at +18 mean reward went 0/5 deterministically)."""
    venv = wrap_vec(DummyVecEnv(env_fns(args, 1)))
    wins = draws = 0
    for _ in range(episodes):
        obs = venv.reset()
        done, total = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, dones, infos = venv.step(action)
            total += float(reward[0])
            done = bool(dones[0])
        wins += total > 0
        draws += total == 0
    venv.close()
    losses = episodes - wins - draws
    print(f"eval vs random: {wins} wins / {draws} draws / {losses} losses "
          f"({wins / episodes:.0%} win rate over {episodes} episodes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--game", default="MortalKombatII-Genesis-v0")
    parser.add_argument("--state", default=None,
                        help="2P state (default: game's default_player_state)")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    parser.add_argument("--out", default="models/baseline.zip")
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    venv = wrap_vec(SubprocVecEnv(env_fns(args, args.n_envs)))

    # Hyperparameters from the project brief — deliberately not tuned yet.
    model = PPO(
        "CnnPolicy", venv,
        n_steps=512, batch_size=256, n_epochs=4, learning_rate=2.5e-4,
        clip_range=0.2, ent_coef=0.01, gamma=0.99, gae_lambda=0.95,
        device=args.device, verbose=1, tensorboard_log="runs",
    )
    model.learn(total_timesteps=args.steps)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.save(args.out)
    print(f"saved {args.out}")
    venv.close()

    evaluate(model, args, args.eval_episodes)


if __name__ == "__main__":
    main()
