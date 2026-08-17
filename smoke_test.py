"""Phase 0-1 smoke test: interrogate a stable-retro environment before building on it.

Why this file exists
--------------------
Every later file in this project is built on assumptions about what the
environment emits: observation shape, action space size, what the `info` dict
exposes (the RAM values the game integration reads out each frame), and how
reward is shaped. The project brief was written from possibly-stale docs, so
instead of trusting it we ask the installed package directly. Run this against
any game before writing code for it.

Concept demonstrated: in RL the environment is half the system. Most "RL bugs"
are environment bugs, and the cheapest time to find them is before training.

Facts this script already verified at runtime (stable-retro 1.0.1, macOS arm64):
- The import name is `stable_retro`; `import retro` still works but prints a
  DeprecationWarning.
- Game IDs carry a `-v0` suffix, e.g. `Airstriker-Genesis-v0`.
- `make()` defaults to `render_mode="human"`, which opens a Cocoa window on
  macOS and crashes pyglet on `close()`. Always pass render_mode="rgb_array"
  for headless use.
- `step()` follows the gymnasium 5-tuple API:
  (obs, reward, terminated, truncated, info).

Usage:
    python smoke_test.py                                   # bundled Airstriker
    python smoke_test.py --game MortalKombatII-Genesis-v0 --list-states
    python smoke_test.py --game MortalKombatII-Genesis-v0 --players 2
"""

import argparse
import json
import time

import numpy as np
import stable_retro as retro
from stable_retro.data import Integrations, get_file_path, list_states


def show_states(game):
    """Print every saved state shipped with a game's integration.

    A "state" is a saved emulator snapshot the episode starts from. For a
    fighting game we need one that boots into a 2-player (VS) match.
    """
    states = list_states(game)
    if not states:
        print(f"no saved states found for {game}")
        return
    print(f"states for {game}:")
    for name in states:
        upper = name.upper()
        tag = "   <-- looks 2-player" if ("2P" in upper or "VS" in upper) else ""
        print(f"  {name}{tag}")


def show_integration_files(game):
    """Print the integration files that define what the env exposes.

    data.json maps RAM addresses to named variables (these become the `info`
    dict). scenario.json defines reward and done conditions in terms of those
    variables. Reading them tells you what reward you are actually training on.
    """
    for filename in ("data.json", "scenario.json"):
        path = get_file_path(game, filename, Integrations.DEFAULT)
        print(f"\n--- {filename}: {path}")
        if path is None:
            print("  (file not found in integration)")
            continue
        with open(path) as f:
            print(json.dumps(json.load(f), indent=2))


def run_env(game, state, players, steps, render=False):
    """Create the env, step it with random actions, and report what comes back.

    With render=True a game window opens and the loop sleeps to ~60fps so it's
    watchable — the emulator itself runs ~3,700 fps unthrottled. Training is
    always headless: rendering costs speed and six worker processes would open
    six windows.
    """
    kwargs = {"players": players,
              "render_mode": "human" if render else "rgb_array"}
    if state is not None:
        kwargs["state"] = state
    env = retro.make(game=game, **kwargs)
    if players > 1:
        # stable-retro returns ONLY player 1's scalar reward by default, even
        # with players=2 (deliberate: SB3's vec envs can't handle reward
        # lists). Flip the flag to see every player's reward — Phase 1's key
        # question is whether they're symmetric. Verified answer for MK II:
        # they are not. Its scenario.json defines a singular "reward" (a P1
        # spec), so P2 always gets 0.0; per-player rewards need a "rewards"
        # array like Pong-Atari2600-v0 ships. Doesn't matter for us: P1's
        # reward is a zero-sum health differential, so P2's is exactly -r1.
        env.multi_rewards = True

    print(f"\ngame: {game}  players: {players}")
    print(f"observation space: {env.observation_space}")
    print(f"action space:      {env.action_space}")
    print(f"buttons:           {env.buttons}")

    obs, info = env.reset(seed=0)
    print(f"reset -> obs shape {obs.shape} dtype {obs.dtype}, info: {info}")

    episode_reward = np.zeros(players)
    asym_steps = 0   # steps where rewards weren't equal-and-opposite (2P only)
    for i in range(steps):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        r = np.atleast_1d(np.asarray(reward, dtype=float))
        if i == 0:
            print(f"reward type: {type(reward).__name__}, value at step 0: {reward}")
        episode_reward += r
        if players > 1 and r[0] != -r[1]:
            asym_steps += 1
        if i < 3 or (i + 1) % 500 == 0 or (players > 1 and r.any()):
            print(f"step {i + 1}: reward={reward} terminated={terminated} "
                  f"truncated={truncated} info={info}")
        if render:
            time.sleep(1 / 60)  # slow to real time; unthrottled it's a blur
        if terminated or truncated:
            print(f"episode ended at step {i + 1}, total reward: {episode_reward}")
            obs, info = env.reset()
            episode_reward = np.zeros(players)
    if players > 1:
        print(f"\nreward symmetry: {asym_steps} of {steps} steps were NOT "
              f"equal-and-opposite between P1 and P2 (0 would mean the "
              f"scenario is symmetric and directly usable for self-play)")
    try:
        env.close()
    except AttributeError:
        # pyglet's Cocoa event loop crashes on window close (macOS bug in
        # stable-retro 1.0.1's viewer); the process is exiting anyway.
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--game", default="Airstriker-Genesis-v0")
    parser.add_argument("--state", default=None,
                        help="saved state to start from (default: game's default)")
    parser.add_argument("--players", type=int, default=1)
    parser.add_argument("--steps", type=int, default=600,
                        help="random steps to run (600 ~ 10s of game time)")
    parser.add_argument("--list-states", action="store_true",
                        help="only list the game's saved states, then exit")
    parser.add_argument("--render", action="store_true",
                        help="open a game window and play at ~60fps so you can watch")
    args = parser.parse_args()

    if args.list_states:
        show_states(args.game)
        return

    show_integration_files(args.game)
    run_env(args.game, args.state, args.players, args.steps, render=args.render)


if __name__ == "__main__":
    main()
