"""Phase 2 environment plumbing: action discretization and image preprocessing.

Why this file exists
--------------------
Raw stable-retro is hostile to PPO in two ways, and this file fixes both.

1. The action space. A Genesis pad is MultiBinary(12): 4096 button
   combinations, nearly all meaningless (MODE+START+five attack buttons is a
   legal "action"). PPO would burn an enormous sample budget just discovering
   that. `Discretizer` replaces it with 14 hand-picked combos — the moves a
   human actually uses. Injecting domain knowledge into the action space is
   the cheapest speedup in all of RL.

2. The observation. 224x320 RGB at 60Hz is heavy and redundant. We grayscale
   and shrink to 84x84 (the classic Atari-DQN recipe) and act every 4th frame.

Frame skip vs frame stack — different problems, different solutions:
- Frame SKIP (`FrameSkip`, here): act once per 4 emulator frames, repeating
  the action. Each decision is 4x cheaper to collect and the
  credit-assignment horizon shrinks (a round is ~550 decisions, not ~2200).
- Frame STACK (`VecFrameStack`, in the trainer): feed the last 4 processed
  frames as a 4-channel image. One frame has no motion information — you
  can't tell a jump-in from a jump-away. Stacking restores velocity.
Skip throws frames away for cheapness; stack layers frames for information.
"""

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from PIL import Image

# Move list for the learner AND the opponent (a mirror match must be fair).
# MK II on a 6-button pad: X/Y/Z = high punch / block / high kick,
# A/B/C = low punch / low kick / block. Directions: UP jumps, DOWN crouches.
# Deliberately omitted: START/MODE (menus), and multi-button special-move
# motions — specials can still emerge as sequences of these primitives.
COMBOS = [
    [],                              # neutral
    ["LEFT"], ["RIGHT"],             # walk
    ["UP"], ["UP", "LEFT"], ["UP", "RIGHT"],  # jump straight / back / forward
    ["DOWN"],                        # crouch
    ["A"], ["B"], ["C"],             # low punch, low kick, block
    ["X"], ["Y"], ["Z"],             # high punch, block, high kick
    ["DOWN", "Y"],                   # crouch-block
]


def combos_to_arrays(buttons, combos=COMBOS):
    """Turn button-name combos into binary arrays matching env.buttons order."""
    arrays = []
    for combo in combos:
        arr = np.zeros(len(buttons), dtype=np.uint8)
        for name in combo:
            assert name in buttons, f"button {name!r} not on this pad: {buttons}"
            arr[buttons.index(name)] = 1
        arrays.append(arr)
    return arrays


class Discretizer(gym.ActionWrapper):
    """Map Discrete(len(combos)) onto one player's button array."""

    def __init__(self, env, combos=COMBOS):
        super().__init__(env)
        self._arrays = combos_to_arrays(env.unwrapped.buttons, combos)
        self.action_space = gym.spaces.Discrete(len(self._arrays))

    def action(self, act):
        return self._arrays[int(act)].copy()


class FrameSkip(gym.Wrapper):
    """Repeat each action for n emulator frames, summing the reward.

    Sits directly on the retro env, below everything else, so one wrapper
    serves both players: in 2-player mode the concatenated action is held for
    all n frames, meaning the opponent also decides once per agent step.
    """

    def __init__(self, env, n=4):
        super().__init__(env)
        self._n = n

    def step(self, action):
        total = 0.0
        for _ in range(self._n):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += reward
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info


def preprocess_frame(obs, size=84):
    """One raw RGB frame -> (size, size, 1) grayscale uint8.

    A plain function (not just a wrapper) because two consumers need the
    identical transform: GrayResize below for the learner, and Phase 3's
    SnapshotPolicy, which preprocesses frames for the opponent's network by
    hand — the two players must see the same picture.
    """
    img = Image.fromarray(obs).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)[:, :, None]


class GrayResize(gym.ObservationWrapper):
    """Grayscale + resize to size x size, keeping uint8 and a channel dim."""

    def __init__(self, env, size=84):
        super().__init__(env)
        self._size = size
        self.observation_space = gym.spaces.Box(0, 255, (size, size, 1), np.uint8)

    def observation(self, obs):
        return preprocess_frame(obs, self._size)


def wrap_vec(venv):
    """The vec-level wrapper stack, identical for training and evaluation."""
    from stable_baselines3.common.vec_env import (VecFrameStack, VecMonitor,
                                                  VecTransposeImage)
    venv = VecMonitor(venv)          # episode reward/length stats for logs
    venv = VecFrameStack(venv, 4)    # frame STACK: restore motion (see above)
    venv = VecTransposeImage(venv)   # HWC -> CHW, what the CNN expects
    return venv


def make_env(game, state=None, players=1, opponent=None, opponent_picker=None,
             seed=0, frame_skip=4, max_episode_steps=1500, video_dir=None,
             render=False):
    """Return a zero-arg env factory, the shape SubprocVecEnv wants.

    Wrapper order (inside out): retro -> FrameSkip -> OpponentWrapper ->
    GrayResize -> Discretizer -> TimeLimit. FrameSkip below OpponentWrapper
    means the opponent is queried once per agent step, not once per emulator
    frame — in Phase 3 that's 4x fewer opponent forward passes.

    The TimeLimit is a safety net: episodes end when someone's health hits 0,
    but it is unverified what happens if the round timer expires with both
    fighters alive (two blocking-heavy agents could stall forever). 1500
    agent steps = 6000 frames = ~100s, just past the round timer.
    """
    def _init():
        import torch
        # Each worker gets exactly one torch thread. Without this, six workers
        # each try to use all 8 cores for intra-op parallelism and thrash.
        torch.set_num_threads(1)
        import stable_retro as retro

        assert not (render and video_dir), \
            "render opens a window whose frames RecordVideo can't capture"
        kwargs = {"players": players,
                  "render_mode": "human" if render else "rgb_array"}
        if state is not None:
            kwargs["state"] = state
        env = retro.make(game=game, **kwargs)
        env = FrameSkip(env, frame_skip)
        if players == 2:
            # Imported here, not at module top: opponent.py imports COMBOS
            # from this file, so a top-level import would be circular.
            from opponent import OpponentWrapper
            env = OpponentWrapper(env, opponent, opponent_picker)
        env = GrayResize(env)
        env = Discretizer(env)
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
        if video_dir is not None:
            # Records env.render() — the full-resolution RGB screen — even
            # though the agent sees 84x84 grayscale. One captured frame per
            # agent step, so play back at 60/frame_skip fps for real time.
            from gymnasium.wrappers import RecordVideo
            env.metadata["render_fps"] = 60 // frame_skip
            env = RecordVideo(env, video_folder=video_dir,
                              episode_trigger=lambda ep: True,
                              disable_logger=True)
        env.reset(seed=seed)
        return env
    return _init
