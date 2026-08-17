"""Phase 2-3 opponents: turning a 2-player game into a single-agent problem.

Why this file exists
--------------------
Self-play sounds exotic but reduces to one ordinary trick: from player 1's
point of view, player 2 is just part of the environment. `OpponentWrapper`
bakes a frozen opponent policy into the env, so SB3's PPO — which only
understands single-agent envs — trains against it unchanged. The opponent's
parameters never update. To make the opponent stronger we swap in a newer
frozen snapshot (Phase 3); we never backprop through it.

The reward story (verified in Phase 1): stable-retro already returns only
player 1's scalar reward by default, and for MK II that reward is a zero-sum
health differential. So the learner in the P1 seat gets exactly the right
signal, and the opponent needs no reward at all — frozen policies don't learn.
"""

import functools
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np

from env_utils import COMBOS, combos_to_arrays, preprocess_frame


class RandomPolicy:
    """Uniform-random choice from the same combo table the learner uses.

    Mirrors SB3's .predict() interface (returns (action, state)) so a trained
    PPO model can replace it with no other code change. It samples combo
    indices rather than raw MultiBinary(12) buttons: both players draw from
    the same move set, so "beats random" means outplaying a legal opponent,
    not exploiting one that mashes MODE+START.
    """

    def __init__(self, n_actions=len(COMBOS), seed=None):
        self._n = n_actions
        self._rng = np.random.default_rng(seed)

    def predict(self, obs, state=None, episode_start=None, deterministic=False):
        return int(self._rng.integers(self._n)), None


class OpponentWrapper(gym.Wrapper):
    """Make a 2-player retro env look single-agent from player 1's seat.

    step(p1_buttons) asks the frozen opponent for a combo index, translates it
    to player 2's button array, steps the real env with both concatenated, and
    returns only player 1's experience. The opponent sees the same shared
    screen the learner does (raw frame here; RandomPolicy ignores it — when
    Phase 3 swaps in PPO snapshots, this wrapper grows the preprocessing the
    snapshot expects).
    """

    def __init__(self, env, opponent=None, opponent_picker=None):
        super().__init__(env)
        buttons = env.unwrapped.buttons
        assert env.unwrapped.players == 2, "OpponentWrapper needs a 2-player env"
        assert (opponent is None) != (opponent_picker is None), \
            "pass exactly one of opponent / opponent_picker"
        # A fixed opponent (Phase 2) is just a picker that always returns the
        # same policy. A real picker (Phase 3) samples a fresh opponent from
        # the snapshot pool at the start of every episode.
        self._picker = opponent_picker or (lambda: opponent)
        self.opponent = None
        self._combo_arrays = combos_to_arrays(buttons)
        # The learner controls one pad, so expose one pad's worth of buttons;
        # Discretizer stacks on top of this.
        self.action_space = gym.spaces.MultiBinary(len(buttons))
        self._last_obs = None

    def reset(self, **kwargs):
        self.opponent = self._picker()
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        if hasattr(self.opponent, "begin_episode"):
            self.opponent.begin_episode(obs)  # stateful policies clear history
        return obs, info

    def step(self, p1_buttons):
        combo_idx, _ = self.opponent.predict(self._last_obs)
        p2_buttons = self._combo_arrays[int(combo_idx)]
        both = np.concatenate([np.asarray(p1_buttons, dtype=np.uint8), p2_buttons])
        obs, reward, terminated, truncated, info = self.env.step(both)
        self._last_obs = obs
        return obs, reward, terminated, truncated, info


# --------------------------- Phase 3: self-play ---------------------------

@functools.lru_cache(maxsize=3)
def _load_ppo_cpu(path):
    """Load a PPO snapshot for opponent duty. Cached per process.

    Runs inside worker processes: with spawn/forkserver multiprocessing a
    live model can't cross the process boundary, so workers receive file
    paths and load for themselves. Opponent inference stays on CPU no matter
    what device the learner trains on — shipping one frame at a time to the
    GPU costs more than the tiny forward pass saves. The cache bound matters
    on 16GB: six workers each holding every generation would creep toward
    gigabytes over a long run; 3 recent snapshots per worker is plenty.
    """
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


class SnapshotPolicy:
    """A frozen PPO snapshot playing the opponent's seat.

    The learner never sees raw frames — its network gets 84x84 grayscale
    frames stacked 4 deep by the vec-env machinery. A snapshot of that
    network expects the same view, but inside the worker there is no vec-env
    for the opponent's side, so this class rebuilds it: preprocess each raw
    frame, keep the last 4, stack channel-first.
    """

    def __init__(self, model, size=84, stack=4):
        self._model = model
        self._size = size
        self._frames = deque(maxlen=stack)
        self.begin_episode(None)

    def begin_episode(self, raw_obs):
        # Match VecFrameStack's reset behaviour: zeros, newest frame last.
        blank = np.zeros((self._size, self._size, 1), dtype=np.uint8)
        self._frames.extend([blank] * self._frames.maxlen)
        if raw_obs is not None:
            self._frames.append(preprocess_frame(raw_obs, self._size))

    def predict(self, raw_obs, state=None, episode_start=None,
                deterministic=False):
        self._frames.append(preprocess_frame(raw_obs, self._size))
        stacked = np.concatenate(self._frames, axis=-1)      # (84, 84, 4)
        chw = stacked.transpose(2, 0, 1)                     # (4, 84, 84)
        # deterministic=False: snapshots stay stochastic opponents. Phase 2
        # showed the argmax policy can collapse to a degenerate loop, and a
        # bit of variety makes the pool a broader curriculum.
        import torch
        with torch.inference_mode():  # SB3 already no_grads; free insurance
            action, _ = self._model.predict(chw, deterministic=False)
        return int(action), None


class SnapshotPool:
    """A dumb list of snapshot paths plus the sampling rule. That's all.

    Sampling: 80% uniform over the whole pool, 20% the newest snapshot.
    Why a pool instead of always fighting the newest self? Two classic
    self-play failure modes:
    - catastrophic forgetting: train only against the current self and you
      can lose the moves that beat older selves — skills fall out from under
      you because nothing in training exercises them anymore;
    - cycling: strategy A beats B, then B' beats A', then A'' beats B''...
      two agents chasing each other in a circle, "improving" against each
      other while getting no stronger in any absolute sense.
    Facing the whole history makes improvements cumulative: to score well you
    must beat every era at once. The 20% newest bias keeps pressure on the
    current frontier.
    """

    def __init__(self, paths=()):
        self.paths = [str(p) for p in paths]

    @classmethod
    def from_dir(cls, dirpath):
        return cls(sorted(Path(dirpath).glob("gen_*.zip")))

    def __len__(self):
        return len(self.paths)

    def add(self, path):
        self.paths.append(str(path))

    def sample_path(self, rng):
        if rng.random() < 0.2:
            return self.paths[-1]
        return self.paths[int(rng.integers(len(self.paths)))]


class SnapshotOpponentPicker:
    """Callable handed to OpponentWrapper: new opponent every episode.

    Picklable (a path list, a seed) so it can travel to worker processes at
    env construction — unlike the loaded models themselves, which each worker
    loads from disk via the cache above.
    """

    def __init__(self, pool, seed=None):
        self._pool = pool
        self._rng = np.random.default_rng(seed)

    def __call__(self):
        return SnapshotPolicy(_load_ppo_cpu(self._pool.sample_path(self._rng)))
