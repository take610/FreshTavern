"""Stronger opponents than the scripted bot: warbands of human games and past checkpoints.

A policy that beats the scripted bot nearly always has nothing left to learn from it. Two kinds
of opponents can take the bot's seats:

* Human boards: a seat fields, turn by turn, the warband a human ended that turn with
  (`python -m taverngym.replay boards`, `BatchEnv.set_recordings`). It does not react to the
  game. The file holds a `train` and an `eval` list of different games, both weakest first;
  training uses the first and evaluation the second.
* Past checkpoints (`PastPolicies`): frozen policies on extra controlled seats, one drawn per
  seat and game.

`BoardSchedule` sets how many seats field human boards, and which: it keeps the learner's mean
placement near a target, so that the opponents get harder as fast as the learner improves.
"""

import json
from pathlib import Path

import numpy as np
import torch


def load_boards(path, split):
    """The recordings of a `taverngym.replay boards` file: split "train" or "eval"."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data.get(split):
        raise ValueError(f"{path} has no {split!r} recordings")
    return data[split]


class BoardSchedule:
    """The share of opponent seats that field human boards, moved to keep the learner's mean
    placement at `target`.

    `level` (0 to 1) is that share; the recordings drawn are the weakest `0.25 + 0.75 x level`
    of the list, so the winners' games come in last. Once `window` episodes have ended since the
    last change, `level` goes up by `step` if their mean placement is better than the target by
    more than `margin`, and down if it is worse by more than that. A `target` of 0 keeps `level`
    fixed."""

    def __init__(self, level=0.0, target=4.5, window=200, step=0.02, margin=0.1):
        if not 0 <= level <= 1:
            raise ValueError(f"the share of human boards must be between 0 and 1, not {level}")
        self.level, self.target = float(level), float(target)
        self.window, self.step, self.margin = int(window), float(step), float(margin)
        self.recent = []

    def apply(self, env):
        env.set_recorded_mix(self.level, 0.0, 0.25 + 0.75 * self.level)

    def update(self, placements):
        """Count finished episodes; returns whether `level` changed."""
        if not self.target:
            return False
        self.recent.extend(placements)
        if len(self.recent) < self.window:
            return False
        mean = float(np.mean(self.recent))
        self.recent = []
        old = self.level
        if mean < self.target - self.margin:
            self.level = min(1.0, old + self.step)
        elif mean > self.target + self.margin:
            self.level = max(0.0, old - self.step)
        return self.level != old


class PastPolicies:
    """Frozen checkpoints that play the controlled slots `slots` of `env`. Each slot is given one
    of them at random, and another one whenever its game starts again."""

    def __init__(self, paths, env, slots, device="cpu", seed=0):
        from taverngym.rl.model import load_checkpoint

        if not paths:
            raise ValueError("no checkpoint for the past policies")
        self.models = [load_checkpoint(p)[0].to(device).eval().requires_grad_(False)
                       for p in paths]
        self.env, self.device = env, device
        self.slots = np.asarray(slots, dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.k = len(env.controlled)
        self.who = self.rng.integers(len(self.models), size=env.n_slots)
        self.episode = [env.episode_index(i) for i in range(env.n_games)]

    @torch.no_grad()
    def act(self, obs, actions):
        """Write the actions of the ready slots among `slots` into `actions`."""
        ready = self.slots[obs["ready"][self.slots]]
        for j, model in enumerate(self.models):
            idx = ready[self.who[ready] == j]
            if idx.size:
                a, _, _ = model.act(
                    torch.as_tensor(obs["features"][idx], device=self.device),
                    torch.as_tensor(obs["cards"][idx], dtype=torch.long, device=self.device),
                    torch.as_tensor(obs["action_mask"][idx], device=self.device))
                actions[idx] = a.cpu().numpy()

    def redraw(self, dones):
        """Draw again for the games that started again in a step that ended `dones`."""
        for i in np.unique(np.flatnonzero(dones) // self.k):
            now = self.env.episode_index(int(i))
            if now != self.episode[i]:
                self.episode[i] = now
                self.who[i * self.k:(i + 1) * self.k] = self.rng.integers(
                    len(self.models), size=self.k)
