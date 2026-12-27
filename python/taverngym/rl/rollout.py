"""Rollout collection on a `BatchEnv` with per-slot trajectories.

Slots do not act in lockstep: in self-play several seats of a game act in turn, and a seat's
episode can end (it is knocked out in combat) in a step where another seat acted. So each
slot keeps its own trajectory. A transition is *closed* once its next value is known: the
slot acts again (bootstrap from that value) or its episode ends. Rewards that arrive between
two actions of a slot go to its last transition. At the end of a rollout the closed
transitions are returned with GAE advantages; an open last transition carries over to the
next rollout, so no reward is lost at a rollout boundary.

`step_penalty` is subtracted from the reward of every action that is neither End Turn nor a
pending choice, and `move_penalty` more from a warband move's
(`taverngym.rl.actions.action_costs`), so a policy cannot pad its turns for free.

`growth_reward` C adds C x the change of log(1 + total stats of the warband) between two decisions
of a slot: doubling the warband is worth about 0.7 C, whatever its size. What the warband takes
from the hand in combat counts (`growth.warband_stats`). The placement alone hardly tells a small
growth from none against much stronger warbands. Decisions before turn `growth_from`
get none: early on, what grows the warband at once delays the Tavern upgrades.

`shaping` C and `gold_penalty` are described in `taverngym.rl.shaping`: a potential over positions,
and a price for Gold left at End Turn.

`gail` is a `taverngym.rl.gail.Gail`: `gail_weight` x the change of how human the turn so far looks.

With `past` (`taverngym.rl.opponents.PastPolicies`) some controlled slots are played by frozen
policies: they get actions, but no trajectory and no statistics.

Episodes that began in the middle of a game (`BatchEnv.set_practice`) are learned from like the
others, but counted apart: their placements say nothing about whole games.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from taverngym.rl.actions import action_costs
from taverngym.rl.gail import TurnTracker, turns_of
from taverngym.rl.growth import warband_stats
from taverngym.rl.shaping import A_END, DEFAULT_WEIGHTS, gold_of, potential


@dataclass
class _Step:
    features: np.ndarray
    cards: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float
    reward: float = 0.0
    done: bool = False
    next_value: float | None = None


@dataclass
class EpisodeStats:
    placements: list = field(default_factory=list)
    stopped: int = 0  # episodes a simulator guard stopped (placement 0)

    def add(self, placement):
        if placement == 0:
            self.stopped += 1
        else:
            self.placements.append(int(placement))

    def summary(self):
        p = np.asarray(self.placements, dtype=np.float64)
        if p.size == 0:
            return {"episodes": 0, "stopped": self.stopped}
        return {
            "episodes": int(p.size),
            "mean_placement": float(p.mean()),
            "top4": float((p <= 4).mean()),
            "first": float((p == 1).mean()),
            "stopped": self.stopped,
        }


def _tensors(obs, idx, device):
    return (torch.as_tensor(obs["features"][idx], device=device),
            torch.as_tensor(obs["cards"][idx], dtype=torch.long, device=device),
            torch.as_tensor(obs["action_mask"][idx], device=device))


class RolloutCollector:
    def __init__(self, env, model, gamma=0.999, lam=0.95, device="cpu", step_penalty=0.0,
                 move_penalty=0.0, past=None, growth_reward=0.0, growth_from=1, shaping=0.0,
                 shaping_weights=DEFAULT_WEIGHTS, gold_penalty=0.0, gail=None, gail_weight=0.0):
        self.env, self.model, self.past = env, model, past
        self.learner = np.ones(env.n_slots, dtype=bool)
        if past is not None:
            self.learner[past.slots] = False
        self.gamma, self.lam, self.device = gamma, lam, device
        self.step_penalty, self.move_penalty = float(step_penalty), float(move_penalty)
        self.growth_reward, self.growth_from = float(growth_reward), int(growth_from)
        self.shaping, self.shaping_weights = float(shaping), list(shaping_weights)
        self.gold_penalty = float(gold_penalty)
        self.gail, self.gail_weight = gail, float(gail_weight)
        self.tracker = TurnTracker(env.n_slots)
        self.score = np.zeros(env.n_slots)  # of each slot's turn so far
        self.turns = []  # the turns that ended, for `Gail.update`
        self.traj = [[] for _ in range(env.n_slots)]
        self.obs = env.observe()
        self.env_steps = 0

    def _close(self, slot, features, cards, value):
        """The slot must act again: close its last transition, if open, with what followed."""
        t = self.traj[slot]
        if not t or t[-1].done or t[-1].next_value is not None:
            return
        t[-1].next_value = float(value)
        if self.shaping:
            phi = self._phi(features, cards)
            t[-1].reward += self.shaping * (self.gamma * phi - self._phi(t[-1].features,
                                                                         t[-1].cards))
        # The first feature is turn / 20 (crates/taverngym/src/obs.rs).
        if self.growth_reward and round(float(t[-1].features[0]) * 20) >= self.growth_from:
            before = warband_stats(t[-1].features, t[-1].cards)
            after = warband_stats(features, cards)
            t[-1].reward += self.growth_reward * float(np.log1p(after) - np.log1p(before))

    def _phi(self, features, cards):
        return potential(features, cards, self.shaping_weights)

    def _look_human(self, slots, features, actions=None):
        """Pay the slots' last decisions for how their turns look now. Returns what is due to the
        present ones: the first score of a turn that ends with its first decision. Without
        `actions` (the end of a rollout) the slots will be seen here again, to act."""
        if actions is None:
            same = turns_of(features) == self.tracker.turn[slots]
            slots, features = slots[same], features[same]
            actions = np.full(len(slots), -1)
            if not len(slots):
                return None
        x, turn, new = self.tracker.see(slots, features)
        self.tracker.act(slots[actions >= 0], actions[actions >= 0])
        due = np.zeros(len(slots))
        ends = actions == A_END
        self.turns.extend((x[k], turn[k]) for k in np.flatnonzero(ends & (turn > 0)))
        if not self.gail.ready:
            return due
        score = self.gail.score(x, turn)
        # A turn starts from the usual score of its number, whatever its first position is.
        before = np.where(new, self.gail.usual(turn), self.score[slots])
        # Turn 0 is the choice of the hero.
        gain = self.gail_weight * (score - before) * (turn > 0)
        for k, s in enumerate(slots):
            if not new[k] and self.traj[s]:
                self.traj[s][-1].reward += gain[k]
            elif new[k] and ends[k]:
                due[k] = gain[k]
        self.score[slots] = np.where(new, before, score)
        return due

    def _act_ready(self):
        obs = self.obs
        ready = np.flatnonzero(obs["ready"] & self.learner)
        actions = np.zeros(self.env.n_slots, dtype=np.int64)
        if self.past is not None:
            self.past.act(obs, actions)
        if ready.size == 0:
            return actions, ready, None, None
        f, c, m = _tensors(obs, ready, self.device)
        a, logp, v = self.model.act(f, c, m)
        a, logp, v = a.cpu().numpy(), logp.cpu().numpy(), v.cpu().numpy()
        actions[ready] = a
        cost = np.asarray(action_costs(a, self.step_penalty, self.move_penalty), dtype=np.float64)
        if self.gold_penalty:
            for k in np.flatnonzero(a == A_END):
                cost[k] += self.gold_penalty * gold_of(obs["features"][ready[k]])
        if self.gail is not None:
            cost -= self._look_human(ready, obs["features"][ready], a)
        for k, s in enumerate(ready):
            self._close(s, obs["features"][s], obs["cards"][s], v[k])
            self.traj[s].append(_Step(obs["features"][s], obs["cards"][s], obs["action_mask"][s],
                           int(a[k]), float(logp[k]), float(v[k]), reward=-float(cost[k])))
        return actions, ready, a, v

    def collect(self, n_steps, stats=None, action_stats=None, practice_stats=None):
        """Step the environment `n_steps` times; returns a dict of flat arrays (features,
        cards, mask, action, logp, value, advantage, ret) of the closed transitions.
        `stats` (`EpisodeStats`) gets the placements of the whole games that end,
        `practice_stats` those of the games that began in the middle, and `action_stats`
        (`ActionStats`) the actions taken."""
        self.model.eval()
        for _ in range(n_steps):
            actions, _, a, _ = self._act_ready()
            if action_stats is not None and a is not None:
                action_stats.add(a)
            rewards, dones, info = self.env.step(actions)
            self.env_steps += 1
            if self.past is not None:
                self.past.redraw(dones)
            for s in np.flatnonzero(((rewards != 0) | dones) & self.learner):
                t = self.traj[s]
                if t:
                    t[-1].reward += float(rewards[s])
                    if dones[s]:
                        t[-1].done = True
                        self.tracker.forget(s)
                        if self.shaping:  # the potential after the end is 0
                            t[-1].reward -= self.shaping * self._phi(t[-1].features, t[-1].cards)
                to = practice_stats if info["practice"][s] else stats
                if dones[s] and to is not None:
                    to.add(info["placement"][s])
            self.obs = self.env.observe()
        # Close the transitions of slots that must act now with their current values.
        ready = np.flatnonzero(self.obs["ready"] & self.learner)
        if ready.size:
            f, c, m = _tensors(self.obs, ready, self.device)
            _, _, v = self.model.act(f, c, m)
            if self.gail is not None:
                self._look_human(ready, self.obs["features"][ready])
            for k, s in enumerate(ready):
                self._close(s, self.obs["features"][s], self.obs["cards"][s], v[k])
        return self._drain()

    def _drain(self):
        out = []
        for s, t in enumerate(self.traj):
            n = len(t)
            if n and not t[-1].done and t[-1].next_value is None:
                n -= 1  # the open last transition waits for the next rollout
            closed, self.traj[s] = t[:n], t[n:]
            adv = 0.0
            advs = np.zeros(n, dtype=np.float32)
            for i in range(n - 1, -1, -1):
                st = closed[i]
                nonterm = 0.0 if st.done else 1.0
                nv = 0.0 if st.done else st.next_value
                delta = st.reward + self.gamma * nv - st.value
                adv = delta + self.gamma * self.lam * nonterm * adv
                advs[i] = adv
            out.extend(zip(closed, advs))
        if not out:
            return None
        steps, advs = zip(*out)
        advs = np.asarray(advs, dtype=np.float32)
        values = np.asarray([s.value for s in steps], dtype=np.float32)
        return {
            "features": np.stack([s.features for s in steps]),
            "cards": np.stack([s.cards for s in steps]),
            "mask": np.stack([s.mask for s in steps]),
            "action": np.asarray([s.action for s in steps], dtype=np.int64),
            "logp": np.asarray([s.logp for s in steps], dtype=np.float32),
            "value": values,
            "advantage": advs,
            "ret": advs + values,
        }
