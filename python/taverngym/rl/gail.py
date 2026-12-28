"""Rewards for turns that look like a human's (GAIL: Ho and Ermon, 2016).

    python -m taverngym.rl turns replays.npz --out human-turns.npz
    python -m taverngym.rl ppo ... --gail 0.1 --gail-human human-turns.npz

A small network, the discriminator, learns to tell the turns of the policy from those of the
recorded human, and the policy is paid for turns taken for the human's. It is trained along with
the policy, so what is paid for is whatever still tells the two apart.

It sees no observations, whose small differences between a rebuilt replay and a live game would
give the human away, but a summary of the turn (`TURN_FEATURES`): the shape of the warband and what
was done. The total stats are left out; they alone would tell a weak warband, and `--shaping` pays
for them. It compares turns of the same number only.

The score of a turn is paid as it builds up: every decision gets the change of the score of the
turn so far, so a Refresh that makes the turn more human is paid at once. The sum over a turn is
its score less the policy's own mean score on turns of that number, about 0 for its usual turn.
Without that a low score every turn would pay for being knocked out early.
"""

from collections import deque

import numpy as np
import torch
from torch import nn

from taverngym import layout
from taverngym.rl.growth import BOARD_AT, CARD_F, HAND_AT, ITEM_F, N_BOARD, N_HAND

_L = dict(layout())
_RANGES = {  # what was done in the turn: the first action and how many there are
    "refreshes": (_L["A_REFRESH"], 1),
    "upgrades": (_L["A_UPGRADE"], 1),
    "buys": (_L["A_BUY"], _L["N_SHOP"]),
    "sells": (_L["A_SELL"], _L["N_BOARD"]),
    "plays": (_L["A_PLAY"], _L["A_MOVE"] - _L["A_PLAY"]),
    "activates": (_L["A_ACTIVATE"], _L["A_CHOOSE"] - _L["A_ACTIVATE"]),
}
TURN_FEATURES = ["tier", "minions", "tier5", "tier2", "mean_tier", "tribe", "golden", "hand",
                 "gold_left", "gold_spent", "gold_earned", *_RANGES, "tribe_buys"]
_COUNTS_SCALE = np.array([10, 10, 10, 1, 10, 10, 10, 5, 5], dtype=np.float32)
_N_COUNTS = len(_COUNTS_SCALE)  # Gold spent and earned, the actions, the buys of the tribe
SHOP_AT = HAND_AT + N_HAND * ITEM_F
MAX_TURN = 16
_KIND = np.full(_L["N_ACTIONS"], -1)
for _i, (_a, _n) in enumerate(_RANGES.values()):
    _KIND[_a:_a + _n] = _i
_RACES = slice(8 + 13, 8 + 13 + 11)  # in a minion's floats (crates/taverngym/src/obs.rs)


def turns_of(features):
    return np.round(features[:, 0] * 20).astype(np.int64)


def summarize(features, counts):
    """The `TURN_FEATURES` [N, F] at observations [N, obs_floats], given `counts`
    [N, _N_COUNTS]: Gold spent and earned in the turn so far, the actions of each kind, and the
    minions bought that share the warband's most common type."""
    b = features[:, BOARD_AT:BOARD_AT + N_BOARD * CARD_F].reshape(-1, N_BOARD, CARD_F)
    here = b[:, :, 0] > 0
    tier = np.round(b[:, :, 4] * 6) * here
    n = here.sum(1)
    hand = features[:, HAND_AT:HAND_AT + N_HAND * ITEM_F].reshape(-1, N_HAND, ITEM_F)
    shape = np.stack([
        features[:, 10], n / 7, (tier >= 5).sum(1) / 7, ((tier <= 2) & here).sum(1) / 7,
        tier.sum(1) / np.maximum(n, 1) / 6, b[:, :, _RACES].sum(1).max(1) / 7,
        b[:, :, 5].sum(1) / 7, hand[:, :, 1].sum(1) / 10, features[:, 7],
    ], 1)
    return np.concatenate([shape, counts / _COUNTS_SCALE], 1).astype(np.float32)


def tribe_offers(features):
    """[N, N_SHOP]: which Tavern offers are minions of the warband's most common type."""
    b = features[:, BOARD_AT:BOARD_AT + N_BOARD * CARD_F].reshape(-1, N_BOARD, CARD_F)
    tribes = b[:, :, _RACES].sum(1)
    shop = features[:, SHOP_AT:SHOP_AT + _L["N_SHOP"] * ITEM_F].reshape(-1, _L["N_SHOP"], ITEM_F)
    races = shop[:, :, ITEM_F - CARD_F:][:, :, _RACES] > 0
    of_it = races[np.arange(len(b)), :, tribes.argmax(1)]
    return of_it & (shop[:, :, 1] > 0) & (tribes.max(1) > 0)[:, None]


class TurnTracker:
    """What each of `n` slots has done in its current turn."""

    def __init__(self, n):
        self.turn = np.zeros(n, dtype=np.int64)
        self.gold = np.zeros(n, dtype=np.float32)
        self.counts = np.zeros((n, _N_COUNTS), dtype=np.float32)
        self.offers = np.zeros((n, _L["N_SHOP"]), dtype=bool)

    def see(self, slots, features):
        """The slots are at these observations: (turn so far, turn numbers, which just began)."""
        turn, gold = turns_of(features), features[:, 7] * 10
        new = turn != self.turn[slots]
        self.counts[slots[new]] = 0
        diff = np.where(new, 0, gold - self.gold[slots])
        self.counts[slots, 0] += np.maximum(-diff, 0)
        self.counts[slots, 1] += np.maximum(diff, 0)
        self.turn[slots], self.gold[slots] = turn, gold
        self.offers[slots] = tribe_offers(features)
        return summarize(features, self.counts[slots]), turn, new

    def act(self, slots, actions):
        kind = _KIND[actions]
        did = kind >= 0
        self.counts[slots[did], 2 + kind[did]] += 1
        buy = actions - _L["A_BUY"]
        did = (buy >= 0) & (buy < _L["N_SHOP"])
        self.counts[slots[did], -1] += self.offers[slots[did], buy[did]]

    def forget(self, slot):
        self.turn[slot] = 0


def human_turns(path):
    """(summaries, turn numbers) of the turns of a replay extraction, at their last decision."""
    with np.load(path) as d:
        f, action, game = d["features"], d["action"], d["game"]
    out, turns = [], []
    for g in np.unique(game):
        at = np.flatnonzero(game == g)
        # A Timewarp visit can be recorded before the end of the turn it follows; turn 0 is the
        # choice of the hero.
        number = turns_of(f[at])
        at = at[np.argsort(number, kind="stable")][(number == 0).sum():]
        tracker, slot, last = TurnTracker(1), np.zeros(1, dtype=np.int64), None
        for i in at:
            x, turn, new = tracker.see(slot, f[i:i + 1])
            if new[0] and last is not None:
                out.append(last[0])
                turns.append(last[1])
            last = x[0], turn[0]
            tracker.act(slot, action[i:i + 1])
        out.append(last[0])
        turns.append(last[1])
    return np.stack(out), np.array(turns)


class Discriminator(nn.Module):
    """How human a turn is: the log odds, given its number."""

    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(TURN_FEATURES) + MAX_TURN, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, turn):
        t = nn.functional.one_hot(turn.clamp(1, MAX_TURN) - 1, MAX_TURN).to(x.dtype)
        return self.net(torch.cat([x, t], -1)).squeeze(-1)


class Gail:
    """The discriminator, its training, and the policy's mean score of each turn number."""

    def __init__(self, x, turn, seed=0, lr=3e-4, penalty=0.1, keep=4096, batch=256, steps=4,
                 least=50):
        if x.shape[1] != len(TURN_FEATURES):
            raise ValueError("the human turns were made with other TURN_FEATURES")
        self.rng = np.random.default_rng(seed)
        turn = np.minimum(turn, MAX_TURN)
        # Turns too few humans reached are compared with the last one enough of them did.
        self.last = max((t for t in range(1, MAX_TURN + 1) if (turn == t).sum() >= least),
                        default=0)
        if not self.last:
            raise ValueError(f"no turn number has {least} human turns")
        self.human = {t: x[turn == t] for t in range(1, self.last + 1)}
        if any(len(v) == 0 for v in self.human.values()):
            raise ValueError("the human turns miss a turn number")
        self.net = Discriminator()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.penalty, self.batch, self.steps = penalty, batch, steps
        self.seen = deque(maxlen=keep)  # the policy's latest turns
        self.mean = np.zeros(MAX_TURN + 1)
        self.ready = False  # nothing is paid before the first training

    @classmethod
    def load(cls, path, **kw):
        with np.load(path) as d:
            if d["names"].tolist() != TURN_FEATURES:
                raise ValueError(f"{path} was made with other TURN_FEATURES: make it again")
            return cls(d["x"], d["turn"], **kw)

    @torch.no_grad()
    def score(self, x, turn):
        turn = np.minimum(turn, self.last)
        logit = self.net(torch.as_tensor(x), torch.as_tensor(turn)).numpy()
        return np.clip(logit, -5, 5)

    def usual(self, turn):
        return self.mean[np.minimum(turn, self.last)]

    def update(self, turns):
        """Train on the policy's `turns` ((summary, turn number) each) against human turns of the
        same numbers; returns statistics."""
        self.seen.extend(turns)
        if len(self.seen) < self.batch:
            return {}
        x = np.stack([s[0] for s in self.seen])
        t = np.minimum([s[1] for s in self.seen], self.last)
        losses, right = [], []
        for _ in range(self.steps):
            i = self.rng.integers(len(x), size=self.batch)
            human = np.stack([self.human[k][self.rng.integers(len(self.human[k]))] for k in t[i]])
            both = torch.as_tensor(np.concatenate([human, x[i]])).requires_grad_()
            turn = torch.as_tensor(np.concatenate([t[i], t[i]]))
            y = torch.cat([torch.ones(self.batch), torch.zeros(self.batch)])
            logit = self.net(both, turn)
            # The penalty on its slope keeps it from being certain, which would teach nothing.
            slope, = torch.autograd.grad(logit.sum(), both, create_graph=True)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, y)
            self.opt.zero_grad()
            (loss + self.penalty / 2 * slope.square().sum(-1).mean()).backward()
            self.opt.step()
            losses.append(loss.item())
            right.append(((logit > 0) == (y > 0)).float().mean().item())
        s = self.score(x, t)
        for k in np.unique(t):
            self.mean[k] = s[t == k].mean()
        self.ready = True
        return {"gail_loss": float(np.mean(losses)), "gail_acc": float(np.mean(right)),
                "gail_score": float(s.mean())}

    def state(self):
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict(),
                "mean": self.mean.tolist(), "ready": self.ready}

    def restore(self, state):
        self.net.load_state_dict(state["net"])
        self.opt.load_state_dict(state["opt"])
        self.mean, self.ready = np.array(state["mean"]), state["ready"]


def write_turns(data, out):
    """Write the turns of the replay extraction `data` to `out`; returns how many."""
    x, turn = human_turns(data)
    np.savez_compressed(out, x=x, turn=turn, names=np.array(TURN_FEATURES))
    return len(x)
