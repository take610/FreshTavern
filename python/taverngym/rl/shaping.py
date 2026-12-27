"""Rewards between the placements: a potential over positions, and a price for Gold left over.

The placement comes once in some hundred decisions. `--shaping C` adds, for every decision,

    C x (gamma x phi(next position) - phi(position)),  phi = 0 once the seat's game is over

which pays for progress at once and, whatever phi is, leaves the best way to play the same (Ng,
Harada and Russell, 1999): what a position is worth is paid when it is reached and taken back
later. phi is a weighted sum (`--shaping-weights`) of

    Health + Armor, in 40s                       0.6
    Tavern Tier, in 6s                           0.15
    log(stats / `TARGET_STATS` of the turn)      0.2   the warband, with what it takes from the hand
    minions in hand, in 10s                      0.1

The placement reward goes from -1 to 1, a place being 0.29. A regression of the reward of 318
human games on these four gives weights of that order from turn 8 on (docs/FINDINGS.md, F17); that
of the stats is higher here, as policies start far below human warbands.

`--gold-penalty G` takes G off the reward for each Gold left at End Turn. That is no potential: it
does change what the policy aims for, so keep it small. Gold and cards in hand are not paid for,
which would teach hoarding.
"""

import numpy as np

from taverngym import layout
from taverngym.rl.growth import HAND_AT, ITEM_F, N_HAND, warband_stats

DEFAULT_WEIGHTS = [0.6, 0.15, 0.2, 0.1]
A_END = dict(layout())["A_END"]

# The median stats of human warbands at the end of turn 1, 2, ... (`python -m taverngym.rl
# targets` on the 318 games of 2-26 December 2026, 37.2.2); the last holds for later turns.
TARGET_STATS = [4, 5, 14, 23, 41, 87, 134, 249, 606, 1288, 2542, 5020, 9062, 15657]


def turn_of(features):
    return round(float(features[0]) * 20)  # crates/taverngym/src/obs.rs


def gold_of(features):
    return float(features[7]) * 10


def potential(features, cards, weights=DEFAULT_WEIGHTS):
    """phi of one observation."""
    life = (features[5] * 40 + features[6] * 20) / 40
    target = TARGET_STATS[min(max(turn_of(features), 1), len(TARGET_STATS)) - 1]
    stats = np.log1p(warband_stats(features, cards)) - np.log1p(target)
    hand = features[HAND_AT:HAND_AT + N_HAND * ITEM_F].reshape(N_HAND, ITEM_F)
    parts = max(float(life), 0.0), float(features[10]), float(stats), hand[:, 1].sum() / 10
    return float(sum(w * x for w, x in zip(weights, parts, strict=True)))


def human_targets(path, least=100):
    """The median warband stats at the last decision of each turn of a replay extraction
    (`taverngym.replay extract`), while `least` games last."""
    with np.load(path) as d:
        f, c, game = d["features"], d["cards"], d["game"]
    turn = np.round(f[:, 0] * 20).astype(int)
    last = {(g, t): i for i, (g, t) in enumerate(zip(game, turn))}
    by_turn = {}
    for (_, t), i in last.items():
        by_turn.setdefault(t, []).append(warband_stats(f[i], c[i]))
    out = []
    while len(by_turn.get(len(out) + 1, ())) >= least:
        out.append(round(float(np.median(by_turn[len(out) + 1]))))
    return out
