"""Action kinds, the training limits on wasted actions, and how often each kind is taken.

A warband of seven minions has 42 legal moves (`Move(from, to)`) against a handful of buys and
plays, so a near-uniform policy, the start of PPO, spends most of its decisions reordering
minions, and pressing Freeze again unfreezes the Tavern. Neither moves the game on. Training
therefore runs under these limits (all fields of `BCConfig` and `PPOConfig`):

- `turn_action_caps`: at most this many actions in each turn (`RulesConfig::turn_action_caps`;
  past it only End Turn and pending choices stay legal);
- `freeze_presses`: the Freeze button answers this many times a turn
  (`RulesConfig::freeze_presses_per_turn`); 1 means the Tavern can be frozen but not unfrozen
  again;
- `step_penalty` (PPO only): a small negative reward for every action that is neither End
  Turn nor a pending choice, so padding a turn with actions costs something;
- `move_penalty` (PPO only, off by default): charged on top of it for every warband move.

The two rule limits go into the games' `RulesConfig` (both the learner's and the bots' seats)
and are saved with the checkpoint (`rules`); a key of `--rules` given explicitly wins over
them. `ActionStats` counts the actions by kind, so the log shows whether moves and freezes
are as rare as in human games (`python -m taverngym.rl actions replays.npz` counts a replay
extraction the same way).
"""

import numpy as np

from taverngym import layout

_L = dict(layout())

# Caps per turn (index t - 1; the last one holds for later turns): the actions before End Turn,
# choices (Discover, targets...) included; a choice that is pending past the cap can still be
# answered. 20 in turn 1, then 5 more a turn up to 40 from turn 5 on. The scripted bot's 99th
# percentile over 100 games is 8 actions in turn 1, about 20 by turn 7 and about 40 from turn 8
# on, so the early turns have room to spare and a late turn spent on moves is cut off.
DEFAULT_TURN_ACTION_CAPS = [20, 25, 30, 35, 40]
DEFAULT_FREEZE_PRESSES = 1
DEFAULT_STEP_PENALTY = 0.001
DEFAULT_MOVE_PENALTY = 0.0

# (name, first index, end index) in the flat action space, in layout order.
KINDS = [
    ("end", _L["A_END"], _L["A_REFRESH"]),
    ("refresh", _L["A_REFRESH"], _L["A_FREEZE"]),
    ("freeze", _L["A_FREEZE"], _L["A_UPGRADE"]),
    ("upgrade", _L["A_UPGRADE"], _L["A_HERO_POWER"]),
    ("hero_power", _L["A_HERO_POWER"], _L["A_DARK_GIFT"]),
    ("dark_gift", _L["A_DARK_GIFT"], _L["A_CANCEL"]),
    ("cancel", _L["A_CANCEL"], _L["A_BUY"]),
    ("buy", _L["A_BUY"], _L["A_SELL"]),
    ("sell", _L["A_SELL"], _L["A_ACTIVATE"]),
    ("activate", _L["A_ACTIVATE"], _L["A_CHOOSE"]),
    ("choose", _L["A_CHOOSE"], _L["A_PLAY"]),
    ("play", _L["A_PLAY"], _L["A_MAGNETIZE"]),
    ("magnetize", _L["A_MAGNETIZE"], _L["A_MOVE"]),
    ("move", _L["A_MOVE"], _L["N_ACTIONS"]),
]
KIND_NAMES = [k for k, _, _ in KINDS]
_KIND_OF = np.empty(_L["N_ACTIONS"], dtype=np.int64)
for _i, (_, _lo, _hi) in enumerate(KINDS):
    _KIND_OF[_lo:_hi] = _i
_END, _CHOOSE = KIND_NAMES.index("end"), KIND_NAMES.index("choose")
_MOVE = KIND_NAMES.index("move")


def action_kinds(actions):
    """The kind (an index into `KIND_NAMES`) of each action index."""
    return _KIND_OF[np.asarray(actions, dtype=np.int64)]


def penalized(actions):
    """Whether each action gets the step penalty: everything but End Turn and the choices
    (a turn always ends once, and a pending choice must be answered)."""
    k = action_kinds(actions)
    return (k != _END) & (k != _CHOOSE)


def action_costs(actions, step_penalty=0.0, move_penalty=0.0):
    """What each action takes off the reward: `step_penalty` for the penalized ones, and
    `move_penalty` more for a warband move."""
    return step_penalty * penalized(actions) + move_penalty * (action_kinds(actions) == _MOVE)


def training_rules(rules=None, turn_action_caps=None, freeze_presses=None):
    """`rules` (a dict of `RulesConfig` fields, or None) with the training limits filled in
    where it does not set them; None or an empty dict when nothing is set. An empty
    `turn_action_caps` means no cap, and `freeze_presses` 0 or None leaves the game's own
    limit."""
    out = dict(rules or {})
    if turn_action_caps:
        out.setdefault("turn_action_caps", [int(c) for c in turn_action_caps])
    if freeze_presses:
        out.setdefault("freeze_presses_per_turn", int(freeze_presses))
    return out or None


class ActionStats:
    """Counts of the actions taken, by kind. A turn is counted at each End Turn."""

    def __init__(self):
        self.counts = np.zeros(len(KINDS), dtype=np.int64)

    def add(self, actions):
        a = np.asarray(actions, dtype=np.int64).reshape(-1)
        if a.size:
            self.counts += np.bincount(action_kinds(a), minlength=len(KINDS))

    def summary(self):
        """`actions_per_turn` (choices left out), `moves_per_turn`, `freezes_per_turn` and the
        share of every kind among all actions (`act_<kind>`); {} before any action."""
        total = int(self.counts.sum())
        if not total:
            return {}
        turns = int(self.counts[_END])
        out = {}
        if turns:
            out["actions_per_turn"] = float((total - self.counts[_CHOOSE]) / turns)
            out["moves_per_turn"] = float(self.counts[KIND_NAMES.index("move")] / turns)
            out["freezes_per_turn"] = float(self.counts[KIND_NAMES.index("freeze")] / turns)
        out.update({f"act_{k}": float(c / total) for k, c in zip(KIND_NAMES, self.counts)})
        return out


def report(path):
    """`ActionStats.summary()` of the actions of a replay extraction (`taverngym.replay
    extract`'s .npz): the human reference for the training log."""
    with np.load(path) as d:
        actions = d["action"]
    st = ActionStats()
    st.add(actions)
    return {"decisions": int(actions.size), **st.summary()}
