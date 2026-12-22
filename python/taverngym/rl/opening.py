"""What a player does in the opening turns: the human curve against a policy's.

    python -m taverngym.rl opening REPLAY_DIR --index REPLAY_DIR/index.csv   # human games
    python -m taverngym.rl opening runs/bcr/best.pt                          # a checkpoint
    python -m taverngym.rl opening bot

For each of the first turns: how often the player upgrades the Tavern, how many minions and
Tavern spells are bought, how often at least two minions are, the refreshes and sales, and the
mean Tier at the end of the turn. The human numbers are counted on the replay log itself and
not on the extracted decisions (`taverngym.replay extract`), which leave out what the engine
could not rebuild. A policy plays seat 0 against scripted bots, as in `eval`; every game counts
once per turn it reached.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from taverngym.rl.actions import KIND_NAMES, action_kinds

_K = {name: i for i, name in enumerate(KIND_NAMES)}


class OpeningStats:
    """Counts per (game, turn), summarized per turn."""

    def __init__(self, turns=6):
        self.turns = turns
        self.rows = defaultdict(lambda: defaultdict(int))  # (game, turn) -> counts
        self.tier = {}

    def add(self, game, turn, tier, action, minion=True):
        """One decision: the turn and Tier it was taken in and the flat action (None when the
        replay's action is unknown). `minion` says whether a buy is of a minion."""
        if not 1 <= turn <= self.turns:
            return
        row = self.rows[game, turn]
        row["decisions"] += 1
        self.tier[game, turn] = max(tier, self.tier.get((game, turn), 0))
        if action is None:
            return
        k = int(action_kinds(action))
        if k == _K["upgrade"]:
            row["upgrade"] += 1
            self.tier[game, turn] = max(tier + 1, self.tier[game, turn])
        elif k == _K["buy"]:
            row["minions" if minion else "spells"] += 1
        elif k == _K["refresh"]:
            row["refresh"] += 1
        elif k == _K["sell"]:
            row["sell"] += 1

    def summary(self):
        """{turn: {measure: value}} for the turns some game reached."""
        out = {}
        for t in range(1, self.turns + 1):
            keys = [k for k in self.rows if k[1] == t]
            if not keys:
                continue
            col = {c: np.array([self.rows[k][c] for k in keys]) for c in
                   ("upgrade", "minions", "spells", "refresh", "sell")}
            out[t] = {
                "games": len(keys),
                "upgrade_rate": float((col["upgrade"] > 0).mean()),
                "minions_bought": float(col["minions"].mean()),
                "two_minions_rate": float((col["minions"] >= 2).mean()),
                "two_buys_rate": float((col["minions"] + col["spells"] >= 2).mean()),
                "spells_bought": float(col["spells"].mean()),
                "refreshes": float(col["refresh"].mean()),
                "sells": float(col["sell"].mean()),
                "tier": float(np.mean([self.tier[k] for k in keys])),
            }
        return out


def _replay_rows(job):
    """The opening decisions of one replay: (turn, tier, action, minion) tuples."""
    from taverngym.replay import A_BUY, A_SELL, card_kind, decisions, read_xml

    path, turns = job
    rows = []
    for item in decisions(read_xml(path)):
        if isinstance(item, dict) or item[0] is None:
            continue
        snap, action, _, _ = item
        if snap["turn"] > turns:
            break
        if (snap.get("pending") or {}).get("kind") == "hero":
            continue
        minion = True
        if action is not None and A_BUY <= action < A_SELL:
            minion = card_kind(snap["shop"][action - A_BUY]["id"]) in (None, "minion")
        rows.append((snap["turn"], snap["tier"], action, minion))
    return rows


def replay_opening(files, turns=6, workers=None):
    """`OpeningStats.summary()` of the recording players of replay files."""
    from multiprocessing import Pool

    st = OpeningStats(turns)
    with Pool(workers) as pool:
        for g, rows in enumerate(pool.imap(_replay_rows, [(p, turns) for p in files])):
            for turn, tier, action, minion in rows:
                st.add(g, turn, tier, action, minion)
    return st.summary()


def policy_opening(policy, episodes=256, turns=6, seed=12345, rules=None, greedy=False,
                   env_threads=4, device="auto"):
    """The same summary for a checkpoint path, an `ActorCritic` or "bot", over the first
    `turns` turns of `episodes` games."""
    import torch

    import taverngym
    from taverngym import BatchEnv
    from taverngym.replay import card_kind
    from taverngym.rl.model import load_checkpoint, resolve_device, rules_for_checkpoint

    model = None
    if isinstance(policy, str) and policy != "bot":
        model, ckpt = load_checkpoint(policy)
        rules = rules_for_checkpoint(ckpt, rules, policy)
        model.to(resolve_device(device))
    elif not isinstance(policy, str):
        model = policy
    if model is not None:
        model.eval()
        dev = next(model.parameters()).device
    layout = dict(taverngym.layout())
    a_buy, a_sell = layout["A_BUY"], layout["A_SELL"]
    st = OpeningStats(turns)
    env = BatchEnv(episodes, seed=seed, controlled=(0,), config=rules, threads=env_threads)
    open_ = np.ones(episodes, dtype=bool)
    while open_.any():
        obs = env.observe()
        ready = np.flatnonzero(obs["ready"])
        actions = np.zeros(env.n_slots, dtype=np.int64)
        if ready.size and model is None:
            actions = np.maximum(env.bot_actions(), 0)
        elif ready.size:
            a, _, _ = model.act(
                torch.as_tensor(obs["features"][ready], device=dev),
                torch.as_tensor(obs["cards"][ready], dtype=torch.long, device=dev),
                torch.as_tensor(obs["action_mask"][ready], device=dev), greedy=greedy)
            actions[ready] = a.cpu().numpy()
        # The first features: turn / 20, hero choice, ..., Tier / 6 (crates/taverngym/src/obs.rs).
        turn = np.rint(obs["features"][:, 0] * 20).astype(int)
        tier = np.rint(obs["features"][:, 10] * 6).astype(int)
        for s in ready:
            if not open_[s]:
                continue
            if turn[s] > turns:
                open_[s] = False
                continue
            minion = True
            if a_buy <= actions[s] < a_sell:
                me = json.loads(env.game(int(s)).view(0))["me"]
                minion = card_kind(me["shop"][actions[s] - a_buy]["id"]) in (None, "minion")
            if not obs["features"][s, 1]:
                st.add(int(s), int(turn[s]), int(tier[s]), int(actions[s]), minion)
        _, dones, _ = env.step(actions)
        open_ &= ~dones
    return st.summary()


def opening(source, index=None, modes=("battlegrounds",), **kw):
    """`replay_opening` for a directory, `policy_opening` for anything else."""
    if isinstance(source, str) and Path(source).is_dir():
        from taverngym.replay import replay_files

        files = replay_files(source, index, modes)
        if not files:
            raise ValueError(f"no replays in {source}")
        return replay_opening(files, kw.get("turns", 6))
    return policy_opening(source, **kw)


def table(summary):
    """The summary as text, one line per turn."""
    cols = list(next(iter(summary.values())))
    lines = ["turn " + " ".join(f"{c:>16}" for c in cols)]
    for t, r in summary.items():
        lines.append(f"{t:>4} " + " ".join(
            f"{r[c]:>16}" if isinstance(r[c], int) else f"{r[c]:>16.2f}" for c in cols))
    return "\n".join(lines)
