"""How a policy's purchases follow the warband, on held-out replay decisions.

    python -m taverngym.rl buys runs/bc/best.pt --data replays.npz [--seed 0 --val-frac 0.2]

On the validation games of `bc-replay` (same `--seed` and `--val-frac`), from turn 7 on:

- `buy_acc`, `sell_acc`, `choose_acc`: the policy's most likely action is the human's, on the
  decisions where the human bought, sold or chose.
- `buy_pick_acc`: among the Tavern cards only, the most likely buy is the human's card.
- `swap_buy_pick_acc`: the same with the warband (cards and their features) taken from another
  validation decision of the same turn. The drop from `buy_pick_acc` is how much the purchases
  look at the warband.
- `tribe_match` / `human_tribe_match`: share of the policy's most likely buys (and of the human's
  buys) that have the warband's main type, on warbands with at least 3 minions of one type.
"""

import json

import numpy as np
import torch

from taverngym.pick.cards import ALL_RACES, CardTable


def _has_type(table, card, k):
    return bool(table.races[card] >> k & 1 or table.races[card] == ALL_RACES)


def evaluate(ckpt, data, seed=0, val_frac=0.2, first_turn=7, bs=1024, swap_seed=0):
    import taverngym
    from taverngym.rl.bc_replay import load_data, split_by_game
    from taverngym.rl.model import load_checkpoint

    g = dict(taverngym.layout())
    model, _ = load_checkpoint(ckpt)
    model.eval()
    d = load_data(data)
    va = np.flatnonzero(~split_by_game(d["game"], val_frac, seed))
    turn = np.rint(d["features"][:, 0] * 20).astype(int)
    va = va[turn[va] >= first_turn]
    a = d["action"]
    A_BUY, N_SHOP = g["A_BUY"], g["N_SHOP"]
    kind = np.select([(a >= A_BUY) & (a < A_BUY + N_SHOP), (a >= g["A_SELL"]) & (a < g["A_ACTIVATE"]),
                      (a >= g["A_CHOOSE"]) & (a < g["A_PLAY"])], ["buy", "sell", "choose"], "")
    table = CardTable()
    n_glob = g["GLOBAL_F"] + g["N_QUESTS"] * g["QUEST_F"] + g["PENDING_KINDS"]
    bf = slice(n_glob, n_glob + g["N_BOARD"] * g["MINION_F"])
    bc = slice(19, 19 + g["N_BOARD"])
    sc = slice(19 + g["N_BOARD"] + g["N_HAND"], 19 + g["N_BOARD"] + g["N_HAND"] + N_SHOP)

    @torch.no_grad()
    def logits(rows, f=None, c=None):
        f = d["features"][rows] if f is None else f
        c = d["cards"][rows] if c is None else c
        out = []
        for i in range(0, len(rows), bs):
            lg, _ = model(torch.as_tensor(f[i:i + bs]), torch.as_tensor(c[i:i + bs], dtype=torch.long),
                          torch.as_tensor(d["mask"][rows[i:i + bs]]))
            out.append(lg.numpy())
        return np.concatenate(out) if out else np.zeros((0, len(d["mask"][0])))

    res = {}
    for k in ("buy", "sell", "choose"):
        rows = va[kind[va] == k]
        res[f"{k}_acc"] = float((logits(rows).argmax(1) == a[rows]).mean()) if len(rows) else None
        res[f"n_{k}"] = len(rows)
    rows = va[kind[va] == "buy"]
    pick = lambda lg: lg[:, A_BUY:A_BUY + N_SHOP].argmax(1)
    p = pick(logits(rows))
    res["buy_pick_acc"] = float((p == a[rows] - A_BUY).mean())
    rng = np.random.default_rng(swap_seed)
    donor = np.empty_like(rows)
    for t in np.unique(turn[rows]):
        pool = va[(turn[va] == t) & (d["cards"][va, bc] > 0).any(1)]
        for j in np.flatnonzero(turn[rows] == t):
            other = pool[d["game"][pool] != d["game"][rows[j]]]
            donor[j] = rng.choice(other) if len(other) else rows[j]
    f, c = d["features"][rows].copy(), d["cards"][rows].copy()
    f[:, bf], c[:, bc] = d["features"][donor, bf], d["cards"][donor, bc]
    res["swap_buy_pick_acc"] = float((pick(logits(rows, f, c)) == a[rows] - A_BUY).mean())

    def main_type(board):
        r = table.races[table.normal[board[board > 0]]]
        counts = [((r >> k) & 1).sum() for k in range(11)]
        k = int(np.argmax(counts))
        return k if counts[k] >= 3 else None

    match_m, match_h, n = 0, 0, 0
    for j, r in enumerate(rows):
        k = main_type(d["cards"][r, bc])
        if k is None:
            continue
        shop = d["cards"][r, sc]
        m_card, h_card = table.normal[shop[p[j]]], table.normal[shop[a[r] - A_BUY]]
        match_m += _has_type(table, m_card, k)
        match_h += _has_type(table, h_card, k)
        n += 1
    res["tribe_match"] = match_m / n if n else None
    res["human_tribe_match"] = match_h / n if n else None
    res["n_tribe"] = n
    return res


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m taverngym.rl buys")
    ap.add_argument("checkpoint")
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--first-turn", type=int, default=7)
    a = ap.parse_args(argv)
    print(json.dumps(evaluate(a.checkpoint, a.data, a.seed, a.val_frac, a.first_turn)))


if __name__ == "__main__":
    main()
