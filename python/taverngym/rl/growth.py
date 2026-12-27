"""How much a policy grows its warband in one turn, from the positions humans were in.

    python -m taverngym.rl growth runs/ppo1/best.pt --boards boards.json

Placements against weak opponents do not show whether a policy can build a late warband. Here it
takes the human's place at the start of a turn (the `starts` of a `taverngym.replay boards` file)
and plays that turn; the table compares the total stats (Attack + Health of the warband) it adds
with what the human added. Some warbands keep their strength in the hand (Choral Mrrrglr, Diremuck
Forager...): with such a card on the board, what it takes from the hand counts too
(`hand_strength`). The Tavern after a Refresh is drawn anew, so each position is played
`samples` times.
"""

import functools
import json

import numpy as np
import torch

BOARD_AT, N_BOARD, CARD_F = 68, 7, 34  # crates/taverngym/src/obs.rs
HAND_AT, N_HAND, ITEM_F = BOARD_AT + N_BOARD * CARD_F, 10, 43
MURLOC_AT = 8 + 13 + 5  # in a minion's floats
BOARD_CARDS_AT = 19  # the warband in the card list

# Minions that fight with the hand: what a plain copy takes from it (a Golden one: twice).
#   all     the stats of every minion in hand
#   murloc  summons the biggest Murloc in hand      any  summons the biggest minion in hand
#   attack  the Attack of the hand minion with the most
#   twice   gives two Murlocs the stats of the hand minion with the most Attack
HAND_PAYOFFS = {
    "BG26_354": "all",  # Choral Mrrrglr
    "BG34_Giant_321": "all",  # Timewarped Mrrrglr
    "BG27_556": "murloc",  # Diremuck Forager
    "BG26_350": "murloc",  # Bassgill
    "BG34_140": "murloc",  # Expert Aviator
    "BG34_Giant_071": "any",  # Timewarped Bassgill
    "BG34_142": "attack",  # Costume Enthusiast
    "BG34_143": "twice",  # Dramaloc
}


@functools.lru_cache(maxsize=1)
def _catalog():
    """(card index in an observation -> (payoff, copies), the same by card id, ids of the
    Murlocs)."""
    import taverngym

    cards = json.loads(taverngym.catalog_json())
    by_index, by_id = {}, {}
    for i, c in enumerate(cards):
        kind = HAND_PAYOFFS.get(c["normal_id"] or c["id"])
        if kind:
            by_index[i + 1] = by_id[c["id"]] = kind, 2 if c["normal_id"] else 1
    return by_index, by_id, {c["id"] for c in cards if {"MURLOC", "ALL"} & set(c["races"])}


def hand_strength(payoffs, hand):
    """The stats that the `payoffs` ((kind, copies) of each such minion on the board) take from a
    `hand` of (Attack, Health, is a Murloc). A card in hand is summoned once per combat."""
    if not payoffs or not hand:
        return 0.0
    best = max(hand)  # the most Attack
    total, left = 0.0, sorted(hand, key=lambda m: m[0] + m[1], reverse=True)
    # Those that take any minion choose last, so that they leave the Murlocs to the others.
    for kind, n in sorted(payoffs, key=lambda p: p[0] == "any"):
        if kind == "all":
            total += n * sum(a + h for a, h, _ in hand)
        elif kind == "attack":
            total += n * best[0]
        elif kind == "twice":
            total += 2 * n * (best[0] + best[1])
        else:
            for _ in range(n):
                m = next((m for m in left if m[2] or kind == "any"), None)
                if m is not None:
                    left.remove(m)
                    total += m[0] + m[1]
    return float(total)


def warband_stats(features, cards=None):
    """Total Attack + Health of the warband in an observation, with what it takes from the hand
    in combat when the observation's `cards` are given."""
    b = features[BOARD_AT:BOARD_AT + N_BOARD * CARD_F].reshape(N_BOARD, CARD_F)
    total = float(b[:, 1:3].sum() * 10)
    if cards is None:
        return total
    known = _catalog()[0]
    payoffs = [known[c] for c in cards[BOARD_CARDS_AT:BOARD_CARDS_AT + N_BOARD].tolist()
               if c in known]
    if not payoffs:
        return total
    h = features[HAND_AT:HAND_AT + N_HAND * ITEM_F].reshape(N_HAND, ITEM_F)
    head = ITEM_F - CARD_F
    hand = [(float(m[head + 1] * 10), float(m[head + 2] * 10), bool(m[head + MURLOC_AT]))
            for m in h if m[0] and m[1]]  # present, a minion
    return total + hand_strength(payoffs, hand)


def snapshot_stats(snap):
    """`warband_stats` of a position of a `taverngym.replay boards` file."""
    _, known, murlocs = _catalog()
    total = sum(c["atk"] + c["hp"] for c in snap["board"])
    payoffs = [known[c["id"]] for c in snap["board"] if c["id"] in known]
    hand = [(c["atk"], c["hp"], c["id"] in murlocs) for c in snap.get("hand", ()) if "atk" in c]
    return total + hand_strength(payoffs, hand)


def _state(features, cards):
    """(total stats of the warband, Gold) from an observation."""
    return warband_stats(features, cards), float(features[7] * 10)


def _positions(recordings, turns, rules, samples):
    from taverngym import Game

    out = []
    for i, rec in enumerate(recordings):
        ends = {t["turn"]: snapshot_stats(t) for t in rec["turns"]}
        cfg = json.dumps({**(rules or {}), "lobby_types": rec.get("lobby_types", [])})
        for snap in rec.get("starts", []):
            t = snap["turn"]
            if t not in turns:
                continue
            start = snapshot_stats(snap)
            try:
                games = [Game.from_snapshot(json.dumps(snap), 7919 * k + 31 * i + t, cfg)
                         for k in range(samples)]
            except ValueError:  # a card the table lacks
                continue
            out.append({"turn": t, "start": start, "human": ends[t] - start, "games": games})
    return out


def _play_turn(games, act, max_actions=100):
    """Play every game to the end of its turn; (total stats, Gold) of seat 0 just before."""
    from taverngym import N_ACTIONS, OBS_CARDS, OBS_FLOATS

    last = [None] * len(games)
    live = list(range(len(games)))
    for _ in range(max_actions):
        if not live:
            break
        obs = [games[i].observe(0) for i in live]
        f = np.stack([np.frombuffer(o[0], dtype="<f4") for o in obs]).reshape(-1, OBS_FLOATS)
        c = np.stack([np.frombuffer(o[1], dtype="<i4") for o in obs]).reshape(-1, OBS_CARDS)
        m = np.stack([np.frombuffer(games[i].legal_mask(0), dtype=np.uint8) for i in live])
        actions = act(f, c, m.reshape(-1, N_ACTIONS).astype(bool), [games[i] for i in live])
        still = []
        for i, x, k, a in zip(live, f, c, actions):
            last[i] = _state(x, k)
            if a == 0:  # End Turn
                continue
            try:
                games[i].step(0, int(a))
            except ValueError:  # an effect of the last action killed the hero
                continue
            still.append(i)
        live = still
    return last


def growth(policy, recordings, turns=range(6, 13), samples=8, rules=None, greedy=False,
           seed=0, device="auto", batch=1024):
    """Per turn: the number of positions, the median stats at the start, the median stats added
    by the human and by the policy (its mean over the samples), and the Gold the policy leaves.
    `policy` is a checkpoint path, an `ActorCritic` or "bot"."""
    from taverngym.rl.model import load_checkpoint, resolve_device, rules_for_checkpoint

    model = None
    if isinstance(policy, str) and policy != "bot":
        model, ckpt = load_checkpoint(policy)
        rules = rules_for_checkpoint(ckpt, rules, policy)
        model.to(resolve_device(device)).eval()
    elif not isinstance(policy, str):
        model = policy
    torch.manual_seed(seed)

    def act(f, c, m, games):
        if model is None:
            return [g.bot_action(0) for g in games]
        dev = next(model.parameters()).device
        a, _, _ = model.act(torch.as_tensor(f.copy(), device=dev),
                            torch.as_tensor(c.copy(), dtype=torch.long, device=dev),
                            torch.as_tensor(m, device=dev), greedy=greedy)
        return a.cpu().numpy()

    pos = _positions(recordings, set(turns), rules, samples)
    if not pos:
        raise ValueError("the recordings have no starts on these turns")
    flat = [g for p in pos for g in p["games"]]
    ends = [e for i in range(0, len(flat), batch) for e in _play_turn(flat[i:i + batch], act)]
    for i, p in enumerate(pos):
        e = np.asarray(ends[i * samples:(i + 1) * samples])
        p["policy"], p["gold"] = float(e[:, 0].mean()) - p["start"], float(e[:, 1].mean())
    out = []
    for t in sorted({p["turn"] for p in pos}):
        q = [p for p in pos if p["turn"] == t]
        med = {k: float(np.median([p[k] for p in q])) for k in ("start", "human", "policy")}
        out.append({"turn": t, "positions": len(q), **med,
                    "gold_left": float(np.mean([p["gold"] for p in q]))})
    return out


def table(rows):
    head = ("turn", "positions", "start", "human", "policy", "gold_left")
    lines = [" ".join(f"{h:>10}" for h in head)]
    for r in rows:
        lines.append(" ".join(f"{r[h]:>10.1f}" if isinstance(r[h], float) else f"{r[h]:>10}"
                              for h in head))
    return "\n".join(lines)
