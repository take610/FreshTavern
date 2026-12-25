"""How much a policy grows its warband in one turn, from the positions humans were in.

    python -m taverngym.rl growth runs/ppo1/best.pt --boards boards.json

Placements against weak opponents do not show whether a policy can build a late warband. Here it
takes the human's place at the start of a turn (the `starts` of a `taverngym.replay boards` file)
and plays that turn; the table compares the total stats (Attack + Health of the warband) it adds
with what the human added. The Tavern after a Refresh is drawn anew, so each position is played
`samples` times.
"""

import json

import numpy as np
import torch

BOARD_AT, N_BOARD, CARD_F = 68, 7, 34  # crates/taverngym/src/obs.rs


def warband_stats(features):
    """Total Attack + Health of the warband in an observation."""
    b = features[BOARD_AT:BOARD_AT + N_BOARD * CARD_F].reshape(N_BOARD, CARD_F)
    return float(b[:, 1:3].sum() * 10)


def _state(features):
    """(total stats of the warband, Gold) from an observation."""
    return warband_stats(features), float(features[7] * 10)


def _positions(recordings, turns, rules, samples):
    from taverngym import Game

    out = []
    for i, rec in enumerate(recordings):
        ends = {t["turn"]: sum(c["atk"] + c["hp"] for c in t["board"]) for t in rec["turns"]}
        cfg = json.dumps({**(rules or {}), "lobby_types": rec.get("lobby_types", [])})
        for snap in rec.get("starts", []):
            t = snap["turn"]
            if t not in turns:
                continue
            start = sum(c["atk"] + c["hp"] for c in snap["board"])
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
        for i, x, a in zip(live, f, actions):
            last[i] = _state(x)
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
