"""Record one game of a policy, decision by decision, for watching it afterwards.

    python -m taverngym.rl trace runs/ppo/final.pt --seed 7 --out traces/ppo-seed7.json
    python -m taverngym.rl trace bot --seed 7 --out traces/bot-seed7.json

The policy plays `--seat` (0) of an eight-player game; scripted bots play the others. The
trace is a JSON file that holds:

- the recipe of the game: `seed`, `config` (the rules played: for a checkpoint, the ones it
  was trained with unless `--rules` is given) and a `journal` of every action of every seat, as
  `{"op": "step", "p": seat, "action": index}`. Replaying the journal from the seed rebuilds
  the game exactly (Tavern Workbench does this to show any moment of it);
- one entry per decision of the policy's seat in `decisions`: where it falls in the journal
  (`j`), the turn, the seat's Health, Tier and Gold, the action taken with a readable
  `label`, and for a checkpoint the value estimate, the policy's entropy, the probability of
  the action taken and `probs`, the `[action, probability]` pairs of every legal action (or
of the `--top` most probable), most probable first. `bot` is what the scripted bot
  would have done in the same position (asking the bot does not move the game's random
  stream);
- the final `placements` and `health` of every seat.

Tavern Workbench's agent tab lists the traces of its `traces/` folder (or opens a file) and
shows the timeline, the probabilities and the game itself at any decision.
"""

import json
import math
from pathlib import Path

import numpy as np

#: Bumped when a field changes meaning.
TRACE_VERSION = 1


def _card(c):
    if not isinstance(c, dict):
        return None
    out = {"name": c.get("name") or c.get("id") or "?"}
    kind = c.get("type") or c.get("kind")  # board and shop minions carry neither
    if kind in (None, "minion") and c.get("atk") is not None and c.get("hp") is not None:
        out["stats"] = [c["atk"], c["hp"]]
    if c.get("golden"):
        out["golden"] = True
    return out


def _at(zone, i):
    return _card(zone[i]) if isinstance(zone, list) and 0 <= i < len(zone) else None


def _by_eid(view, eid):
    me = view.get("me", {})
    for zone, where in ((me.get("board"), "board"), (me.get("shop"), "shop"),
                        (me.get("hand"), "hand")):
        for c in zone or []:
            if isinstance(c, dict) and c.get("eid") == eid:
                out = _card(c)
                out["zone"] = where
                return out
    for o in view.get("opponents", []) or []:
        for c in o.get("board", []) or []:
            if isinstance(c, dict) and c.get("eid") == eid:
                out = _card(c)
                out["zone"] = "opponent"
                return out
    return None


def describe(view, a):
    """What flat action `a` does in the position of `view` (a `Game.view` dict), as
    `{"verb": ..., "card": {...}, ...}`. Verbs: end, refresh, freeze, upgrade, hero_power,
    dark_gift, cancel, buy, sell, activate, choose, play, magnetize, move."""
    A = view["actions"]
    me = view.get("me", {})
    n_pos, n_board = A["N_POS"], A["N_BOARD"]
    fixed = {A["END"]: "end", A["REFRESH"]: "refresh", A["FREEZE"]: "freeze",
             A["UPGRADE"]: "upgrade", A["DARK_GIFT"]: "dark_gift", A["CANCEL"]: "cancel"}
    if a in fixed:
        return {"verb": fixed[a]}
    if A["HERO_POWER"] <= a < A["DARK_GIFT"]:
        slot = a - A["HERO_POWER"]
        powers = me.get("hero_powers") or []
        hp = next((h for h in powers if h.get("slot") == slot), None)
        return {"verb": "hero_power", "slot": slot, "card": _card(hp)}
    if A["BUY"] <= a < A["SELL"]:
        return {"verb": "buy", "index": a - A["BUY"], "card": _at(me.get("shop"), a - A["BUY"])}
    if A["SELL"] <= a < A["ACTIVATE"]:
        i = a - A["SELL"]
        return {"verb": "sell", "index": i, "card": _at(me.get("board"), i)}
    if A["ACTIVATE"] <= a < A["CHOOSE"]:
        i = a - A["ACTIVATE"]
        return {"verb": "activate", "index": i, "card": _at(me.get("board"), i)}
    if A["CHOOSE"] <= a < A["PLAY"]:
        i = a - A["CHOOSE"]
        out = {"verb": "choose", "index": i}
        pend = me.get("pending") or {}
        out["kind"] = pend.get("kind")
        if pend.get("kind") == "target":
            targets = pend.get("targets") or []
            if i < len(targets):
                out["card"] = _by_eid(view, targets[i])
        elif pend.get("kind") == "choose_one":
            out["card"] = _card(pend.get("source"))
        else:
            out["card"] = _at(pend.get("options"), i)
        return out
    if A["PLAY"] <= a < A["MAGNETIZE"]:
        h, pos = divmod(a - A["PLAY"], n_pos)
        return {"verb": "play", "hand": h, "pos": pos, "card": _at(me.get("hand"), h)}
    if A["MAGNETIZE"] <= a < A["MOVE"]:
        h, b = divmod(a - A["MAGNETIZE"], n_board)
        return {"verb": "magnetize", "hand": h, "board": b, "card": _at(me.get("hand"), h),
                "onto": _at(me.get("board"), b)}
    f, t = divmod(a - A["MOVE"], n_board)
    return {"verb": "move", "from": f, "to": t, "card": _at(me.get("board"), f)}


def _state(view):
    me = view.get("me", {})
    return {
        "turn": view.get("turn"),
        "phase": view.get("phase"),
        "health": me.get("health"),
        "armor": me.get("armor"),
        "tier": me.get("tier"),
        "gold": me.get("gold"),
        "max_gold": me.get("max_gold"),
        "board": len(me.get("board") or []),
        "hand": len(me.get("hand") or []),
    }


class _Policy:
    """Chooses the action of the traced seat and says how it saw the position."""

    def __init__(self, policy, greedy, seed, top):
        import torch

        from taverngym.rl.model import checkpoint_rules, load_checkpoint

        self.kind = policy if policy in ("bot", "random") else "checkpoint"
        self.greedy, self.top = greedy, top
        self.rng = np.random.default_rng(seed)
        self.info = {"kind": self.kind}
        self.model, self.ckpt = None, None
        if self.kind == "checkpoint":
            self.model, self.ckpt = load_checkpoint(policy)
            self.model.eval()
            recorded, trained = checkpoint_rules(self.ckpt)
            self.info.update({"path": str(policy), "dims": self.ckpt.get("dims"),
                              "env": self.ckpt.get("env"), "greedy": greedy})
            if recorded:
                self.info["trained_rules"] = trained
        self.torch = torch

    def choose(self, game, p, mask, view):
        legal = np.flatnonzero(mask)
        if self.kind == "bot":
            return game.bot_action(p), {}
        if self.kind == "random":
            return int(self.rng.choice(legal)), {"p": 1.0 / len(legal)}
        torch = self.torch
        f, c = game.observe(p)
        feats = torch.as_tensor(np.frombuffer(f, dtype="<f4").copy())[None]
        cards = torch.as_tensor(np.frombuffer(c, dtype="<i4").astype(np.int64))[None]
        m = torch.as_tensor(mask)[None]
        with torch.no_grad():
            logits, value = self.model(feats, cards, m)
        probs = torch.softmax(logits[0], -1).numpy().astype(np.float64)
        probs[~mask] = 0.0
        probs /= probs.sum()
        a = int(probs.argmax()) if self.greedy else int(self.rng.choice(len(probs), p=probs))
        nz = probs[legal]
        entropy = float(-(nz * np.log(np.maximum(nz, 1e-12))).sum())
        order = legal[np.argsort(-probs[legal], kind="stable")]
        if self.top:
            order = order[: self.top]
        # [action, probability] of the legal actions, most probable first.
        dist = [[int(b), round(float(probs[b]), 5)] for b in order]
        v = float(value[0])
        return a, {
            "p": round(float(probs[a]), 5),
            "value": round(v, 5),
            # The value estimates the placement reward, linear from 1 (1st) to -1 (8th).
            "expected_placement": round(4.5 - 3.5 * v, 3),
            "entropy": round(entropy, 4),
            "max_entropy": round(math.log(len(legal)), 4),
            "probs": dist,
        }


def record(policy, seed=1, seat=0, rules=None, greedy=False, top=0, max_steps=20000,
           policy_seed=None):
    """Play one game with `policy` (a checkpoint path, "bot" or "random") on `seat` and return
    the trace as a dict. `policy_seed` seeds the policy's sampling (default: `seed`); `top`
    keeps only that many of the most probable actions per decision (0: every legal one).
    A checkpoint plays under the rules it was trained with when `rules` is None."""
    import taverngym
    from taverngym.rl.model import rules_for_checkpoint

    pol = _Policy(policy, greedy, seed if policy_seed is None else policy_seed, top)
    if pol.ckpt is not None:
        rules = rules_for_checkpoint(pol.ckpt, rules, str(policy))
    config_json = json.dumps(rules) if rules is not None else None
    game = taverngym.Game(seed, config_json)
    # Tavern Workbench replays the journal with the event log on: play with it on as well,
    # so that both runs take exactly the same path through the engine.
    game.set_record_log(True)
    journal, decisions = [], []
    n = game.num_players
    steps = 0
    while not game.is_over() and steps < max_steps:
        moved = False
        for p in range(n):
            if game.is_over() or not game.needs_action(p):
                continue
            if p != seat:
                a = game.bot_action(p)
            else:
                mask = np.frombuffer(game.legal_mask(p), dtype=np.uint8).astype(bool)
                view = json.loads(game.view(p))
                a, extra = pol.choose(game, p, mask, view)
                d = {"j": len(journal), **_state(view), "action": int(a),
                     "name": taverngym.action_name(int(a)), "label": describe(view, int(a)),
                     "legal": int(mask.sum())}
                if pol.kind != "bot":
                    d["bot"] = game.bot_action(p)
                    d["bot_label"] = describe(view, d["bot"])
                d.update(extra)
                decisions.append(d)
            game.step(p, int(a))
            journal.append({"op": "step", "p": p, "action": int(a)})
            moved = True
            steps += 1
        if not moved:
            break
    return {
        "kind": "agent_trace",
        "trace_version": TRACE_VERSION,
        "seed": seed,
        "config": rules,
        "seat": seat,
        "policy": pol.info,
        "engine_version": taverngym.version(),
        "game_version": taverngym.game_version(),
        "finished": game.is_over(),
        "turns": game.turn,
        "placements": list(game.placements()),
        "health": list(game.health()),
        "placement": int(game.placements()[seat]),
        "decisions": decisions,
        "journal": journal,
    }


def main(policy, out, seed=1, seat=0, rules=None, greedy=False, top=0, policy_seed=None):
    tr = record(policy, seed, seat, rules, greedy, top, policy_seed=policy_seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tr, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"out": str(out), "placement": tr["placement"], "turns": tr["turns"],
                      "decisions": len(tr["decisions"]), "journal": len(tr["journal"])}))
    return tr
