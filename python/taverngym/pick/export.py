"""Train one pick model on every game and export it as JSON for tools outside PyTorch.

    python -m taverngym.pick export --data runs/replays.npz --out pick_model.json

The model is trained like the experiment's variant (`pre_ft` by default: metric-learning
pretraining, then fine-tuning), early-stopped on 15% of the games, and its softmax temperature
is fitted on those games so that the probabilities are calibrated.

JSON (`format: taverngym-pick-v1`):
- `embeddings`: {card id: e(card)} for every card (Golden cards use their normal card's).
- `layers`: weights as row-major [out][in] lists with biases: `phi` (dim -> hidden, ReLU),
  `ctx` (two layers, ReLU between), `item` (dim -> hidden), `pop` (dim -> 1).
- `glob`: the global features in order; `temperature`; training metadata.

Scoring a Tavern (what `PickModel.forward` does):
  b = phi(e) for the warband cards, h_ = phi(e) for the hand cards
  h = ctx([mean(b), max(b), mean(h_), glob])        (pools over no card are zero)
  score_i = item(e_i) . h + pop(e_i);  P = softmax(score / temperature) over buyable slots
"""

import json

import numpy as np
import torch
import torch.nn.functional as F

from taverngym.pick import data as D
from taverngym.pick import experiment as X
from taverngym.pick.cards import CardTable

GLOB = ["turn/20", "health/40", "gold/10", *[f"tier=={t}" for t in range(1, 7)],
        *[f"lobby:{r}" for r in ("BEAST", "DEMON", "DRAGON", "ELEMENTAL", "MECHANICAL",
                                 "MURLOC", "PIRATE", "QUILBOAR", "UNDEAD", "ABERRATION",
                                 "NAGA")]]


@torch.no_grad()
def fit_temperature(model, t, idx):
    """The temperature (0.25 to 4) with the lowest NLL on rows `idx`."""
    model.eval()
    logits = X._logits(model, t, torch.as_tensor(idx))
    y = t["y"][torch.as_tensor(idx)]
    grid = np.exp(np.linspace(np.log(0.25), np.log(4), 81))
    nll = [F.cross_entropy(logits / T, y).item() for T in grid]
    return float(grid[int(np.argmin(nll))]), float(min(nll)), float(
        F.cross_entropy(logits, y).item())


def _lin(layer):
    return {"w": np.round(layer.weight.detach().numpy(), 6).tolist(),
            "b": np.round(layer.bias.detach().numpy(), 6).tolist()}


def train_and_export(data, out, variant="pre_ft", seed=0, cfg=None, log=print):
    cfg = cfg or X.ExperimentConfig()
    torch.set_num_threads(cfg.torch_threads)
    if variant == "pop":
        raise ValueError("export needs a variant with a card encoder")
    table = CardTable()
    d = D.load(data)
    buys = D.extract_buys(d, table)
    games = np.unique(buys.game)
    log(f"{len(buys)} buys from {len(games)} games; training {variant}")
    model, scale = X.make_model(variant, table, buys.glob.shape[1], cfg, games, d, buys, seed)
    X.train_pick(model, buys, cfg, seed, enc_lr_scale=scale)
    _, va = X.inner_split(buys, seed)
    t = X._tensors(buys)
    T, nll_t, nll_1 = fit_temperature(model, t, va)
    m = X.evaluate(model, t, va)
    log(f"validation (15% of games): nll {nll_1:.3f} -> {nll_t:.3f} at temperature {T:.2f}, "
        f"top1 {m['top1']:.3f}")
    with torch.no_grad():
        emb = model.encoder(torch.arange(table.n)).numpy()
    embeddings = {table.ids[i]: np.round(emb[i], 6).tolist() for i in range(1, table.n)}
    doc = {
        "format": "taverngym-pick-v1",
        "variant": variant,
        "dim": model.encoder.dim,
        "hidden": model.item.out_features,
        "glob": GLOB,
        "temperature": T,
        "layers": {"phi": _lin(model.phi[0]), "ctx": [_lin(model.ctx[0]), _lin(model.ctx[2])],
                   "item": _lin(model.item), "pop": _lin(model.pop)},
        "embeddings": embeddings,
        "meta": {"games": len(games), "buys": len(buys), "seed": seed,
                 "val_nll": nll_t, "val_top1": m["top1"],
                 "game_version": _game_version(), "data": str(data)},
    }
    with open(out, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    log(f"wrote {out}")
    return model, table, doc


def _game_version():
    import taverngym

    return taverngym.game_version()


def score(doc, shop, board, hand, glob):
    """Probabilities over `shop` (card ids, None = cannot be bought) from an exported model,
    in plain numpy: the reference for other implementations."""
    E = doc["embeddings"]
    L = doc["layers"]
    lin = lambda p, x: x @ np.array(p["w"]).T + np.array(p["b"])
    emb = lambda ids: np.array([E[i] for i in ids]).reshape(len(ids), doc["dim"])
    hid = doc["hidden"]
    b = np.maximum(lin(L["phi"], emb(board)), 0) if board else np.zeros((0, hid))
    h_ = np.maximum(lin(L["phi"], emb(hand)), 0) if hand else np.zeros((0, hid))
    pool = lambda x, f: f(x, 0) if len(x) else np.zeros(hid)
    ctx = np.concatenate([pool(b, np.mean), pool(b, np.max), pool(h_, np.mean), glob])
    h = lin(L["ctx"][1], np.maximum(lin(L["ctx"][0], ctx), 0))
    s = np.full(len(shop), -np.inf)
    for i, c in enumerate(shop):
        if c is not None:
            e = np.array(E[c])
            s[i] = (lin(L["item"], e) @ h + lin(L["pop"], e)[0]) / doc["temperature"]
    p = np.exp(s - s.max())
    return p / p.sum()
