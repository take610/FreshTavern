"""Does metric-learned card embedding help the board-conditional pick model on little data?

Every pick model is the same conditional choice among the cards offered (`model.PickModel`);
the variants differ only in the card representation:

| variant | card representation |
| :--- | :--- |
| `pop` | one logit per card, no context (exposure-corrected popularity) |
| `attr` | f(attributes), learned with the pick model |
| `id` | r(card id), random start (what the policy's embedding does today) |
| `attr_id` | f + r, random start |
| `pre_frozen` | f + r pretrained by metric learning on the training games, then frozen |
| `pre_ft` | the same, fine-tuned with a 10x lower learning rate |

Splits: random held-out games (`--seeds`), and held-out archetypes (every game whose last
warband is mostly one type, for each type with enough games). Each split is run with
`--fracs` of its training games (learning curve). Pretraining only sees the training games of
its run. Metrics on the held-out buys: NLL, top-1 / top-3 accuracy, expected calibration error
of the top choice, and the NLL on buys of cards bought fewer than 5 times in training.
"""

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from taverngym.pick import data as D
from taverngym.pick.cards import RACE_NAMES, CardTable
from taverngym.pick.metric import pretrain
from taverngym.pick.model import CardEncoder, PickModel

VARIANTS = ("pop", "attr", "id", "attr_id", "pre_frozen", "pre_ft")


@dataclass
class ExperimentConfig:
    data: str = "runs/replays.npz"
    out: str = "runs/pick-exp"
    variants: tuple = VARIANTS
    fracs: tuple = (0.25, 0.5, 1.0)
    seeds: tuple = (0, 1, 2, 3, 4)
    test_frac: float = 0.2
    archetypes: bool = True
    min_archetype_games: int = 15
    positives: tuple = ("board", "buy_context")
    negatives: str = "lobby_tier"
    dim: int = 32
    hidden: int = 64
    pretrain_steps: int = 2000
    epochs: int = 80
    patience: int = 8
    lr: float = 3e-3
    weight_decay: float = 1e-4
    residual_l2: float = 1e-2
    batch: int = 256
    torch_threads: int = 4
    extra: dict = field(default_factory=dict)


def _tensors(b):
    def t(x, dt=torch.long):
        return torch.as_tensor(x, dtype=dt)

    return {"shop": t(b.shop), "board": t(b.board), "hand": t(b.hand),
            "glob": t(b.glob, torch.float32), "y": t(b.y)}


def _logits(model, t, idx):
    return model(t["shop"][idx], t["board"][idx], t["hand"][idx], t["glob"][idx])


def inner_split(buys, seed):
    """(train rows, validation rows): 15% of the games of `buys` for early stopping."""
    games = np.unique(buys.game)
    rng = np.random.default_rng(seed + 1000)
    val_g = rng.choice(games, size=max(1, round(len(games) * 0.15)), replace=False)
    is_val = np.isin(buys.game, val_g)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def train_pick(model, buys, cfg, seed, enc_lr_scale=1.0):
    """Train on 85% of the games of `buys`, early-stopped on the other 15%."""
    tr, va = inner_split(buys, seed)
    t = _tensors(buys)
    enc = list(model.encoder.parameters()) if model.encoder is not None else []
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    groups = [{"params": rest, "lr": cfg.lr}]
    trainable_enc = [p for p in enc if p.requires_grad]
    if trainable_enc:
        groups.append({"params": trainable_enc, "lr": cfg.lr * enc_lr_scale})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(cfg.epochs):
        model.train()
        perm = torch.as_tensor(tr)[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(perm), cfg.batch):
            j = perm[i:i + cfg.batch]
            loss = F.cross_entropy(_logits(model, t, j), t["y"][j])
            if model.encoder is not None and any(p.requires_grad for p in enc):
                ids = torch.cat([t["shop"][j].flatten(), t["board"][j].flatten()])
                loss = loss + cfg.residual_l2 * model.encoder.residual_penalty(ids)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = evaluate(model, t, va)["nll"]
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate(model, t, idx, rare=None, bins=10):
    model.eval()
    idx = torch.as_tensor(idx, dtype=torch.long)
    if len(idx) == 0:
        return {"n": 0, "nll": float("nan")}
    logits = _logits(model, t, idx)
    y = t["y"][idx]
    logp = logits.log_softmax(-1)
    nll = -logp[torch.arange(len(y)), y]
    p = logp.exp()
    conf, pred = p.max(-1)
    correct = (pred == y).float()
    top3 = (logits.topk(3, dim=-1).indices == y.unsqueeze(1)).any(1).float()
    ece = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            ece += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].mean().item())
    out = {"n": len(y), "nll": nll.mean().item(), "top1": correct.mean().item(),
           "top3": top3.mean().item(), "ece": ece}
    if rare is not None:
        r = torch.as_tensor(rare[idx.numpy()])
        out["n_rare"] = int(r.sum())
        out["nll_rare"] = nll[r].mean().item() if r.any() else float("nan")
    return out


def make_model(variant, table, glob_dim, cfg, train_games, d, buys, seed, cache=None):
    """(model, encoder learning-rate scale). `cache` (a dict) keeps the pretrained encoder
    weights so that `pre_frozen` and `pre_ft` share one pretraining."""
    torch.manual_seed(seed)
    if variant == "pop":
        return PickModel(table.n, glob_dim, None, cfg.hidden), 1.0
    use_attr = variant != "id"
    use_id = variant != "attr"
    enc = CardEncoder(table, cfg.dim, cfg.hidden, use_attr=use_attr, use_id=use_id)
    scale = 1.0
    if variant.startswith("pre"):
        if cache is not None and "encoder" in cache:
            enc.load_state_dict(cache["encoder"])
        else:
            pairs = D.positive_pairs(d, table, buys, cfg.positives, games=train_games)
            pretrain(enc, table, pairs, cfg.negatives, steps=cfg.pretrain_steps,
                     residual_l2=cfg.residual_l2, seed=seed)
            if cache is not None:
                cache["encoder"] = {k: x.clone() for k, x in enc.state_dict().items()}
        if variant == "pre_frozen":
            for p in enc.parameters():
                p.requires_grad_(False)
        else:
            scale = 0.1
    return PickModel(table.n, glob_dim, enc, cfg.hidden), scale


def splits(cfg, d, table, buys):
    """(name, test games, training-pool games) for every split."""
    games = np.unique(buys.game)
    for s in cfg.seeds:
        rng = np.random.default_rng(s)
        test = rng.choice(games, size=round(len(games) * cfg.test_frac), replace=False)
        yield f"games/seed{s}", s, test, np.setdiff1d(games, test)
    if cfg.archetypes:
        arch = D.archetype_of_games(d, table)
        for k, name in enumerate(RACE_NAMES):
            test = np.array([g for g in games if arch.get(g) == k])
            if len(test) >= cfg.min_archetype_games:
                yield f"archetype/{name.lower()}", 0, test, np.setdiff1d(games, test)


def run(cfg, log=print):
    torch.set_num_threads(cfg.torch_threads)
    table = CardTable()
    d = D.load(cfg.data)
    buys = D.extract_buys(d, table)
    t_all = _tensors(buys)
    log(f"{len(buys)} buys from {len(np.unique(buys.game))} games")
    results = []
    for split, seed, test_g, pool_g in splits(cfg, d, table, buys):
        test_idx = np.flatnonzero(np.isin(buys.game, test_g))
        for frac in cfg.fracs:
            rng = np.random.default_rng(seed + 7)
            tr_g = rng.permutation(pool_g)[:max(2, round(len(pool_g) * frac))]
            tr = buys.take(np.flatnonzero(np.isin(buys.game, tr_g)))
            counts = np.bincount(tr.chosen, minlength=table.n)
            rare = counts[buys.chosen] < 5
            cache = {}
            for v in cfg.variants:
                t0 = time.time()
                model, scale = make_model(v, table, buys.glob.shape[1], cfg, tr_g, d, buys,
                                          seed, cache)
                train_pick(model, tr, cfg, seed, enc_lr_scale=scale)
                m = evaluate(model, t_all, test_idx, rare=rare)
                row = {"split": split, "frac": frac, "train_games": len(tr_g),
                       "train_buys": len(tr), "variant": v, **m,
                       "seconds": round(time.time() - t0, 1)}
                results.append(row)
                log(f"{split:22s} frac {frac:.2f} {v:10s} nll {m['nll']:.3f} "
                    f"top1 {m['top1']:.3f} top3 {m['top3']:.3f} ece {m['ece']:.3f} "
                    f"rare {m.get('nll_rare', float('nan')):.3f} ({row['seconds']}s)")
    return results


def summarize(results):
    """Markdown tables: held-out games (mean ± sd over seeds) and held-out archetypes."""
    import collections

    lines = []
    games = [r for r in results if r["split"].startswith("games/")]
    arch = [r for r in results if r["split"].startswith("archetype/")]
    fracs = sorted({r["frac"] for r in results})
    variants = list(dict.fromkeys(r["variant"] for r in results))

    def table(rows, title):
        if not rows:
            return
        lines.append(f"### {title}\n")
        for metric in ("nll", "top1", "ece", "nll_rare"):
            lines.append(f"**{metric}**\n")
            hdr = "| variant | " + " | ".join(
                f"{f:.0%} ({int(np.mean([r['train_games'] for r in rows if r['frac'] == f]))} games)"
                for f in fracs) + " |"
            lines.append(hdr)
            lines.append("| :--- |" + " ---: |" * len(fracs))
            for v in variants:
                cells = []
                for f in fracs:
                    xs = [r[metric] for r in rows if r["variant"] == v and r["frac"] == f
                          and r.get(metric) == r.get(metric)]
                    cells.append(f"{np.mean(xs):.3f} ± {np.std(xs):.3f}" if xs else "")
                lines.append(f"| {v} | " + " | ".join(cells) + " |")
            lines.append("")

    table(games, "Held-out games (mean ± sd over seeds)")
    table(arch, "Held-out archetypes (mean ± sd over archetypes)")
    by = collections.Counter(r["split"] for r in arch)
    if by:
        lines.append("Archetypes held out: " + ", ".join(
            f"{s.split('/')[1]} ({next(r['n'] for r in arch if r['split'] == s)} buys)"
            for s in by) + "\n")
    return "\n".join(lines)


def main(cfg):
    from pathlib import Path

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    results = run(cfg)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    md = summarize(results)
    (out / "summary.md").write_text(md)
    print(md)
    return results
