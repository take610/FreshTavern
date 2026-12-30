"""Behaviour cloning from replay decisions (offline, supervised).

    python -m taverngym.replay extract REPLAYS data.npz --index REPLAYS/index.csv
    python -m taverngym.rl bc-replay --data data.npz --run runs/bcr --epochs 20
    python -m taverngym.rl eval runs/bcr/final.pt --episodes 500

The data are the decisions `taverngym.replay` extracts: TavernGym observations and legal
masks rebuilt from each replay position, and the action the player took. A tenth of the games
(`--val-frac`, split by game, not by decision) is held out to report accuracy on games the
model has not seen. `--max-placement 4` keeps only decisions from games the player finished in
the top four. The checkpoint is a normal `ActorCritic` one: evaluate it against the bots, or
start PPO from it (`ppo --init`).

`--card-pretrain STEPS` (`--arch tokens`) starts the card embeddings from metric learning on the
training games (`taverngym.pick`: cards on the same warband close together; with
`--card-pretrain-task masked`, a hidden card of a warband found again from the rest, opponents'
warbands included); `--card-relations`
adds to the card attributes the types and mechanics a card's text rewards.

`--inputs digits` (`--arch tokens`) gives the network the turn, health, armor and Gold as base-4
digits and shows it the next opponent only (`taverngym.rl.tokens`). `--epochs 9 --fit 0.5
--card-pretrain 2000` is what a new `tokens` network starts from.

`--fit W` adds W x the loss of a second task, buying back a minion taken off a human's warband
(`taverngym.rl.fit`), which teaches the purchases to follow the warband.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from taverngym.rl.fit import FitTask, fit_accuracy, fit_loss
from taverngym.rl.model import (
    device_info,
    load_checkpoint,
    new_model,
    resolve_device,
    save_checkpoint,
    setup_torch,
)
from taverngym.rl.sell import with_sell_values


@dataclass
class ReplayBCConfig:
    data: str = "replays.npz"
    run: str = "runs/bc_replay"
    seed: int = 0
    torch_threads: int = 4
    epochs: int = 20
    minibatch: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    dropout: float = 0.0
    val_frac: float = 0.1
    max_placement: int = 8
    fit: float = 0.0
    fit_same_tribe: float = 0.7
    init: str | None = None
    card_pretrain: int = 0
    card_pretrain_negatives: str = "in_batch"
    card_pretrain_task: str = "pairs"
    card_pretrain_opponents: bool = True
    card_relations: bool = False
    inputs: str = "raw"
    arch: str = "mlp"
    hidden: int = 0
    card_dim: int = 32
    layers: int = 0
    device: str = "auto"


def load_data(path, max_placement=8):
    d = np.load(path)
    keep = d["placement"] <= max_placement
    d = {k: d[k][keep] for k in ("features", "cards", "mask", "action", "placement", "game")}
    d["features"] = with_sell_values(d["features"], d["cards"])
    return d


def split_by_game(game, val_frac, seed):
    """Boolean train mask: whole games go to validation."""
    games = np.unique(game)
    rng = np.random.default_rng(seed)
    n_val = round(len(games) * val_frac)
    val_games = rng.choice(games, size=n_val, replace=False) if n_val else np.array([], int)
    return ~np.isin(game, val_games)


@torch.no_grad()
def accuracy(model, t, idx, bs=2048):
    model.eval()
    correct, loss, n = 0, 0.0, 0
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        logits, _ = model(t["features"][j], t["cards"][j], t["mask"][j])
        y = t["action"][j]
        correct += (logits.argmax(-1) == y).sum().item()
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        n += len(j)
    return (correct / n, loss / n) if n else (float("nan"), float("nan"))


def pretrain_cards(model, d, train_rows, cfg):
    """Metric-learning pretraining of the card embeddings on the training games only, loaded
    into a fresh `tokens` network."""
    from taverngym.pick import data as PD
    from taverngym.pick.cards import CardTable
    from taverngym.pick.metric import pretrain
    from taverngym.pick.model import CardEncoder

    if cfg.init or model.dims.get("arch") != "tokens":
        raise ValueError("--card-pretrain needs a new --arch tokens network")
    table = CardTable(relations=cfg.card_relations)
    games = np.unique(d["game"][train_rows])
    width = model.own.embedding_dim
    enc = CardEncoder(table, dim=width, hidden=width)
    t0 = time.time()
    if cfg.card_pretrain_task == "masked":
        from taverngym.pick.masked import pretrain_masked, warbands

        boards, lobby = warbands(d, table, games, opponents=cfg.card_pretrain_opponents)
        what = f"{len(boards)} warbands"
        losses = pretrain_masked(enc, table, boards, lobby, cfg.card_pretrain_negatives,
                                 steps=cfg.card_pretrain, seed=cfg.seed)
    elif cfg.card_pretrain_task == "pairs":
        buys = PD.extract_buys(d, table)
        pairs = PD.positive_pairs(d, table, buys, ("board", "buy_context"), games=games)
        what = f"{len(pairs[0])} pairs"
        losses = pretrain(enc, table, pairs, cfg.card_pretrain_negatives,
                          steps=cfg.card_pretrain, seed=cfg.seed)
    else:
        raise ValueError(f"--card-pretrain-task {cfg.card_pretrain_task}: pairs or masked")
    print(f"card pretraining ({cfg.card_pretrain_task}): {what} from {len(games)} games, loss "
          f"{np.mean(losses[:50]):.3f} -> {np.mean(losses[-50:]):.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    model.load_card_encoder(enc)


def train(cfg: ReplayBCConfig):
    dev = resolve_device(cfg.device)
    setup_torch(dev, cfg.torch_threads)
    print(f"device {device_info(dev)}", flush=True)
    torch.manual_seed(cfg.seed)
    run = Path(cfg.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    d = load_data(cfg.data, cfg.max_placement)
    if len(d["action"]) == 0:
        raise ValueError(f"no decisions in {cfg.data} with placement <= {cfg.max_placement}")
    tr = split_by_game(d["game"], cfg.val_frac, cfg.seed)
    t = {
        "features": torch.as_tensor(d["features"], device=dev),
        "cards": torch.as_tensor(d["cards"], dtype=torch.long, device=dev),
        "mask": torch.as_tensor(d["mask"], device=dev),
        "action": torch.as_tensor(d["action"], device=dev),
    }
    tr_idx = torch.as_tensor(np.flatnonzero(tr), device=dev)
    va_idx = torch.as_tensor(np.flatnonzero(~tr), device=dev)
    if cfg.init:
        model, _ = load_checkpoint(cfg.init)
    else:
        model = new_model(cfg)
    if cfg.card_pretrain:
        pretrain_cards(model, d, np.flatnonzero(tr), cfg)
    model.to(dev)
    model.set_dropout(cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    print(f"{len(tr_idx)} train / {len(va_idx)} validation decisions "
          f"({len(np.unique(d['game'][tr]))} / {len(np.unique(d['game'][~tr]))} games)",
          flush=True)
    task = exam = None
    if cfg.fit:
        task = FitTask(d, np.flatnonzero(tr), cfg.seed)
        if not tr.all():
            exam = FitTask(d, np.flatnonzero(~tr), cfg.seed)
    best = None
    t0 = time.time()
    with open(run / "log.jsonl", "a") as logf:
        for ep in range(cfg.epochs):
            model.train()
            perm = tr_idx[torch.randperm(len(tr_idx), device=dev)]
            losses = []
            for i in range(0, len(perm), cfg.minibatch):
                j = perm[i:i + cfg.minibatch]
                logits, _ = model(t["features"][j], t["cards"][j], t["mask"][j])
                loss = F.cross_entropy(logits, t["action"][j])
                losses.append(loss.item())
                if task:
                    loss_fit = fit_loss(model, task.batch(cfg.minibatch // 2, cfg.fit_same_tribe))
                    loss = loss + cfg.fit * loss_fit
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tr_acc, _ = accuracy(model, t, tr_idx)
            va_acc, va_loss = accuracy(model, t, va_idx)
            rec = {"epoch": ep + 1, "train_loss": float(np.mean(losses)), "train_acc": tr_acc,
                   "val_loss": va_loss, "val_acc": va_acc, "elapsed_s": round(time.time() - t0, 1)}
            if exam:
                rec["fit_acc"] = fit_accuracy(model, exam)
                rec["fit_same_tribe_acc"] = fit_accuracy(model, exam, 1.0)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            if len(va_idx) and (best is None or va_loss < best):
                best = va_loss
                save_checkpoint(run / "best.pt", model, epoch=ep + 1, config=asdict(cfg))
    save_checkpoint(run / "final.pt", model, epoch=cfg.epochs, config=asdict(cfg))
    return model
