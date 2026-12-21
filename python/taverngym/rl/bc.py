"""Behaviour cloning from the scripted bot, as a warm start for PPO.

    python -m taverngym.rl bc --run runs/bc1 --iters 300

The placement reward comes only at the end of a game of a hundred or more decisions, so PPO
from a random policy learns slowly. Imitating the scripted bot first gives a policy that
already plays legal, sensible turns. The data is collected on the fly (DAgger): the bot's
action (`BatchEnv.bot_actions`) is the label at every state, and the state distribution
comes from playing the bot's action with probability `beta` and the student's otherwise;
`beta` falls from `beta_start` to `beta_end` over the run, so the student also learns to
recover from its own mistakes.

The games run under the training limits of `taverngym.rl.actions` (`--turn-action-caps`,
`--freeze-presses`), the same as PPO's by default, and the checkpoints record them (`rules`).
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from taverngym.rl.actions import (
    DEFAULT_FREEZE_PRESSES,
    DEFAULT_TURN_ACTION_CAPS,
    training_rules,
)
from taverngym.rl.model import (
    ActorCritic,
    device_info,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    setup_torch,
)
from taverngym.rl.rollout import EpisodeStats


@dataclass
class BCConfig:
    run: str = "runs/bc"
    games: int = 64
    controlled: list = field(default_factory=lambda: [0])
    seed: int = 0
    env_threads: int = 4
    torch_threads: int = 4
    rules: dict | None = None
    turn_action_caps: list = field(default_factory=lambda: list(DEFAULT_TURN_ACTION_CAPS))
    freeze_presses: int = DEFAULT_FREEZE_PRESSES
    iters: int = 300
    steps: int = 64
    epochs: int = 2
    minibatch: int = 1024
    lr: float = 3e-4
    beta_start: float = 1.0
    beta_end: float = 0.2
    init: str | None = None
    hidden: int = 512
    card_dim: int = 32
    layers: int = 3
    save_every: int = 50
    device: str = "auto"


def train(cfg: BCConfig):
    from taverngym import BatchEnv

    dev = resolve_device(cfg.device)
    setup_torch(dev, cfg.torch_threads)
    print(f"device {device_info(dev)}", flush=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    run = Path(cfg.run)
    run.mkdir(parents=True, exist_ok=True)
    rules = training_rules(cfg.rules, cfg.turn_action_caps, cfg.freeze_presses)
    (run / "config.json").write_text(json.dumps({**asdict(cfg), "effective_rules": rules},
                                                indent=2))
    if cfg.init:
        model, _ = load_checkpoint(cfg.init)
    else:
        model = ActorCritic.for_env(card_dim=cfg.card_dim, hidden=cfg.hidden, layers=cfg.layers)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    env = BatchEnv(cfg.games, seed=cfg.seed, controlled=cfg.controlled, config=rules,
                   threads=cfg.env_threads)
    with open(run / "log.jsonl", "a") as logf:
        t0 = time.time()
        for it in range(cfg.iters):
            frac = it / max(1, cfg.iters - 1)
            beta = cfg.beta_start + frac * (cfg.beta_end - cfg.beta_start)
            feats, cards, masks, labels = [], [], [], []
            stats = EpisodeStats()
            model.eval()
            for _ in range(cfg.steps):
                obs = env.observe()
                teacher = env.bot_actions()
                ready = np.flatnonzero(obs["ready"] & (teacher >= 0))
                actions = teacher.copy()
                if ready.size:
                    feats.append(obs["features"][ready])
                    cards.append(obs["cards"][ready])
                    masks.append(obs["action_mask"][ready])
                    labels.append(teacher[ready])
                    student = ready[rng.random(ready.size) >= beta]
                    if student.size:
                        a, _, _ = model.act(torch.as_tensor(obs["features"][student], device=dev),
                                            torch.as_tensor(obs["cards"][student], dtype=torch.long,
                                                            device=dev),
                                            torch.as_tensor(obs["action_mask"][student], device=dev))
                        actions[student] = a.cpu().numpy()
                actions[actions < 0] = 0
                _, dones, info = env.step(actions)
                for s in np.flatnonzero(dones):
                    stats.add(info["placement"][s])
            f = torch.as_tensor(np.concatenate(feats), device=dev)
            c = torch.as_tensor(np.concatenate(cards), dtype=torch.long, device=dev)
            m = torch.as_tensor(np.concatenate(masks), device=dev)
            y = torch.as_tensor(np.concatenate(labels), device=dev)
            model.train()
            losses, accs = [], []
            for _ in range(cfg.epochs):
                perm = torch.randperm(y.shape[0], device=dev)
                for i in range(0, y.shape[0], cfg.minibatch):
                    idx = perm[i:i + cfg.minibatch]
                    logits, _ = model(f[idx], c[idx], m[idx])
                    loss = F.cross_entropy(logits, y[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    losses.append(loss.item())
                    accs.append((logits.argmax(-1) == y[idx]).float().mean().item())
            rec = {"iter": it + 1, "beta": round(beta, 3), "samples": int(y.shape[0]),
                   "loss": float(np.mean(losses)), "acc": float(np.mean(accs)),
                   "elapsed_s": round(time.time() - t0, 1), **stats.summary()}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            if (it + 1) % cfg.save_every == 0:
                save_checkpoint(run / f"iter{it + 1:05d}.pt", model, iter=it + 1,
                                config=asdict(cfg), rules=rules)
        save_checkpoint(run / "final.pt", model, iter=cfg.iters, config=asdict(cfg),
                        rules=rules)
    return model
