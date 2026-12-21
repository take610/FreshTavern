"""PPO for TavernGym with action masking.

    python -m taverngym.rl ppo --run runs/ppo1 --games 64 --iters 1000
    python -m taverngym.rl ppo --run runs/ppo2 --init runs/bc1/final.pt --critic-warmup 20

One learner plays seat 0 against seven scripted bots by default (`--controlled 0`); give
several seats (`--controlled 0 1 2 3 4 5 6 7`) for self-play, where one network plays every
controlled seat. The reward is the placement reward at the end of the game (1st = 1,
8th = -1). Each iteration collects `--steps` environment steps from every game, then runs
`--epochs` passes of clipped PPO over the closed transitions.

For long runs (see docs/RL.md, "Long runs on a GPU"):

    python -m taverngym.rl ppo --run runs/ppo-long --init runs/bc/final.pt --critic-warmup 20 \
        --iters 20000 --games 256 --env-threads 12 --eval-every 50 --anneal-lr
    python -m taverngym.rl ppo --run runs/ppo-long --resume auto   # after a stop or a crash

`--eval-every N` plays `--eval-episodes` games against the scripted bots on fixed lobbies every
N iterations, logs the result and keeps the best checkpoint as `best.pt`. `latest.pt` is
rewritten at every save, and `--resume auto` continues from it (or starts fresh when the run
has none), with the settings given on the command line.

Wasted actions are limited (see `taverngym.rl.actions`): `--turn-action-caps` (actions per
turn; `--turn-action-caps` with no value removes the cap), `--freeze-presses` (Freeze presses
per turn; 0 keeps the game's 10) and `--step-penalty` (reward per action other than End Turn
and choices). The log carries `moves_per_turn`, `freezes_per_turn`, `actions_per_turn` and the
share of every action kind (`act_move`, `act_buy`...), for the rollout and, with
`--eval-every`, for the evaluation (`eval_moves_per_turn`...).
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from taverngym.rl.actions import (
    DEFAULT_FREEZE_PRESSES,
    DEFAULT_STEP_PENALTY,
    DEFAULT_TURN_ACTION_CAPS,
    ActionStats,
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
from taverngym.rl.rollout import EpisodeStats, RolloutCollector


@dataclass
class PPOConfig:
    run: str = "runs/ppo"
    games: int = 64
    controlled: list = field(default_factory=lambda: [0])
    seed: int = 0
    env_threads: int = 4
    torch_threads: int = 4
    rules: dict | None = None
    turn_action_caps: list = field(default_factory=lambda: list(DEFAULT_TURN_ACTION_CAPS))
    freeze_presses: int = DEFAULT_FREEZE_PRESSES
    step_penalty: float = DEFAULT_STEP_PENALTY
    iters: int = 1000
    steps: int = 128
    epochs: int = 4
    minibatch: int = 2048
    lr: float = 3e-4
    gamma: float = 0.999
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    critic_warmup: int = 0
    init: str | None = None
    resume: str | None = None
    hidden: int = 512
    card_dim: int = 32
    layers: int = 3
    save_every: int = 50
    keep_every: int = 500
    anneal_lr: bool = False
    eval_every: int = 0
    eval_episodes: int = 256
    eval_games: int = 64
    eval_seed: int = 12345
    device: str = "auto"


def ppo_update(model, opt, batch, cfg, critic_only=False):
    """Clipped PPO epochs over `batch`; returns mean statistics."""
    model.train()
    dev = next(model.parameters()).device
    t = {k: torch.as_tensor(v, device=dev) for k, v in batch.items()}
    t["cards"] = t["cards"].long()
    n = t["action"].shape[0]
    adv = t["advantage"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    log = {"pi_loss": [], "v_loss": [], "entropy": [], "kl": [], "clipfrac": []}
    stop = False
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, cfg.minibatch):
            idx = perm[i:i + cfg.minibatch]
            if critic_only:
                # Warm-up: fit the value head on the frozen trunk, so the policy (e.g. from
                # behaviour cloning) is not changed by value gradients before it has a critic.
                with torch.no_grad():
                    h = model.encode(t["features"][idx], t["cards"][idx])
                v = model.v(h).squeeze(-1)
                logp, ent = t["logp"][idx], torch.zeros(())
            else:
                logp, ent, v = model.evaluate(t["features"][idx], t["cards"][idx],
                                              t["mask"][idx], t["action"][idx])
            ratio = torch.exp(logp - t["logp"][idx])
            a = adv[idx]
            pi_loss = -torch.min(ratio * a,
                                 torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
            v_loss = 0.5 * ((v - t["ret"][idx]) ** 2).mean()
            ent_m = ent.mean()
            if critic_only:
                loss = cfg.vf_coef * v_loss
            else:
                loss = pi_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent_m
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                lr = logp - t["logp"][idx]
                kl = ((torch.exp(lr) - 1) - lr).mean().item()
            log["pi_loss"].append(pi_loss.item())
            log["v_loss"].append(v_loss.item())
            log["entropy"].append(ent_m.item())
            log["kl"].append(kl)
            log["clipfrac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
            if not critic_only and cfg.target_kl is not None and kl > 1.5 * cfg.target_kl:
                stop = True
                break
        if stop:
            break
    out = {k: float(np.mean(v)) for k, v in log.items()}
    ret, val = batch["ret"], batch["value"]
    out["explained_var"] = float(1 - np.var(ret - val) / (np.var(ret) + 1e-8))
    return out


def _resume_path(cfg, run):
    if cfg.resume != "auto":
        return cfg.resume
    latest = run / "latest.pt"
    return str(latest) if latest.exists() else None


def train(cfg: PPOConfig):
    from taverngym import BatchEnv
    from taverngym.rl.evaluate import evaluate

    dev = resolve_device(cfg.device)
    setup_torch(dev, cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    run = Path(cfg.run)
    run.mkdir(parents=True, exist_ok=True)
    rules = training_rules(cfg.rules, cfg.turn_action_caps, cfg.freeze_presses)
    (run / "config.json").write_text(json.dumps({**asdict(cfg), "effective_rules": rules},
                                                indent=2))

    start_iter, best, ckpt = 0, None, {}
    resume = _resume_path(cfg, run)
    if resume:
        model, ckpt = load_checkpoint(resume)
        start_iter = ckpt.get("iter", 0)
        best = ckpt.get("best_eval")
        print(f"resuming from {resume} at iteration {start_iter}", flush=True)
    elif cfg.init:
        model, _ = load_checkpoint(cfg.init)
    else:
        model = ActorCritic.for_env(card_dim=cfg.card_dim, hidden=cfg.hidden, layers=cfg.layers)
    model.to(dev)
    print(f"device {device_info(dev)}; {sum(p.numel() for p in model.parameters())} "
          f"parameters", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    if ckpt.get("optimizer"):
        opt.load_state_dict(ckpt["optimizer"])

    def lr_at(it):
        return cfg.lr * (1 - it / cfg.iters) if cfg.anneal_lr else cfg.lr

    def save(path, it):
        save_checkpoint(path, model, opt, iter=it, best_eval=best, config=asdict(cfg),
                        rules=rules)

    env = BatchEnv(cfg.games, seed=cfg.seed + start_iter * 7919, controlled=cfg.controlled,
                   config=rules, threads=cfg.env_threads)
    collector = RolloutCollector(env, model, cfg.gamma, cfg.lam, dev, cfg.step_penalty)
    with open(run / "log.jsonl", "a") as logf:
        t0 = time.time()
        for it in range(start_iter, cfg.iters):
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            stats, acts = EpisodeStats(), ActionStats()
            t_roll = time.time()
            batch = collector.collect(cfg.steps, stats, acts)
            t_roll = time.time() - t_roll
            if batch is None:
                continue
            warm = it < cfg.critic_warmup  # counted from the run's start, not a resume
            t_upd = time.time()
            upd = ppo_update(model, opt, batch, cfg, critic_only=warm)
            t_upd = time.time() - t_upd
            rec = {"iter": it + 1, "transitions": int(batch["action"].shape[0]),
                   "env_steps": collector.env_steps * env.n_slots, "rollout_s": round(t_roll, 2),
                   "update_s": round(t_upd, 2), "elapsed_s": round(time.time() - t0, 1),
                   "lr": lr_at(it), "critic_only": warm, **stats.summary(), **acts.summary(), **upd}
            if cfg.eval_every and (it + 1) % cfg.eval_every == 0:
                t_ev = time.time()
                ev = evaluate(model, cfg.eval_episodes, cfg.eval_games, cfg.eval_seed, rules,
                              env_threads=cfg.env_threads)
                rec.update({f"eval_{k}": v for k, v in ev.items()})
                rec["eval_s"] = round(time.time() - t_ev, 1)
                score = ev.get("mean_placement")
                if score is not None and (best is None or score < best):
                    best = score
                    save(run / "best.pt", it + 1)
                rec["eval_best"] = best
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            if (it + 1) % cfg.save_every == 0:
                save(run / "latest.pt", it + 1)
            if cfg.keep_every and (it + 1) % cfg.keep_every == 0:
                save(run / f"iter{it + 1:05d}.pt", it + 1)
        save(run / "final.pt", cfg.iters)
        save(run / "latest.pt", cfg.iters)
    return model
