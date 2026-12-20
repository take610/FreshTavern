"""Throughput of PPO's two halves on this machine, to choose `--games` and `--env-threads`.

    python -m taverngym.rl bench
    python -m taverngym.rl bench --games 64 128 256 512 --env-threads 8 16 --device cuda

For each pair of `--games` and `--env-threads` it runs a few rollouts with an untrained
network on `--device` (the simulator in Rust threads, the network picking every action) and
reports decisions per second, then times one PPO update of the default shape on the collected
batch. The simulator runs on the CPU whatever the device, so the rollout is usually the slower
half; pick the smallest `--games` past which the decisions per second stop growing, and an
`--env-threads` near the number of physical cores.
"""

import os
import time

import numpy as np
import torch

from taverngym.rl.model import ActorCritic, device_info, resolve_device, setup_torch
from taverngym.rl.rollout import RolloutCollector


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def bench(games=(64, 128, 256), env_threads=None, steps=128, rollouts=3, device="auto",
          torch_threads=4, seed=0, log=print):
    """A list of result dicts, one per (games, env_threads)."""
    from taverngym import BatchEnv
    from taverngym.rl.ppo import PPOConfig, ppo_update

    dev = resolve_device(device)
    setup_torch(dev, torch_threads)
    if env_threads is None:
        n = os.cpu_count() or 4
        env_threads = sorted({max(1, n // 2), n})
    log(f"device {device_info(dev)}; {os.cpu_count()} logical CPUs")
    cfg = PPOConfig(target_kl=None)  # time full epochs: no early stop on KL
    torch.manual_seed(seed)
    model = ActorCritic.for_env(card_dim=cfg.card_dim, hidden=cfg.hidden, layers=cfg.layers)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    out = []
    for g in games:
        for th in env_threads:
            env = BatchEnv(g, seed=seed, controlled=(0,), threads=th)
            col = RolloutCollector(env, model, cfg.gamma, cfg.lam, dev)
            col.collect(8)  # warm-up (allocation, CUDA kernels)
            batches, t = [], time.perf_counter()
            for _ in range(rollouts):
                b = col.collect(steps)
                if b is not None:
                    batches.append(b)
            _sync(dev)
            t_roll = (time.perf_counter() - t) / rollouts
            n = sum(len(b["action"]) for b in batches) / rollouts
            rec = {"games": g, "env_threads": th, "decisions_per_s": round(n / t_roll),
                   "rollout_s": round(t_roll, 2), "transitions": int(n)}
            if batches:
                batch = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
                t = time.perf_counter()
                ppo_update(model, opt, batch, cfg)
                _sync(dev)
                rec["update_s"] = round((time.perf_counter() - t) * (n / len(batch["action"])),
                                        2)
            out.append(rec)
            log("  ".join(f"{k}={v}" for k, v in rec.items()))
    return out
