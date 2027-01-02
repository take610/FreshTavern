"""Teach the critic of `improve` how the games of the current policy end.

`improve` never changes its critic, and an old one knows only the games of an old policy: that of
the PPO run saw almost nothing in an early Tavern upgrade (FINDINGS F39). This plays games of
`--policy` against the boards of human games, keeps the position at the end of each turn (with
unspent Gold at zero, as `improve.turn_end_value` asks for it), and fits the values of a copy of
`--critic` to the placement reward of the game. `--practice-share` begins that share of the games
in the middle, from human positions, as `improve` does: the policy seldom builds such warbands
itself, and a critic that never saw them cannot tell as well what they are worth (F41). Pass the result to `improve --critic`; its policy
head is worth nothing.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from taverngym import OBS_FLOATS, BatchEnv
from taverngym.rl.improve import A_END, F_GOLD, _forward
from taverngym.rl.model import (
    load_checkpoint,
    resolve_device,
    rules_for_checkpoint,
    save_checkpoint,
    setup_torch,
)
from taverngym.rl.opponents import load_boards


@dataclass
class CriticConfig:
    policy: str | None = None
    critic: str | None = None
    boards: str | None = None
    out: str = "critic.pt"
    episodes: int = 24000
    eval_episodes: int = 3000
    games: int = 128
    temperature: float = 0.25
    practice_share: float = 0.0
    practice_turns: list = field(default_factory=lambda: [6, 12])
    seed: int = 0
    epochs: int = 3
    minibatch: int = 256
    lr: float = 1e-4
    weight_decay: float = 0.01
    env_threads: int = 4
    torch_threads: int = 4
    device: str = "auto"


class Sparse:
    """Feature rows without their zeros (over 90% of them); `rows[idx]` is a dense array."""

    def __init__(self, rows, dim):
        self.dim, self.ptr = dim, np.cumsum([0] + [len(k) for k, _ in rows])
        self.col = np.concatenate([k for k, _ in rows])
        self.val = np.concatenate([v for _, v in rows])

    def __getitem__(self, idx):
        out = np.zeros((len(idx), self.dim), np.float32)
        for to, i in zip(out, idx):
            at = slice(self.ptr[i], self.ptr[i + 1])
            to[self.col[at]] = self.val[at]
        return out


def play(model, boards, rules, episodes, cfg, seed):
    """(features, cards, mask, reward, turn) of the turn ends of `episodes` games."""
    env = BatchEnv(cfg.games, seed=seed, controlled=(0,), config=rules, threads=cfg.env_threads)
    if boards:
        env.set_recordings(boards)
        env.set_recorded_mix(1.0)
        if cfg.practice_share:
            env.set_practice(cfg.practice_share, *cfg.practice_turns)
        env.restart()
    # Every index plays the same number of games, so that long games count as often as short ones.
    left = np.full(cfg.games, -(-episodes // cfg.games))
    now, rows = [[] for _ in range(cfg.games)], []
    while left.any():
        obs = env.observe()
        ready = np.flatnonzero(obs["ready"])
        f, c, m = (obs[k][ready] for k in ("features", "cards", "action_mask"))
        actions = np.zeros(env.n_slots, np.int64)
        if len(ready):
            logits = _forward(model, f, c, m)[0].float() / cfg.temperature
            actions[ready] = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
        for j in np.flatnonzero((actions[ready] == A_END) & (f[:, 0] > 0) & (left[ready] > 0)):
            row = f[j].copy()
            row[F_GOLD] = 0.0
            at = np.flatnonzero(row)
            now[ready[j]].append(((at.astype(np.uint16), row[at]), c[j].astype(np.int16),
                                  m[j].astype(bool), round(float(row[0]) * 20)))
        _, dones, info = env.step(actions)
        for i in np.flatnonzero(dones):
            if left[i]:
                left[i] -= 1
                place = float(info["placement"][i])
                if place:  # 0: a game that never ended was stopped
                    rows += [(*x, (4.5 - place) / 3.5) for x in now[i]]
            now[i] = []
    c, m, turn, y = (np.stack([r[k] for r in rows]) for k in range(1, 5))
    return Sparse([r[0] for r in rows], OBS_FLOATS), c, m, y.astype(np.float32), turn


def _tensors(data, idx, device):
    f, c, m, y = (torch.from_numpy(x[idx]).to(device) for x in data[:4])
    return f, c.long(), m, y


def report(model, data, device, batch=512):
    """Correlation of the value with the reward, by turns, and the mean squared error."""
    model.eval()
    with torch.no_grad():
        v = np.concatenate([model(*_tensors(data, idx, device)[:3])[1].float().cpu().numpy()
                            for idx in np.split(np.arange(len(data[3])),
                                                range(batch, len(data[3]), batch))])
    y, turn = data[3], data[4]
    out = {"mse": float(((v - y) ** 2).mean())}
    for lo, hi in ((3, 5), (6, 8), (9, 11), (12, 99)):
        at = (turn >= lo) & (turn <= hi)
        if at.sum() > 1 and v[at].std() > 0 and y[at].std() > 0:
            out[f"corr_t{lo}"] = float(np.corrcoef(v[at], y[at])[0, 1])
    return out


def fit(critic, data, exam, cfg, device):
    """Fit the values of `critic` to `data`; its report on `exam` before and after each epoch."""
    log = [{"epoch": 0, **report(critic, exam, device)}]
    print(json.dumps(log[-1]), flush=True)
    opt = torch.optim.AdamW(critic.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    n, step = len(data[3]), 0
    steps = cfg.epochs * -(-n // cfg.minibatch)
    for e in range(cfg.epochs):
        critic.train()
        for idx in torch.randperm(n).split(cfg.minibatch):
            for g in opt.param_groups:
                g["lr"] = cfg.lr * (1 - step / steps)
            step += 1
            f, c, m, y = _tensors(data, idx.numpy(), device)
            loss = ((critic(f, c, m)[1] - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
        log.append({"epoch": e + 1, **report(critic, exam, device)})
        print(json.dumps(log[-1]), flush=True)
    critic.eval()
    return log


def train(cfg):
    if not (cfg.policy and cfg.critic):
        raise ValueError("--policy: whose games to play; --critic: the critic to teach")
    dev = resolve_device(cfg.device)
    setup_torch(dev, cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    policy, ckpt = load_checkpoint(cfg.policy)
    policy.to(dev).eval()
    rules = rules_for_checkpoint(ckpt, None, cfg.policy)
    critic, old = load_checkpoint(cfg.critic)
    critic.to(dev)
    t0, sets = time.time(), []
    for part, n in (("train", cfg.episodes), ("eval", cfg.eval_episodes)):
        boards = load_boards(cfg.boards, part) if cfg.boards else None
        sets.append(play(policy, boards, rules, n, cfg, 1000 * cfg.seed + 7 + len(sets)))
        print(f"{part}: {len(sets[-1][3])} turn ends, {time.time() - t0:.0f}s", flush=True)
    log = fit(critic, *sets, cfg, dev)
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    # The config of the old critic stays, so that `improve` still knows where the value came from.
    save_checkpoint(cfg.out, critic, config=old.get("config"), rules=old.get("rules"),
                    critic_config=asdict(cfg), critic_log=log)
    return log
