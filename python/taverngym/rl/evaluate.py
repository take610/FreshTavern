"""Evaluate a policy against the scripted bots.

    python -m taverngym.rl eval runs/ppo1/final.pt --episodes 1000
    python -m taverngym.rl eval bot --episodes 1000      # the scripted bot itself
    python -m taverngym.rl eval random --episodes 200    # uniform over legal actions

The policy plays seat 0 of every game against seven scripted bots; the seeds are fixed by
`--seed`, so two checkpoints are compared on the same lobbies. Lower mean placement is
better: 4.5 is the scripted bot's level by symmetry.
"""

import numpy as np
import torch

from taverngym.rl.rollout import EpisodeStats


def evaluate(policy, episodes=500, games=64, seed=12345, rules=None, greedy=False,
             env_threads=4, torch_threads=4):
    """`policy` is a checkpoint path, an `ActorCritic`, "bot" or "random". Returns the
    episode summary (mean placement, top-4 and first-place rates)."""
    from taverngym import BatchEnv
    from taverngym.rl.model import load_checkpoint

    torch.set_num_threads(torch_threads)
    model = None
    if isinstance(policy, str) and policy not in ("bot", "random"):
        model, _ = load_checkpoint(policy)
    elif not isinstance(policy, str):
        model = policy
    if model is not None:
        model.eval()
    rng = np.random.default_rng(seed)
    env = BatchEnv(games, seed=seed, controlled=(0,), config=rules, threads=env_threads)
    stats = EpisodeStats()
    # Only the first episode of each game counts until enough are in, so every game index
    # contributes evenly and the result does not favour short games.
    counted = np.zeros(games, dtype=np.int64)
    per_game = -(-episodes // games)
    while len(stats.placements) + stats.stopped < episodes:
        obs = env.observe()
        ready = np.flatnonzero(obs["ready"])
        actions = np.zeros(env.n_slots, dtype=np.int64)
        if ready.size:
            if policy == "bot":
                actions = np.maximum(env.bot_actions(), 0)
            elif policy == "random":
                for s in ready:
                    actions[s] = rng.choice(np.flatnonzero(obs["action_mask"][s]))
            else:
                a, _, _ = model.act(torch.as_tensor(obs["features"][ready]),
                                    torch.as_tensor(obs["cards"][ready], dtype=torch.long),
                                    torch.as_tensor(obs["action_mask"][ready]), greedy=greedy)
                actions[ready] = a.numpy()
        _, dones, info = env.step(actions)
        for s in np.flatnonzero(dones):
            if counted[s] < per_game:
                counted[s] += 1
                stats.add(info["placement"][s])
    return stats.summary()
